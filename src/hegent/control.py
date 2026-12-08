"""L -- the control loop.

Orchestrates one cycle per turn::

    build context -> call model -> decode action -> verify -> execute
                  -> observe -> record -> (repeat until done)

It owns the budget, the termination condition and the choice of model. It owns
none of the work: every step delegates to one of the other components. That is
what keeps a harness replaceable -- you can swap a component and the loop file
does not change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .action import ActionInterface, ActionParseError
from .config import Config
from .context import ContextManager
from .llm import Model
from .observation import ObservationInterface
from .state import ResumeState, StateStore
from .types import Action, Message, Observation, Role, Verdict
from .verify import Governance


@dataclass(slots=True)
class StepOutcome:
    """The full record of one turn -- the unit the state store logs."""

    index: int
    model: str
    thought: str
    action: Action
    observation: Observation
    verdict: Verdict
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(slots=True)
class LoopState:
    """Mutable state of one run, rebuilt from the event log on resume."""

    task: str
    history: list[Message] = field(default_factory=list)
    plan: list[str] = field(default_factory=list)
    step: int = 0
    finished: bool = False
    answer: str | None = None
    outcomes: list[StepOutcome] = field(default_factory=list)


@dataclass(slots=True)
class RunResult:
    task: str
    answer: str | None
    steps: int
    finished: bool
    outcomes: list[StepOutcome]
    run_dir: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ControlLoop:
    def __init__(
        self,
        config: Config,
        models: Sequence[Model],
        context: ContextManager,
        actions: ActionInterface,
        observations: ObservationInterface,
        store: StateStore,
        governance: Governance,
    ) -> None:
        if not models:
            raise ValueError("at least one model is required")
        self.config = config
        self.models = list(models)
        self.context = context
        self.actions = actions
        self.observations = observations
        self.store = store
        self.governance = governance

    # ----------------------------------------------------------------------
    def run(self, task: str | None = None, resume: ResumeState | None = None) -> RunResult:
        """Drive the loop to termination and return the trace.

        This orchestration is given: filling it in would only test your ability
        to write a while loop. The interesting decisions live in ``turn``,
        ``should_stop`` and ``route``.
        """
        state = self._start(task, resume)

        while not state.finished:
            if state.step >= self.config.max_steps:
                state.answer = state.answer or "(no answer: step budget exhausted)"
                state.finished = True
                break

            outcome = self.turn(state)
            state.outcomes.append(outcome)
            self.store.append(
                {
                    "t": "step",
                    "index": state.step,
                    "tool": outcome.action.tool,
                    "ok": outcome.observation.ok,
                }
            )
            state.step += 1

            # The plan is state, not conversation: the model may rewrite it, and
            # the context manager re-injects it into every system prompt.
            if outcome.action.tool == "update_plan" and outcome.observation.ok:
                steps = outcome.action.args.get("steps") or []
                if isinstance(steps, list):
                    state.plan = [str(s) for s in steps]
                    self.store.append({"t": "plan", "steps": state.plan})

            if (
                outcome.action.tool == "finish"
                and outcome.verdict.allowed
                and outcome.observation.ok
            ):
                answer = str(outcome.action.args.get("answer") or "").strip()
                state.answer = answer or None
                state.finished = True
                break

            if self.should_stop(state, outcome):
                state.finished = True
                break

        self.store.append({"t": "finish", "answer": state.answer, "steps": state.step})
        self.store.checkpoint(state)

        return RunResult(
            task=state.task,
            answer=state.answer,
            steps=state.step,
            finished=state.finished,
            outcomes=state.outcomes,
            run_dir=str(self.store.dir),
            prompt_tokens=sum(o.prompt_tokens for o in state.outcomes),
            completion_tokens=sum(o.completion_tokens for o in state.outcomes),
        )

    # ----------------------------------------------------------------------
    def _start(self, task: str | None, resume: ResumeState | None) -> LoopState:
        if resume is not None:
            return LoopState(
                task=task or resume.task,
                history=list(resume.history),
                plan=list(resume.plan),
                step=resume.step,
                finished=resume.finished,
                answer=resume.answer,
            )
        if not task:
            raise ValueError("a task is required for a fresh run")
        state = LoopState(task=task)
        self._record(state, Message(Role.USER, task))
        return state

    def _record(self, state: LoopState, message: Message) -> None:
        """Add a message to the in-memory history and to the event log."""
        state.history.append(message)
        self.store.append(
            {
                "t": "message",
                "role": message.role.value,
                "content": message.content,
                "name": message.name,
            }
        )

    # ---------------------------------------------------------------- B12 ---
    def turn(self, state: LoopState) -> StepOutcome:
        """Run one observe -> reason -> act -> feedback cycle.

        Contract (this is the heart of the harness; everything else is plumbing):
          1. context: ``messages = self.context.build(state.task, state.plan,
             state.history, self.actions.specs())``;
          2. model: ``model = self.route(state)``; ``reply = model.complete(messages)``;
          3. record the assistant reply with ``self._record`` before doing
             anything that can fail;
          4. decode: ``action = self.actions.parse(reply.text)``. If it raises
             ``ActionParseError``, the turn is *not* over -- produce a
             corrective observation with ``self.observations.from_repair(str(exc))``
             and return a StepOutcome with an empty Action and a denied Verdict.
             That is feedback adaption: a bad reply must become a lesson, not a
             crash;
          5. verify: ``verdict = self.governance.check(action, state.step)``;
             if denied, the observation is ``governance.repair(...)`` wrapped by
             ``from_repair`` -- and the tool is not executed;
          6. act: otherwise ``self.actions.dispatch(action)`` and wrap the result
             with ``self.observations.from_tool_result(action.tool, outcome)``;
          7. close the turn: record the observation as a ``Role.USER`` message
             containing ``observation.render()``, then return the StepOutcome
             with index ``state.step``, the model name, tokens from the reply,
             the action, the observation and the verdict.

        The one rule that matters: every path through this method ends with
        exactly one observation appended to the history.
        """
        messages = self.context.build(
            state.task, state.plan, state.history, self.actions.specs()
        )
        model = self.route(state)
        reply = model.complete(messages)
        self._record(state, Message(role=Role.ASSISTANT, content=reply.text))

        action = Action(tool="__parse_error__", args={}, thought="", raw=reply.text)
        verdict = Verdict.deny("unparseable model reply")
        try:
            action = self.actions.parse(reply.text)
            verdict = self.governance.check(action, state.step)
            if verdict.allowed:
                outcome = self.actions.dispatch(action)
                observation = self.observations.from_tool_result(action.tool, outcome)
            else:
                observation = self.observations.from_repair(
                    self.governance.repair(action, verdict)
                )
        except ActionParseError as exc:
            observation = self.observations.from_repair(
                f"{exc}\nReply with exactly one JSON object and nothing else."
            )

        self._record(state, Message(role=Role.USER, content=observation.render()))
        return StepOutcome(
            index=state.step,
            model=reply.model,
            thought=action.thought,
            action=action,
            observation=observation,
            verdict=verdict,
            prompt_tokens=reply.prompt_tokens,
            completion_tokens=reply.completion_tokens,
        )

    # ---------------------------------------------------------------- B13 ---
    def should_stop(self, state: LoopState, outcome: StepOutcome) -> bool:
        """Decide whether the run ends for a reason other than an accepted finish.

        The caller only asks after a turn that did not call ``finish``, so this
        is where you put the give-up conditions: the step budget is checked
        already, but nothing stops a confused model from repeating one failing
        call forever.

        Contract:
          * return True to end the run now, False to continue;
          * it may read ``state.outcomes``, ``state.history``, ``state.plan``
            and ``self.config``;
          * it must not raise, and it must not mutate state.

        A bare ``return False`` compiles and runs -- and lets a model burn the
        whole budget on one rejected action. Pick a rule you can defend, e.g.
        three denials or identical failing calls in a row.
        """
        recent = state.outcomes[-3:]
        if len(recent) == 3 and all(not outcome.verdict.allowed for outcome in recent):
            return True

        if len(state.outcomes) >= 2:
            previous, last = state.outcomes[-2:]
            repeated = (
                previous.action.tool == last.action.tool
                and previous.action.args == last.action.args
                and not (previous.observation.ok and last.observation.ok)
            )
            if repeated:
                return True

        return False

    # ---------------------------------------------------------------- B14 ---
    def route(self, state: LoopState) -> Model:
        """Choose the model that handles this turn.

        Contract:
          * always return one of ``self.models``;
          * a single-model harness returns ``self.models[0]`` -- that is a
            complete answer, not a placeholder;
          * with several models, make the choice explainable from ``state``:
            a planner model for the first turn, a cheap model for routine
            progress, an expensive one for the step that writes the answer,
            or split by role (explorer / implementer / verifier).

        This is the seam where ``M = {M_1, ..., M_k}`` enters the harness. The
        only requirement is that the loop cannot tell which model answered --
        every model returns a ModelReply and nothing more.
        """
        if len(self.models) == 1:
            return self.models[0]
        # Default split: the first model plans, the last one executes the plan.
        return self.models[0] if state.step == 0 else self.models[-1]
