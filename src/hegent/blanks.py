"""The fill-in-the-blank registry.

Single source of truth for the exercise: which function is blank, what it must
do, how to approach it, and how to know it is right. ``BLANKS.md`` is generated
from this file, and ``scripts/check_blanks.py`` scans the source for those
``NotImplementedError("Bxx ...")`` stubs to report progress.

Kept as data rather than prose in the source so the checklist, the docs and the
progress report cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Blank:
    id: str
    component: str
    symbol: str
    title: str
    contract: str
    hint: str
    verify: str


COMPONENT_MODULES: dict[str, str] = {
    "I_obs": "observation.py",
    "C": "context.py",
    "L": "control.py",
    "I_act": "action.py",
    "S": "state.py",
    "V": "verify.py",
}

COMPONENT_TITLES: dict[str, str] = {
    "I_obs": "Observation interface",
    "C": "Context manager",
    "L": "Control loop",
    "I_act": "Action interface",
    "S": "State and artifact store",
    "V": "Verification and governance layer",
}


BLANKS: tuple[Blank, ...] = (
    Blank(
        id="B01",
        component="I_obs",
        symbol="ObservationInterface.clip",
        title="Bound one observation's size",
        contract=(
            "Short text comes back unchanged; long text is cut to at most `limit` "
            "characters, both ends survive, and the cut is visible to the reader."
        ),
        hint=(
            "Split the budget into a head and a tail (60/40 works), and put a marker "
            "like '... [truncated N chars] ...' between them. Keep the tail: "
            "tracebacks and failing assertions live at the end of output. Subtract "
            "the marker's own length from the budget so the result really is <= limit."
        ),
        verify="len(clip('x' * 10_000, 500)) <= 500, and the final characters are still there.",
    ),
    Blank(
        id="B02",
        component="I_obs",
        symbol="ObservationInterface.from_tool_result",
        title="Turn a raw tool outcome into an Observation",
        contract=(
            "class='tool_result', ok mirrored, summary = clipped output behind a "
            "one-line header naming the tool (and exit code when there is one), raw "
            "kept out of the summary, meta holds tool/exit_code/byte count."
        ),
        hint=(
            "Header first: '[shell exit=1]' or '[read_file ok]'. Then "
            "self.clip(outcome.output). Put the whole ToolOutcome in raw, and in meta "
            "record at least the tool name and len(outcome.output). The model must be "
            "able to tell success from failure from the header alone."
        ),
        verify="A failing outcome yields ok=False and a header that says so; raw is the untouched outcome.",
    ),
    Blank(
        id="B03",
        component="C",
        symbol="ContextManager.build_system",
        title="Compose the system prompt",
        contract=(
            "Fill the $TOOLS, $TASK and $PLAN slots of SYSTEM_TEMPLATE; render the plan "
            "as a numbered list or an explicit '(none yet)'; return exactly one "
            "Message(role=Role.SYSTEM, ...)."
        ),
        hint=(
            "Use str.replace for the slots ($TOOLS = self.tool_catalog(specs)). Number "
            "the plan with enumerate(plan, 1). Keep everything except $PLAN identical "
            "from turn to turn: a changing prefix invalidates the provider's prompt "
            "cache, which is your cheapest latency win."
        ),
        verify="The system message contains the task and every tool name; an empty plan renders explicitly.",
    ),
    Blank(
        id="B04",
        component="C",
        symbol="ContextManager.build",
        title="Assemble the per-turn message list",
        contract=(
            "System message first, exactly once; history follows oldest to newest; if "
            "system + history exceeds the token budget, pass the history through "
            "compact() first; the history passed in is body-only."
        ),
        hint=(
            "body = [m for m in history if m.role is not Role.SYSTEM]; then compare "
            "self.estimate_tokens([system, *body]) with self.budget_tokens and compact "
            "when over. Return [system, *body] -- one line of assembly, and the "
            "budget check is the whole point of the method."
        ),
        verify="Small histories are returned intact; an oversized one is shortened, never dropped to nothing.",
    ),
    Blank(
        id="B05",
        component="C",
        symbol="ContextManager.compact",
        title="Compress history under budget",
        contract=(
            "Return history unchanged when it is short; otherwise keep the newest "
            "recent_keep messages verbatim and replace everything older with one "
            "synthetic message that says how much was dropped and what was concluded."
        ),
        hint=(
            "dropped, recent = history[:-self.recent_keep], history[-self.recent_keep:]. "
            "One message in place of the prefix: '[Context compacted: N earlier "
            "messages omitted.]' -- optionally with a one-line conclusion. Do not "
            "summarise with a model call here if you want the offline demo to work."
        ),
        verify="The newest message is last and byte-identical to the input; the result is strictly shorter.",
    ),
    Blank(
        id="B06",
        component="I_act",
        symbol="ActionInterface.parse",
        title="Decode an action from model text",
        contract=(
            "Find the first JSON object in the reply, accept the documented envelope "
            "or a bare {tool, args} object, validate tool/args/thought, keep the raw "
            "text, and raise ActionParseError with a readable message when there is "
            "no usable object."
        ),
        hint=(
            "Strip ```json / ``` fences with a regex, then scan for '{' and walk "
            "forward counting braces to find its match (skip braces inside strings). "
            "json.loads that slice. Validate: tool is a non-empty str, args is a dict "
            "(default {}), thought is a str (default ''). Fail with a sentence the "
            "model can act on, not a traceback."
        ),
        verify="Fenced JSON, bare JSON and JSON with prose around it all parse; garbage raises ActionParseError.",
    ),
    Blank(
        id="B07",
        component="I_act",
        symbol="ActionInterface.dispatch",
        title="Execute an action without letting it crash the run",
        contract=(
            "Unknown tool and schema violations become failed ToolOutcomes; exceptions "
            "raised by a tool become failed ToolOutcomes naming the exception; a "
            "successful tool's own ToolOutcome (including data) passes through."
        ),
        hint=(
            "spec = self.registry.get(action.tool); guard None with a message listing "
            "self.registry.names(). Then self._validate(spec, action.args). Then "
            "try: return spec.fn(action.args) except Exception as exc: return "
            "ToolOutcome(ok=False, output=f'{action.tool} failed: {type(exc).__name__}: {exc}')."
        ),
        verify="Unknown tool, missing argument and a raising tool all return ok=False; the loop continues.",
    ),
    Blank(
        id="B08",
        component="S",
        symbol="StateStore.save_artifact",
        title="Persist a produced file",
        contract=(
            "Reject empty, absolute or '..' names; create parent directories; write "
            "str as UTF-8 and bytes verbatim; log an artifact event with the path "
            "relative to the run directory; return the absolute path."
        ),
        hint=(
            "pure = Path(name); if not name or pure.is_absolute() or '..' in "
            "pure.parts: raise ValueError. target = self.artifacts_dir / pure; "
            "target.parent.mkdir(parents=True, exist_ok=True); then write_text or "
            "write_bytes. Log with target.relative_to(self.dir) so the log is portable."
        ),
        verify="'../escape.txt' raises; 'notes/a.md' lands in artifacts/notes/ and shows up in events().",
    ),
    Blank(
        id="B09",
        component="S",
        symbol="StateStore.load_latest",
        title="Rebuild a run from its event log",
        contract=(
            "Replay events() once into a ResumeState: messages -> history, count of "
            "step events -> step, last plan event -> plan, finish event -> finished "
            "and answer, first user message -> task. Unknown event types are ignored."
        ),
        hint=(
            "One pass, switch on event['t']. Parse roles with Role(event['role']). "
            "Count 'step' events for the step number -- do not trust the index field, "
            "the log may contain retries. Ignoring unknown types now is what lets "
            "you add event types later without breaking old runs."
        ),
        verify="After a scripted run, load_latest() reproduces its history, step count and answer.",
    ),
    Blank(
        id="B10",
        component="V",
        symbol="Governance.check",
        title="Refuse what must not run, before it runs",
        contract=(
            "Deny unknown tools, exhausted step budget, path arguments resolving "
            "outside the workspace, and shell commands matching the denylist; allow "
            "everything else. Every denial states a reason the model can act on."
        ),
        hint=(
            "Order the checks so the cheapest and most specific wins: tool name, then "
            "budget (step >= self.max_steps), then PATH_TOOLS paths via "
            "self._inside_workspace, then the command text lower-cased against "
            "self.shell_denylist. Return Verdict.deny('...') with a full sentence; "
            "Verdict.allow() at the end."
        ),
        verify="write_file /etc/passwd denied, write_file notes.md allowed, shell 'rm -rf /' denied, typos denied.",
    ),
    Blank(
        id="B11",
        component="V",
        symbol="Governance.repair",
        title="Turn a denial into something the model can use",
        contract=(
            "Two or three sentences: what was rejected, why (quote verdict.reason), "
            "and what to do instead (workspace root, safe alternative, or that the "
            "budget is gone)."
        ),
        hint=(
            "Template it. Include self.workspace so the model can pick a legal path, "
            "and end by forbidding a verbatim retry -- otherwise the next turn is the "
            "same rejected call. Keep it under ~300 characters: it competes with the "
            "task for context."
        ),
        verify="The text names the tool, the reason and an alternative; it fits in two lines.",
    ),
    Blank(
        id="B12",
        component="L",
        symbol="ControlLoop.turn",
        title="One full observe-reason-act-feedback cycle",
        contract=(
            "Build context, call the routed model, record the reply, decode the "
            "action, gate it, execute it, wrap the result as an observation, append "
            "it to history, return a StepOutcome. Parse errors and denials are "
            "feedback, not crashes."
        ),
        hint=(
            "Follow the seven numbered steps in the docstring. Keep one exit point: "
            "compute (action, observation, verdict) through the branches, then "
            "self._record(state, Message(Role.USER, observation.render())) and "
            "return StepOutcome(index=state.step, model=reply.model, "
            "thought=action.thought, action=action, observation=observation, "
            "verdict=verdict, prompt_tokens=reply.prompt_tokens, "
            "completion_tokens=reply.completion_tokens)."
        ),
        verify="A malformed reply yields a reflection observation and the run continues; a denied action never runs.",
    ),
    Blank(
        id="B13",
        component="L",
        symbol="ControlLoop.should_stop",
        title="Decide when to give up",
        contract=(
            "Return True to end the run for a reason other than an accepted finish -- "
            "repeated denials, repeated identical failing calls, a stalled plan -- and "
            "False to continue. Must not raise or mutate."
        ),
        hint=(
            "Cheapest defensible rule: the last three outcomes all have "
            "verdict.allowed False. A second one: the last two actions have the same "
            "tool and args and both observations are not ok. Without this, one "
            "confused model spends the entire step budget on the same rejected call."
        ),
        verify="A model that repeats a denied call stops after the third denial, well before max_steps.",
    ),
    Blank(
        id="B14",
        component="L",
        symbol="ControlLoop.route",
        title="Choose the model for this turn",
        contract=(
            "Return one of self.models. Single-model harnesses return models[0]; "
            "multi-model harnesses route by something visible in state (step, plan, "
            "phase) and can explain the choice."
        ),
        hint=(
            "Single model: 'return self.models[0]' is complete. Multi-model: a "
            "defensible first split is planner on step 0 and worker afterwards. Write "
            "the reason in a comment -- routing nobody can explain cannot be evaluated "
            "or tuned, and that is the whole argument for the multi-model seam."
        ),
        verify="Every returned model is in self.models, and the loop code is untouched.",
    ),
)


def blanks_by_component() -> dict[str, list[Blank]]:
    grouped: dict[str, list[Blank]] = {}
    for blank in BLANKS:
        grouped.setdefault(blank.component, []).append(blank)
    return grouped
