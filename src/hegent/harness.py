"""Assembly: the six components wired into one harness.

This module is the composition root. It knows every component and each
component knows none of the others (they only exchange the types in types.py),
so the dependency graph stays a star with this file at the centre.

    H = <I_obs, C, L, I_act, S, V>
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .action import ActionInterface
from .config import Config, new_run_id
from .context import ContextManager
from .control import ControlLoop, RunResult
from .llm import DeepSeekModel, Model
from .observation import ObservationInterface
from .state import StateStore
from .tools.builtin import default_registry
from .verify import Governance


@dataclass(slots=True)
class Harness:
    config: Config
    context: ContextManager
    actions: ActionInterface
    observations: ObservationInterface
    store: StateStore
    governance: Governance
    loop: ControlLoop

    # ----------------------------------------------------------------------
    def run(self, task: str) -> RunResult:
        return self.loop.run(task)

    def resume(self) -> RunResult:
        """Continue the newest run recorded in this run directory."""
        resumed = self.store.load_latest()
        if not resumed.history:
            raise RuntimeError(f"no run to resume in {self.store.dir}")
        return self.loop.run(None, resume=resumed)

    # ----------------------------------------------------------------------
    @classmethod
    def build(
        cls,
        config: Config | None = None,
        models: Sequence[Model] | None = None,
    ) -> "Harness":
        """Construct a harness with sensible defaults for every component.

        Pass ``models`` to inject a scripted model, a second provider, or a
        routing set. The default is one DeepSeek model, which is all the demo
        needs.
        """
        config = config or Config.load()
        if config.run_id is None:
            config.run_id = new_run_id()

        registry = default_registry(config.workspace, config.tool_timeout_s)

        actions = ActionInterface(registry)                                  # I_act
        observations = ObservationInterface(config.observation_chars)        # I_obs
        context = ContextManager(config.context_budget_tokens)               # C
        store = StateStore(config.runs_dir, run_id=config.run_id)            # S
        governance = Governance(                                             # V
            workspace=Path(config.workspace),
            max_steps=config.max_steps,
            tool_names=registry.names(),
        )
        loop = ControlLoop(                                                  # L
            config=config,
            models=list(models) if models is not None else [DeepSeekModel(config)],
            context=context,
            actions=actions,
            observations=observations,
            store=store,
            governance=governance,
        )
        return cls(
            config=config,
            context=context,
            actions=actions,
            observations=observations,
            store=store,
            governance=governance,
            loop=loop,
        )
