#!/usr/bin/env python3
"""Wire the six components by hand -- the harness without the factory.

`Harness.build()` hides the composition; this file shows it. Read top to bottom:
one comment per component of ``H = <I_obs, C, L, I_act, S, V>``, then a run.

    python examples/run_demo.py                      # real model, needs DEEPSEEK_API_KEY
    python examples/run_demo.py --offline            # scripted model, no key
    python examples/run_demo.py --offline "your task here"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hegent.action import ActionInterface              # noqa: E402
from hegent.config import Config, new_run_id           # noqa: E402
from hegent.context import ContextManager              # noqa: E402
from hegent.control import ControlLoop                 # noqa: E402
from hegent.llm import DeepSeekModel, ScriptedModel, demo_script  # noqa: E402
from hegent.observation import ObservationInterface    # noqa: E402
from hegent.state import StateStore                    # noqa: E402
from hegent.tools.builtin import default_registry      # noqa: E402
from hegent.verify import Governance                   # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Hand-wired harness demo.")
    parser.add_argument("task", nargs="?", default="List the files in this project and say what it is.")
    parser.add_argument("--offline", action="store_true", help="scripted model, no API key")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    config = Config.load(workspace=ROOT, runs_dir=ROOT / ".hegent" / "runs")

    # S -- every turn is appended to .hegent/runs/<run_id>/events.jsonl.
    store = StateStore(config.runs_dir, run_id=new_run_id())

    # I_obs -- bounds what the model is allowed to read in one observation.
    observations = ObservationInterface(config.observation_chars)

    # C -- builds the prompt; re-injects the plan so compaction cannot lose it.
    context = ContextManager(config.context_budget_tokens)

    # I_act -- the toolset, plus the decoder that turns text into a call.
    registry = default_registry(config.workspace, config.tool_timeout_s)
    actions = ActionInterface(registry)

    # V -- the only component allowed to say "no" before a tool runs.
    governance = Governance(config.workspace, config.max_steps, registry.names())

    # M -- the model. The harness treats both of these identically.
    model = ScriptedModel(demo_script()) if args.offline else DeepSeekModel(config)

    # L -- the loop. It owns order and budget; it owns none of the work.
    loop = ControlLoop(
        config=config,
        models=[model],
        context=context,
        actions=actions,
        observations=observations,
        store=store,
        governance=governance,
    )

    result = loop.run(args.task)

    if not args.quiet:
        for step in result.outcomes:
            print(f"\nstep {step.index} [{step.model}] -> {step.action.tool}")
            print(f"  thought : {step.thought or '(none)'}")
            print(f"  gate    : {'allow' if step.verdict.allowed else 'deny: ' + step.verdict.reason}")
            for line in step.observation.summary.strip().splitlines()[:6]:
                print(f"  observe : {line}")

    print("\n" + "=" * 64)
    print(f"answer  : {result.answer}")
    print(f"steps   : {result.steps}  finished: {result.finished}")
    print(f"run dir : {result.run_dir}")
    print(f"events  : {store.events_path}")
    return 0 if result.finished else 1


if __name__ == "__main__":
    sys.exit(main())
