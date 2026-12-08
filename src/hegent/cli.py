"""Command line entry point: ``python -m hegent "your task"``.

The CLI is glue, not harness -- it does no reasoning, no policy and no
persistence of its own. It exists so the loop is boring to run.
"""

from __future__ import annotations

import argparse
import json
import sys

from .config import Config
from .control import RunResult
from .harness import Harness
from .llm import ScriptedModel, demo_script


def _print_result(result: RunResult, verbose: bool = True) -> None:
    if verbose:
        for outcome in result.outcomes:
            print(f"\n\033[1mstep {outcome.index}\033[0m  model={outcome.model}")
            if outcome.thought:
                print(f"  think: {outcome.thought}")
            args = json.dumps(outcome.action.args, ensure_ascii=False)
            print(f"  act  : {outcome.action.tool}({args[:120]})")
            status = "allowed" if outcome.verdict.allowed else f"denied: {outcome.verdict.reason}"
            print(f"  gate : {status}")
            body = outcome.observation.summary.strip()
            for line in body.splitlines()[:8]:
                print(f"         {line}")
            if not outcome.observation.ok:
                print("  (failure)")

    print("\n" + "=" * 60)
    print(f"answer  : {result.answer}")
    print(f"steps   : {result.steps}  finished: {result.finished}")
    if result.prompt_tokens or result.completion_tokens:
        print(f"tokens  : {result.prompt_tokens} in / {result.completion_tokens} out")
    print(f"run dir : {result.run_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hegent", description="A minimal agent harness.")
    parser.add_argument("task", nargs="?", help="what the agent should accomplish")
    parser.add_argument("--offline", action="store_true", help="use the scripted model; no API key needed")
    parser.add_argument("--resume", action="store_true", help="continue the newest run in the runs dir")
    parser.add_argument("--max-steps", type=int, default=None, help="override the step budget")
    parser.add_argument("--runs-dir", default=None, help="where run logs are written")
    args = parser.parse_args(argv)

    overrides = {}
    if args.max_steps:
        overrides["max_steps"] = args.max_steps
    if args.runs_dir:
        overrides["runs_dir"] = args.runs_dir
    config = Config.load(**overrides)

    models = None
    if args.offline:
        models = [ScriptedModel(demo_script())]

    try:
        harness = Harness.build(config, models=models)
        if args.resume:
            result = harness.resume()
        else:
            if not args.task:
                parser.error("a task is required unless --resume is used")
            result = harness.run(args.task)
    except NotImplementedError as exc:
        print(f"\nharness incomplete: {exc}", file=sys.stderr)
        print("fill the blanks first: python scripts/check_blanks.py", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 2

    _print_result(result)
    return 0 if result.finished else 1


if __name__ == "__main__":
    sys.exit(main())
