#!/usr/bin/env python3
"""Report fill-in-the-blank progress, or regenerate BLANKS.md.

A blank counts as *filled* when its function no longer raises
``NotImplementedError("Bxx ...")``. The check is static (AST only), so it works
even when the package cannot import its dependencies.

    python scripts/check_blanks.py          # progress table
    python scripts/check_blanks.py --open   # only what is left
    python scripts/check_blanks.py --md > BLANKS.md
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from hegent.blanks import BLANKS, COMPONENT_MODULES, COMPONENT_TITLES  # noqa: E402

BAR = "=" * 72


def discover() -> dict[str, str]:
    """Map blank id -> 'path::function' for every stub still in the source."""
    found: dict[str, str] = {}
    for path in sorted((SRC / "hegent").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for child in ast.walk(node):
                if not isinstance(child, ast.Raise) or not isinstance(child.exc, ast.Call):
                    continue
                func = child.exc.func
                name = getattr(func, "id", getattr(func, "attr", ""))
                if name != "NotImplementedError" or not child.exc.args:
                    continue
                arg = child.exc.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    token = arg.value.split(" ", 1)[0]
                    if token.startswith("B") and token[1:].isdigit():
                        found[token] = f"{path.relative_to(ROOT)}::{node.name}"
    return found


def rows() -> list[tuple[object, bool, str]]:
    open_stubs = discover()
    return [(blank, blank.id not in open_stubs, open_stubs.get(blank.id, "")) for blank in BLANKS]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fill-in-the-blank progress report.")
    parser.add_argument("--md", action="store_true", help="regenerate BLANKS.md instead of reporting")
    parser.add_argument("--open", action="store_true", help="show only unfilled blanks")
    args = parser.parse_args(argv)

    if args.md:
        print(render_markdown())
        return 0

    table = rows()
    filled = sum(1 for _, done, _ in table if done)
    total = len(table)
    width = max(len(b.symbol) for b, _, _ in table)
    width = max(width, len("symbol"))
    print(BAR)
    print(f"hegent · {filled}/{total} blanks filled")
    print(BAR)

    current: str | None = None
    for blank, done, location in table:
        if args.open and done:
            continue
        if blank.component != current:
            current = blank.component
            label = f"{blank.component} · {COMPONENT_TITLES[blank.component]}"
            print(f"\n{label}")
            print("-" * len(label))
        mark = "[x]" if done else "[ ]"
        symbol = blank.symbol.ljust(width)
        print(f"  {mark} {blank.id}  {symbol}  {blank.title}")

    missing = [b.id for b, done, _ in table if not done]
    stray = sorted(set(discover()) - {b.id for b in BLANKS})
    print()
    if stray:
        print(f"warning: unknown stub ids in source: {', '.join(stray)}")
    if missing:
        print(f"next: {missing[0]} -- {next(b.title for b in BLANKS if b.id == missing[0])}")
        print(f"remaining: {len(missing)} blank(s)")
    else:
        print("all blanks filled -- run: pytest -q && python -m hegent --offline 'say hello'")
    return 0


def render_markdown() -> str:
    table = rows()
    lines: list[str] = []
    add = lines.append

    add("# Fill in the blanks")
    add("")
    add(
        "The harness is `H = <I_obs, C, L, I_act, S, V>`. Fourteen functions are"
        " left blank, ordered the way data flows through the loop. Everything around"
        " them -- types, wiring, tools, config, CLI, event schema -- is written."
    )
    add("")
    add("```bash")
    add("python scripts/check_blanks.py        # what is still open")
    add("python scripts/check_blanks.py --md > BLANKS.md   # regenerate this file")
    add("pytest -q                            # contract tests xfail while blanks are open")
    add("```")
    add("")
    add("**Rules.** Each stub raises `NotImplementedError` carrying its id. Keep the")
    add("signature, change only the body. One blank per commit lets `git diff` tell the")
    add("story of the harness.")
    add("")
    add("| # | Component | Function | Exercise |")
    add("|---|-----------|----------|----------|")
    for blank in BLANKS:
        location = f"`{blank.symbol}`"
        add(f"| {blank.id} | {blank.component} | {location} | {blank.title} |")
    add("")

    grouped: dict[str, list[object]] = {}
    for blank in BLANKS:
        grouped.setdefault(blank.component, []).append(blank)

    for component, items in grouped.items():
        add("---")
        add("")
        add(f"## {component} · {COMPONENT_TITLES[component]}")
        add("")
        for blank in items:
            add(f"### {blank.id} · {blank.title}")
            add("")
            module = COMPONENT_MODULES[blank.component]
            add(f"`src/hegent/{module}` → `{blank.symbol}`")
            add("")
            add(f"**Contract.** {blank.contract}")
            add("")
            add(f"**Approach.** {blank.hint}")
            add("")
            add(f"**Done when.** {blank.verify}")
            add("")

    add("---")
    add("")
    add("## After the last blank")
    add("")
    add("1. `pytest -q` -- the contract tests stop reporting `xfail` and start reporting `xpass`.")
    add("2. `python examples/run_demo.py --offline` -- the loop runs with a scripted model.")
    add("3. `python -m hegent \"list the files here\"` -- now with a real model.")
    add("4. Break something on purpose: shorten `context_budget_tokens`, deny a tool, raise")
    add("   `max_steps`. A harness you cannot stress is a harness you do not understand.")
    add("")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
