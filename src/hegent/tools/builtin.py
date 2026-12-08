"""The five tools the demo agent can call.

Each tool is a factory closure binding the workspace and timeout, so no global
state leaks between runs. Every tool returns a ToolOutcome and never raises on
user-level failure -- raising is the action interface's problem to absorb, but
a tool that returns a clean failure gives the model a better observation.

The tools know nothing about policy. What may be called, and from where, is
the governance layer's decision.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from ..action import ToolRegistry
from ..types import ToolOutcome, ToolSpec

MAX_DIR_ENTRIES = 200


def _resolve(workspace: Path, raw: str) -> Path:
    path = Path(raw or ".")
    return (path if path.is_absolute() else workspace / path).resolve()


def make_shell(workspace: Path, timeout_s: int) -> ToolSpec:
    def run(args: dict[str, Any]) -> ToolOutcome:
        command = str(args.get("command", "")).strip()
        if not command:
            return ToolOutcome(ok=False, output="empty command")
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=workspace,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return ToolOutcome(ok=False, output=f"timed out after {timeout_s}s: {command}")
        output = proc.stdout or ""
        if proc.stderr:
            output += ("\n[stderr]\n" if output else "") + proc.stderr
        return ToolOutcome(
            ok=proc.returncode == 0,
            output=output,
            exit_code=proc.returncode,
            data={"command": command},
        )

    return ToolSpec(
        name="shell",
        description="Run a shell command in the workspace and return stdout/stderr.",
        parameters={
            "type": "object",
            "properties": {"command": {"type": "string", "description": "shell command"}},
            "required": ["command"],
        },
        fn=run,
    )


def make_read_file(workspace: Path) -> ToolSpec:
    def run(args: dict[str, Any]) -> ToolOutcome:
        path = _resolve(workspace, str(args.get("path", "")))
        if not path.is_file():
            return ToolOutcome(ok=False, output=f"no such file: {path}")
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return ToolOutcome(ok=False, output=f"cannot read {path}: {exc}")
        return ToolOutcome(ok=True, output=text, data={"path": str(path)})

    return ToolSpec(
        name="read_file",
        description="Read a UTF-8 text file and return its contents.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string", "description": "workspace-relative path"}},
            "required": ["path"],
        },
        fn=run,
    )


def make_write_file(workspace: Path) -> ToolSpec:
    def run(args: dict[str, Any]) -> ToolOutcome:
        path = _resolve(workspace, str(args.get("path", "")))
        content = args.get("content", "")
        if not isinstance(content, str):
            return ToolOutcome(ok=False, output="content must be a string")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        except OSError as exc:
            return ToolOutcome(ok=False, output=f"cannot write {path}: {exc}")
        return ToolOutcome(ok=True, output=f"wrote {len(content)} chars to {path}", data={"path": str(path)})

    return ToolSpec(
        name="write_file",
        description="Create or overwrite a UTF-8 text file in the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "workspace-relative path"},
                "content": {"type": "string", "description": "file contents"},
            },
            "required": ["path", "content"],
        },
        fn=run,
    )


def make_list_dir(workspace: Path) -> ToolSpec:
    def run(args: dict[str, Any]) -> ToolOutcome:
        path = _resolve(workspace, str(args.get("path", ".")))
        if not path.is_dir():
            return ToolOutcome(ok=False, output=f"not a directory: {path}")
        try:
            entries = sorted(path.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            return ToolOutcome(ok=False, output=f"cannot list {path}: {exc}")
        lines = [f"{e.name}/" if e.is_dir() else e.name for e in entries[:MAX_DIR_ENTRIES]]
        if len(entries) > MAX_DIR_ENTRIES:
            lines.append(f"... {len(entries) - MAX_DIR_ENTRIES} more entries")
        return ToolOutcome(ok=True, output="\n".join(lines) or "(empty directory)", data={"path": str(path)})

    return ToolSpec(
        name="list_dir",
        description="List the entries of a workspace directory.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string", "description": "directory, default '.'"}},
            "required": [],
        },
        fn=run,
    )


def make_update_plan() -> ToolSpec:
    def run(args: dict[str, Any]) -> ToolOutcome:
        steps = args.get("steps")
        if not isinstance(steps, list) or not steps:
            return ToolOutcome(ok=False, output="steps must be a non-empty list of strings")
        return ToolOutcome(
            ok=True,
            output="plan updated:\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)),
            data={"plan": [str(s) for s in steps]},
        )

    return ToolSpec(
        name="update_plan",
        description="Replace the current plan with a short ordered list of steps.",
        parameters={
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "ordered steps, short phrases",
                }
            },
            "required": ["steps"],
        },
        fn=run,
    )


def make_finish() -> ToolSpec:
    def run(args: dict[str, Any]) -> ToolOutcome:
        answer = args.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            return ToolOutcome(ok=False, output="answer must be a non-empty string")
        return ToolOutcome(ok=True, output="task complete", data={"answer": answer})

    return ToolSpec(
        name="finish",
        description="End the run and return the final answer to the user.",
        parameters={
            "type": "object",
            "properties": {"answer": {"type": "string", "description": "final answer"}},
            "required": ["answer"],
        },
        fn=run,
    )


def default_registry(workspace: Path, timeout_s: int = 30) -> ToolRegistry:
    """The demo toolset, registered in the order the model will see."""
    registry = ToolRegistry()
    for spec in (
        make_list_dir(workspace),
        make_read_file(workspace),
        make_write_file(workspace),
        make_shell(workspace, timeout_s),
        make_update_plan(),
        make_finish(),
    ):
        registry.register(spec)
    return registry
