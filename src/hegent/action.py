"""I_act -- the action interface.

Maps model output to executable operations and back:

    model text -> Action -> tool function -> ToolOutcome

Two halves, both blanks: decoding (``parse``) and execution (``dispatch``).
Everything a tool throws, times out on or refuses becomes a ToolOutcome, never
an exception that escapes the loop. The loop must survive a tool that fails.
"""

from __future__ import annotations

import json
import re  # noqa: F401 - handy for the fenced-JSON handling in parse()
from typing import Any

from .types import Action, ToolOutcome, ToolSpec


class ActionParseError(ValueError):
    """The model's reply did not contain a usable action."""


class ToolRegistry:
    """Name -> ToolSpec. Registration order is the order the model sees."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"tool already registered: {spec.name}")
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def names(self) -> list[str]:
        return list(self._specs)

    def __contains__(self, name: object) -> bool:
        return name in self._specs

    def __len__(self) -> int:
        return len(self._specs)


class ActionInterface:
    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    def specs(self) -> list[ToolSpec]:
        """The tool descriptions the context manager renders into the prompt."""
        return self.registry.specs()

    # ----------------------------------------------------------------------
    @staticmethod
    def _validate(spec: ToolSpec, args: dict[str, Any]) -> str | None:
        """Schema-lite check: required keys present, no unknown keys. None = fine."""
        schema = spec.parameters
        missing = [k for k in schema.get("required", []) if k not in args]
        if missing:
            return f"missing required argument(s): {', '.join(missing)}"
        properties = schema.get("properties", {})
        unknown = [k for k in args if k not in properties]
        if unknown:
            return f"unknown argument(s): {', '.join(unknown)}; expected: {', '.join(properties)}"
        return None

    # ---------------------------------------------------------------- B06 ---
    def parse(self, text: str) -> Action:
        """Decode one action from the model's raw reply.

        Contract:
          * find the JSON object in ``text`` -- models wrap it in ```json fences,
            prefix it with "Sure, here is the action:" or add a trailing sentence;
          * accept either the documented envelope
            ``{"thought": ..., "tool": ..., "args": {...}}`` or a bare
            ``{"tool": ..., "args": {...}}``;
          * require a non-empty string ``tool``; ``args`` defaults to ``{}`` and
            must be a dict; ``thought`` defaults to ``""``;
          * put the original text in ``Action.raw``;
          * raise ``ActionParseError`` with a message the model can read and
            act on when no usable object exists. The loop turns that exception
            into corrective feedback, so the message is part of the interface.

        Do not use a bare ``json.loads(text)``: it fails on every real reply.
        """
        cleaned = re.sub(r"```(?:json|JSON)?", "", text).strip()
        start = cleaned.find("{")
        if start == -1:
            raise ActionParseError(
                "no JSON object in reply; reply with exactly one object like "
                '{"thought": "...", "tool": "...", "args": {...}}'
            )
        depth = 0
        in_string = False
        escaped = False
        end = -1
        for index in range(start, len(cleaned)):
            char = cleaned[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = index
                    break
        if end == -1:
            raise ActionParseError("unbalanced braces in reply; the JSON object was never closed")
        try:
            payload = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ActionParseError(
                f"reply was not valid JSON ({exc.msg}); fix the object syntax"
            ) from exc
        if not isinstance(payload, dict):
            raise ActionParseError("the action must be a JSON object")
        tool = payload.get("tool")
        if not isinstance(tool, str) or not tool.strip():
            raise ActionParseError('the action needs a non-empty "tool" string')
        args = payload.get("args", {}) or {}
        if not isinstance(args, dict):
            raise ActionParseError('"args" must be a JSON object')
        thought = payload.get("thought", "")
        if not isinstance(thought, str):
            thought = str(thought)
        return Action(tool=tool.strip(), args=args, thought=thought, raw=text)

    # ---------------------------------------------------------------- B07 ---
    def dispatch(self, action: Action) -> ToolOutcome:
        """Execute one action and return the result -- always a ToolOutcome.

        Contract:
          * unknown tool -> ``ToolOutcome(ok=False, ...)`` listing what exists;
          * schema violation (see ``_validate``) -> failed outcome, not an exception;
          * exceptions and timeouts raised by the tool -> failed outcome whose
            text names the exception type and message;
          * successful tools pass their own ToolOutcome through untouched;
          * ``ToolOutcome.data`` from the tool is preserved.

        A crash in a tool must never cancel the run. That is the harness's job.
        """
        spec = self.registry.get(action.tool)
        if spec is None:
            available = ", ".join(self.registry.names())
            return ToolOutcome(
                ok=False, output=f"unknown tool {action.tool!r}; available: {available}"
            )
        problem = self._validate(spec, action.args)
        if problem:
            return ToolOutcome(ok=False, output=f"invalid arguments for {action.tool}: {problem}")
        try:
            return spec.fn(action.args)
        except Exception as exc:
            return ToolOutcome(
                ok=False,
                output=f"tool {action.tool!r} failed: {type(exc).__name__}: {exc}",
                data={"exception": type(exc).__name__},
            )
