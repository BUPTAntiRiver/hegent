"""Core data types exchanged between the six harness components.

The types are deliberately small: everything the components pass to each other
is one of these objects, so changing a component's internals never changes the
shape of the system.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping


class Role(str, Enum):
    """Who authored a message.

    This scaffold feeds tool observations back to the model as ``user``
    messages (ReAct style). The native function-calling variant of the action
    interface would add a ``tool`` role here.
    """

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(slots=True)
class Message:
    """One entry of conversation history -- the memory image of a run."""

    role: Role
    content: str
    name: str | None = None

    def to_api(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": self.role.value, "content": self.content}
        if self.name:
            payload["name"] = self.name
        return payload

    @classmethod
    def from_api(cls, payload: Mapping[str, Any]) -> "Message":
        return cls(Role(payload["role"]), payload.get("content") or "", payload.get("name"))


@dataclass(slots=True)
class Observation:
    """An environment signal, reduced to something safe to put in context.

    ``summary`` is what the model sees. ``raw`` is the untouched payload: the
    state store keeps it, the context manager never does. That split is the
    whole point of the observation interface.
    """

    kind: str  # "tool_result" | "user" | "reflection"
    summary: str
    ok: bool = True
    raw: Any = None
    meta: dict[str, Any] = field(default_factory=dict)

    def render(self) -> str:
        tag = self.kind if self.ok else f"{self.kind}:error"
        return f"<observation kind={tag}>\n{self.summary}\n</observation>"


@dataclass(slots=True)
class ToolOutcome:
    """What a tool returns before the observation interface touches it."""

    ok: bool
    output: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    exit_code: int | None = None


@dataclass(slots=True)
class ToolSpec:
    """A tool as the harness sees it: schema for the model, callable for us."""

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[[dict[str, Any]], ToolOutcome]


@dataclass(slots=True)
class Action:
    """A tool call decoded from model output."""

    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    thought: str = ""
    raw: str = ""


@dataclass(slots=True)
class Verdict:
    """A governance decision about one action."""

    allowed: bool
    reason: str = ""

    @classmethod
    def allow(cls) -> "Verdict":
        return cls(True, "")

    @classmethod
    def deny(cls, reason: str) -> "Verdict":
        return cls(False, reason)
