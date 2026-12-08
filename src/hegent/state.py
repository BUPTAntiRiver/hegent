"""S -- state and artifact store.

One run is one directory::

    .hegent/runs/<run_id>/
      events.jsonl     append-only log; the source of truth
      state.json       last checkpoint (fast resume, not authoritative)
      artifacts/       files the agent produced and kept on purpose

The event log makes two properties true, and both are why this component
exists at all:

* **Recoverability** -- a crash is a truncated log; replay rebuilds the run.
* **Auditability** -- what the agent saw, decided and did is a file you can
  diff, not a Python object that vanished when the process died.

Event schema (one JSON object per line)::

    {"t": "message",  "role": "user"|"assistant"|"system", "content": str, "name": str|null}
    {"t": "step",     "index": int, "tool": str, "ok": bool}
    {"t": "plan",     "steps": [str, ...]}
    {"t": "artifact", "name": str, "path": str}
    {"t": "finish",   "answer": str|null, "steps": int}

Every event is stamped with ``ts`` when it is appended.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .types import Message, Role


@dataclass(slots=True)
class ResumeState:
    """Enough state to continue a run that was interrupted."""

    task: str = ""
    step: int = 0
    plan: list[str] = field(default_factory=list)
    history: list[Message] = field(default_factory=list)
    finished: bool = False
    answer: str | None = None


class StateStore:
    def __init__(self, root: Path, run_id: str) -> None:
        self.root = Path(root)
        self.run_id = run_id
        self.dir = self.root / run_id
        self.dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------------------
    @property
    def events_path(self) -> Path:
        return self.dir / "events.jsonl"

    @property
    def artifacts_dir(self) -> Path:
        path = self.dir / "artifacts"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def append(self, event: dict[str, Any]) -> None:
        """Append one event to the log (called by the control loop)."""
        payload = {"ts": round(time.time(), 3), **event}
        with self.events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def events(self) -> list[dict[str, Any]]:
        """Read the log back. A partially written last line is skipped."""
        if not self.events_path.is_file():
            return []
        out: list[dict[str, Any]] = []
        for line in self.events_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # torn write: the process died mid-append
        return out

    def checkpoint(self, state: Any) -> None:
        """Persist the loop state in a human-readable form (best effort)."""
        snapshot = {
            "run_id": self.run_id,
            "task": getattr(state, "task", ""),
            "step": getattr(state, "step", 0),
            "plan": list(getattr(state, "plan", [])),
            "finished": getattr(state, "finished", False),
            "answer": getattr(state, "answer", None),
        }
        (self.dir / "state.json").write_text(
            json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    # ---------------------------------------------------------------- B08 ---
    def save_artifact(self, name: str, data: str | bytes) -> Path:
        """Keep a produced file under ``artifacts/`` and log it.

        Contract:
          * reject a ``name`` that is empty or tries to escape -- absolute
            paths and ``..`` components are refusals, not silent rewrites;
          * create parent directories for nested names like ``notes/plan.md``;
          * write text as UTF-8 and bytes verbatim;
          * append ``{"t": "artifact", "name": ..., "path": ...}`` with a path
            relative to the run directory;
          * return the absolute path written.

        This is the difference between an agent that produces output and one
        that produces evidence.
        """
        pure = Path(name)
        if not name or pure.is_absolute() or ".." in pure.parts:
            raise ValueError(f"artifact name must be a relative path inside the run: {name!r}")
        target = self.artifacts_dir / pure
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            target.write_bytes(data)
        else:
            target.write_text(str(data), encoding="utf-8")
        self.append(
            {"t": "artifact", "name": name, "path": str(target.relative_to(self.dir))}
        )
        return target

    # ---------------------------------------------------------------- B09 ---
    def load_latest(self) -> ResumeState:
        """Replay this run's event log into a ResumeState.

        Contract:
          * fold ``message`` events into ``history`` (role parsed into Role);
          * ``step`` is the number of ``step`` events;
          * ``plan`` comes from the last ``plan`` event, default empty;
          * ``finished``/``answer`` come from a ``finish`` event when present;
          * ``task`` is the first user message, or ``""``;
          * unknown event types are ignored, so the log format can grow.

        Resuming should be indistinguishable from never having crashed.
        """
        state = ResumeState()
        for event in self.events():
            kind = event.get("t")
            if kind == "message":
                message = Message(
                    role=Role(event["role"]),
                    content=event.get("content") or "",
                    name=event.get("name"),
                )
                state.history.append(message)
                if not state.task and message.role is Role.USER:
                    state.task = message.content
            elif kind == "step":
                state.step += 1
            elif kind == "plan":
                state.plan = [str(step) for step in event.get("steps") or []]
            elif kind == "finish":
                state.finished = True
                state.answer = event.get("answer")
        return state
