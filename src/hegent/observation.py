"""I_obs -- the observation interface.

Transforms raw environment signals (stdout, exit codes, file contents, user
text) into Observation objects that are small, typed and safe to put in the
model's context.

    I_obs : raw signal -> Observation(kind, summary, ok, raw, meta)

Two invariants the rest of the harness relies on:

* ``summary`` is bounded, so one noisy command cannot destroy the context.
* ``raw`` is kept out of context and handed to the state store instead.
"""

from __future__ import annotations

import typing_extensions

from .types import Observation, ToolOutcome


class ObservationInterface:
    def __init__(self, char_limit: int = 4000) -> None:
        self.char_limit = char_limit

    # ---------------------------------------------------------------- B01 ---
    def clip(self, text: str, limit: int | None = None) -> str:
        """Reduce ``text`` to at most ``limit`` characters without losing its ends.

        Contract:
          * short input comes back unchanged;
          * long input is cut so the result is <= limit and clearly marked as cut;
          * both the beginning and the end survive (errors live at the end);
          * ``limit`` defaults to ``self.char_limit``.

        This single function is the cheapest context-engineering win in the
        whole harness: the difference between a 4 KB observation and a 4 MB one.
        """
        # raise NotImplementedError("B01 obs.clip: fill this in (see BLANKS.md)")
        if not limit:
            limit = self.char_limit
        if len(text) > limit:
            return text[: limit // 2] + text[-limit // 2 :]
        return text

    # ---------------------------------------------------------------- B02 ---
    def from_tool_result(self, tool: str, outcome: ToolOutcome) -> Observation:
        """Turn a raw tool outcome into an Observation.

        Contract:
          * ``kind`` is ``"tool_result"``;
          * ``ok`` mirrors ``outcome.ok``;
          * ``summary`` is the clipped output plus a one-line header naming the
            tool and, when present, the exit code -- the model must be able to
            tell success from failure without reading the whole blob;
          * ``raw`` carries the untouched ``outcome``;
          * ``meta`` records enough to debug later (tool name, exit code, byte count).

        Do not put the raw payload in ``summary``.
        """
        # raise NotImplementedError(
        #     "B02 obs.from_tool_result: fill this in (see BLANKS.md)"
        # )
        return Observation(
            kind="tool_result",
            summary=self.clip(outcome.output)
            + f"\ntool: {tool}, exit code: {outcome.exit_code}",
            ok=outcome.ok,
            raw=outcome,
            meta={"tool name": tool, "exit code": outcome.exit_code},
        )

    # ----------------------------------------------------------------------
    def from_user(self, text: str) -> Observation:
        return Observation(kind="user", summary=self.clip(text), ok=True)

    def from_repair(self, reason: str) -> Observation:
        """A governance or parse failure, framed as feedback the model can act on."""
        return Observation(
            kind="reflection",
            summary=self.clip(reason),
            ok=False,
            meta={"source": "verification"},
        )
