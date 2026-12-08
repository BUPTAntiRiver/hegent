"""C -- the context manager.

Decides what enters the model's context, in which order and in which form:

    prompt = system(role, protocol, tool catalog, task, plan) + history

Three levers, deliberately separated:

* ``build_system``  -- what the model is told once (stable prefix, cache friendly);
* ``build``         -- which history survives into this turn;
* ``compact``       -- what happens when the history outgrows the budget.

The plan is *not* stored in the history; it is re-injected into the system
message on every turn. That is the recitation trick: a compacted history cannot
lose the goal, because the goal lives outside it.
"""

from __future__ import annotations

from typing import Sequence

from .types import Message, Role, ToolSpec  # Role is used by the blanks (B03-B05)

SYSTEM_TEMPLATE = """\
You are the reasoning core of a minimal agent. You cannot touch the world
directly: every action goes through one tool call, and the harness executes it.

Reply with exactly one JSON object and nothing else -- no prose, no markdown:

{"thought": "<one or two sentences of reasoning>",
 "tool": "<tool name>",
 "args": {<arguments for that tool>}}

Rules:
1. One action per turn. The harness returns the result as an <observation>.
2. When an observation is an error, change your approach; never repeat the
   same failing call.
3. Call `finish` when the task is done, with the final answer in args.answer.
4. Keep files you produce under the workspace. Ask for no permissions you do
   not have: the harness refuses actions outside policy.

Tools:
$TOOLS

Task:
$TASK

Current plan:
$PLAN
"""


class ContextManager:
    def __init__(self, budget_tokens: int = 24_000, recent_keep: int = 12) -> None:
        self.budget_tokens = budget_tokens
        self.recent_keep = recent_keep

    # ----------------------------------------------------------------------
    @staticmethod
    def estimate_tokens(messages: Sequence[Message]) -> int:
        """Cheap proxy for token count: ~4 chars per token plus per-message overhead."""
        return sum(max(1, len(m.content) // 4) for m in messages) + 4 * len(messages)

    @staticmethod
    def tool_catalog(specs: Sequence[ToolSpec]) -> str:
        """Render tool specs as compact text: one line per tool, '*' = required."""
        lines: list[str] = []
        for spec in specs:
            properties = spec.parameters.get("properties", {})
            required = set(spec.parameters.get("required", []))
            args = (
                ", ".join(
                    f"{name}{'*' if name in required else ''}" for name in properties
                )
                or "(no arguments)"
            )
            lines.append(f"- {spec.name}({args}): {spec.description}")
        return "\n".join(lines)

    # ---------------------------------------------------------------- B03 ---
    def build_system(
        self, task: str, plan: Sequence[str], specs: Sequence[ToolSpec]
    ) -> Message:
        """Compose the one system message for this turn.

        Contract:
          * fill SYSTEM_TEMPLATE's ``$TOOLS``, ``$TASK``, ``$PLAN`` slots;
          * the plan renders as a numbered list, or something explicit like
            ``(none yet)`` when empty;
          * the result is a single ``Message(role=Role.SYSTEM, ...)``;
          * keep it stable across turns except for the plan -- a changing
            prefix throws away the model's prompt cache.
        """
        # raise NotImplementedError("B03 ctx.build_system: fill this in (see BLANKS.md)")
        if plan:
            plan_text = "\n".join(f"{i + 1}. {step}" for i, step in enumerate(plan))
        else:
            plan_text = "(none yet)"

        content = (
            SYSTEM_TEMPLATE.replace("$TOOLS", self.tool_catalog(specs))
            .replace("$TASK", task)
            .replace("$PLAN", plan_text)
        )
        return Message(role=Role.SYSTEM, content=content)

    # ---------------------------------------------------------------- B04 ---
    def build(
        self,
        task: str,
        plan: Sequence[str],
        history: Sequence[Message],
        specs: Sequence[ToolSpec],
    ) -> list[Message]:
        """Assemble the full message list handed to the model this turn.

        Contract:
          * the system message comes first, exactly once;
          * the history follows in order, oldest first, newest last;
          * if system + history exceeds ``self.budget_tokens``, the history is
            first passed through ``self.compact``;
          * never return a system message from the history -- the history is
            body only, so compaction can drop it wholesale.
        """
        # raise NotImplementedError("B04 ctx.build: fill this in (see BLANKS.md)")
        system = self.build_system(task, plan, specs)
        history = [h for h in history if h.role != Role.SYSTEM]
        if self.estimate_tokens([system] + list(history)) > self.budget_tokens:
            history = self.compact(history)
        return [system] + list(history)

    # ---------------------------------------------------------------- B05 ---
    def compact(self, history: Sequence[Message]) -> list[Message]:
        """Shrink a too-long history without losing the thread.

        Contract:
          * keep the newest ``self.recent_keep`` messages verbatim -- the last
            observation is why the model is about to act;
          * replace everything older with one synthetic message that says how
            many messages were dropped and preserves the conclusion, not the
            transcript;
          * if the history is already short enough, return it unchanged;
          * return a list the same shape as the input.

        Summarising with the model is also valid here and is what production
        harnesses do; the offline variant must not need a model call.
        """
        # raise NotImplementedError("B05 ctx.compact: fill this in (see BLANKS.md)")
        keep = max(1, self.recent_keep)
        if len(history) <= keep:
            return list(history)
        dropped = history[:-keep]
        recent = list(history[-keep:])
        note = Message(
            role=Role.USER,
            content=f"Content compacted: {len(dropped)} earlier messages omitted.",
        )
        return [note, *recent]
