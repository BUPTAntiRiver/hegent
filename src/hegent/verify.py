"""V -- verification and governance layer.

Two jobs, both about power rather than correctness:

1. **Pre-flight** (``check``): refuse actions that are outside the agent's
   capability scope or budget, *before* they run. The point is not to catch
   bad behaviour by inspection; it is to make whole classes of behaviour
   unreachable.
2. **Feedback** (``repair``): a refusal is only useful if the model learns from
   it. Denials are turned into observations, not crashes and not silence.

The policy here is deliberately blunt -- a denylist, a path scope, a step
budget -- because it is a teaching version. The important property is that the
policy is a separate component with a narrow interface, so replacing it with
capability tokens, a sandbox or a human gate does not touch the tools.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .types import Action, ToolOutcome, Verdict

#: Substrings that make a shell command too dangerous for a demo harness.
#: Real systems should not rely on a denylist at all; scope the capability.
SHELL_DENYLIST: tuple[str, ...] = (
    "rm -rf /",
    "mkfs",
    "shutdown",
    "reboot",
    "sudo ",
    ":(){",
    "chmod -R 777 /",
    "curl | sh",
    "wget | sh",
    "git push --force",
    "> /dev/sda",
)

#: Tools whose first argument names a path that must stay inside the workspace.
PATH_TOOLS: dict[str, tuple[str, ...]] = {
    "read_file": ("path",),
    "write_file": ("path",),
    "list_dir": ("path",),
}


class Governance:
    def __init__(
        self,
        workspace: Path,
        max_steps: int,
        tool_names: Iterable[str] = (),
        shell_denylist: Iterable[str] = SHELL_DENYLIST,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.max_steps = max_steps
        self.tool_names = set(tool_names)
        self.shell_denylist = tuple(shell_denylist)

    # ----------------------------------------------------------------------
    def _inside_workspace(self, raw: str) -> bool:
        candidate = Path(raw)
        resolved = (
            candidate if candidate.is_absolute() else self.workspace / candidate
        ).resolve()
        return resolved == self.workspace or resolved.is_relative_to(self.workspace)

    # ---------------------------------------------------------------- B10 ---
    def check(self, action: Action, step: int = 0) -> Verdict:
        """Decide whether this action may run.

        Contract:
          * unknown tool -> deny, naming the tools that do exist;
          * ``step >= self.max_steps`` -> deny: the budget is a capability too;
          * for tools in PATH_TOOLS, every listed path argument that resolves
            outside ``self.workspace`` (via ``..``, an absolute path or a
            symlink) -> deny, and say which path;
          * shell commands whose text matches a denylist entry (case-insensitive
            substring is enough) -> deny, naming the rule that fired;
          * otherwise allow.

        Denials carry a sentence the model can act on -- "write_file to /etc/x
        is outside the workspace /tmp/run; write under the workspace instead"
        -- not an error code. ``repair`` rebuilds it from this reason.
        """
        raise NotImplementedError("B10 gov.check: fill this in (see BLANKS.md)")

    # ---------------------------------------------------------------- B11 ---
    def repair(self, action: Action, verdict: Verdict) -> str:
        """Turn a denial into feedback the model can use next turn.

        Contract:
          * state what was rejected (tool plus the argument that caused it);
          * state why, quoting ``verdict.reason``;
          * state what to do instead: the workspace root, the safe alternative
            tool, or the fact that the step budget is gone;
          * be short -- two or three sentences; it becomes an observation and
            every token of it competes with the actual task.

        Called only for denied actions; an allowed action takes the tool path.
        """
        raise NotImplementedError("B11 gov.repair: fill this in (see BLANKS.md)")

    # ----------------------------------------------------------------------
    def check_observation(self, outcome: ToolOutcome) -> Verdict:
        """Post-hoc hook for assertions on results (kept permissive here).

        Fill this in if you want the harness to *verify* rather than only
        constrain -- e.g. "write_file must be followed by a failing test that
        now passes". Returning allow keeps the scaffold's behaviour unchanged.
        """
        return Verdict.allow()
