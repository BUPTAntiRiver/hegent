"""The six harness components, one module each.

Reference decomposition (from the article)::

    H = <I_obs, C, L, I_act, S, V>

    I_obs   observation.py   raw signal -> bounded Observation
    C       context.py       what enters the window, in what form
    L       control.py       the observe-reason-act-feedback loop
    I_act   action.py        model text -> Action -> tool -> ToolOutcome
    S       state.py         append-only event log + artifacts + resume
    V       verify.py        pre-flight policy, post-hoc feedback

The blanks are listed in ``hegent.blanks`` and rendered by
``scripts/check_blanks.py``.
"""

from .action import ActionInterface, ActionParseError, ToolRegistry
from .config import Config
from .context import ContextManager
from .control import ControlLoop, LoopState, RunResult, StepOutcome
from .harness import Harness
from .observation import ObservationInterface
from .state import ResumeState, StateStore
from .types import Action, Message, Observation, Role, ToolOutcome, ToolSpec, Verdict
from .verify import Governance

__version__ = "0.1.0"

__all__ = [
    "Action",
    "ActionInterface",
    "ActionParseError",
    "Config",
    "ContextManager",
    "ControlLoop",
    "Governance",
    "Harness",
    "LoopState",
    "Message",
    "Observation",
    "ObservationInterface",
    "ResumeState",
    "Role",
    "RunResult",
    "StateStore",
    "StepOutcome",
    "ToolOutcome",
    "ToolRegistry",
    "ToolSpec",
    "Verdict",
]
