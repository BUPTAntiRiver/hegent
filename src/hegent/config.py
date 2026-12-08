"""Runtime configuration for a harness instance.

Nothing here is blank: the shape of the runtime (budgets, paths, model endpoint)
is a design decision, not an exercise. Tune it while filling in the blanks.
"""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader: KEY=VALUE lines, no export, no interpolation."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def new_run_id() -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{secrets.token_hex(2)}"


@dataclass(slots=True)
class Config:
    # Model endpoint (DeepSeek is OpenAI-compatible).
    model: str = "deepseek-chat"
    base_url: str = "https://api.deepseek.com"
    api_key: str | None = None

    # Generation.
    temperature: float = 0.2
    max_turn_tokens: int = 2048

    # Budgets: the control loop and the governance layer both read these.
    max_steps: int = 16
    context_budget_tokens: int = 24_000
    observation_chars: int = 4_000
    tool_timeout_s: int = 30

    # Paths.
    workspace: Path = field(default_factory=Path.cwd)
    runs_dir: Path = field(default_factory=lambda: Path(".hegent/runs"))
    run_id: str | None = None

    @classmethod
    def load(cls, **overrides: Any) -> "Config":
        """Build a config from `.env` plus environment variables.

        Explicit keyword overrides win, which is what tests and examples use.
        """
        _load_dotenv(Path(".env"))
        cfg = cls(
            model=os.getenv("HEGENT_MODEL", "deepseek-chat"),
            base_url=os.getenv("HEGENT_BASE_URL", "https://api.deepseek.com"),
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            workspace=Path(os.getenv("HEGENT_WORKSPACE", Path.cwd())),
            runs_dir=Path(os.getenv("HEGENT_RUNS_DIR", ".hegent/runs")),
        )
        for key, value in overrides.items():
            if not hasattr(cfg, key):
                raise TypeError(f"unknown config field: {key}")
            setattr(cfg, key, value)
        return cfg
