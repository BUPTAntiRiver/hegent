"""The model side of the agent.

The harness does not care that a model is an LLM. Anything that turns a message
list into text can play the role of M, which is what makes the scripted model
useful: the whole loop can be exercised offline, for free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from .config import Config
from .types import Message


@dataclass(slots=True)
class ModelReply:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""


class Model(Protocol):
    """The minimal model interface the control loop needs."""

    name: str

    def complete(self, messages: Sequence[Message]) -> ModelReply: ...


class DeepSeekModel:
    """Thin wrapper over the DeepSeek chat-completions endpoint.

    `openai` is imported lazily so the package (and the offline demo) works
    without installing the SDK.
    """

    def __init__(self, config: Config) -> None:
        if not config.api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is not set. Copy .env.example to .env, or run "
                "with --offline to use the scripted model."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("the DeepSeek client needs `pip install openai`") from exc

        self.name = config.model
        self._temperature = config.temperature
        self._max_tokens = config.max_turn_tokens
        self._client = OpenAI(api_key=config.api_key, base_url=config.base_url)

    def complete(self, messages: Sequence[Message]) -> ModelReply:
        response = self._client.chat.completions.create(
            model=self.name,
            messages=[m.to_api() for m in messages],
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )
        choice = response.choices[0]
        usage = response.usage
        return ModelReply(
            text=choice.message.content or "",
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            model=self.name,
        )


class ScriptedModel:
    """Replays a fixed list of replies -- the offline stand-in for M.

    It is not intelligent and never reacts to observations. It exists so the
    control loop, action interface and state store can be debugged without
    spending tokens.
    """

    def __init__(self, script: Sequence[str], name: str = "scripted") -> None:
        if not script:
            raise ValueError("script must not be empty")
        self.name = name
        self._script = list(script)
        self._index = 0

    def complete(self, messages: Sequence[Message]) -> ModelReply:
        text = self._script[min(self._index, len(self._script) - 1)]
        self._index += 1
        return ModelReply(text=text, model=self.name)


def demo_script() -> list[str]:
    """A two-turn script for `--offline`: look around, then finish."""
    return [
        '{"thought": "Check what is in the workspace first.", '
        '"tool": "list_dir", "args": {"path": "."}}',
        '{"thought": "I have enough to answer.", '
        '"tool": "finish", "args": {"answer": "Offline demo completed: the scaffold runs end to end."}}',
    ]
