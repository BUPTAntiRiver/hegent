"""Contract tests for the blanks.

While a blank is unfilled its test reports ``xfail`` (the stub raises
``NotImplementedError``). Implement the function and the same test reports
``xpass`` (``X``); if your implementation violates the contract you get a real
failure carrying the assertion you need to fix.

The tests encode the *contract*, not one blessed implementation: any behaviour
that satisfies the docstring is free to pass.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hegent.action import ActionInterface, ActionParseError, ToolRegistry
from hegent.context import ContextManager
from hegent.state import StateStore
from hegent.types import Action, Message, Role, ToolOutcome, ToolSpec
from hegent.verify import Governance

needs_blank = pytest.mark.xfail(raises=NotImplementedError, strict=False, reason="blank not filled yet")


# ------------------------------------------------------------------ I_obs ---
@needs_blank
def test_b01_clip_keeps_both_ends():
    from hegent.observation import ObservationInterface

    obs = ObservationInterface(char_limit=200)
    text = "BEGIN" + "x" * 5_000 + "END"
    clipped = obs.clip(text)
    assert len(clipped) <= 200
    assert clipped.startswith("BEGIN")
    assert clipped.endswith("END")


@needs_blank
def test_b01_clip_leaves_short_text_alone():
    from hegent.observation import ObservationInterface

    obs = ObservationInterface(char_limit=200)
    assert obs.clip("short") == "short"


@needs_blank
def test_b02_failure_is_visible_from_the_header():
    from hegent.observation import ObservationInterface

    obs = ObservationInterface()
    observation = obs.from_tool_result("shell", ToolOutcome(ok=False, output="boom", exit_code=2))
    assert observation.kind == "tool_result"
    assert observation.ok is False
    assert "shell" in observation.summary
    assert "2" in observation.summary
    assert observation.raw is not None


# ---------------------------------------------------------------------- C ---
@needs_blank
def test_b03_system_prompt_names_task_and_tools():
    from hegent.tools.builtin import default_registry

    specs = default_registry(Path.cwd()).specs()
    ctx = ContextManager()
    message = ctx.build_system("summarise the repo", [], specs)
    assert message.role is Role.SYSTEM
    assert "summarise the repo" in message.content
    assert "read_file" in message.content
    assert "none" in message.content.lower()  # empty plan is explicit


@needs_blank
def test_b04_build_puts_system_first_and_keeps_short_history():
    from hegent.tools.builtin import default_registry

    specs = default_registry(Path.cwd()).specs()
    ctx = ContextManager(budget_tokens=100_000)
    history = [Message(Role.USER, "hello"), Message(Role.ASSISTANT, "hi")]
    messages = ctx.build("task", [], history, specs)
    assert messages[0].role is Role.SYSTEM
    assert messages[1:] == history


@needs_blank
def test_b04_build_compacts_when_over_budget():
    ctx = ContextManager(budget_tokens=50, recent_keep=2)
    history = [Message(Role.ASSISTANT, "x" * 400) for _ in range(10)]
    messages = ctx.build("task", [], history, [])
    assert len(messages) < len(history) + 1
    assert messages[-1] is history[-1]


@needs_blank
def test_b05_compact_keeps_newest_messages_verbatim():
    ctx = ContextManager(recent_keep=3)
    history = [Message(Role.ASSISTANT, f"message {i}") for i in range(10)]
    compacted = ctx.compact(history)
    assert compacted[-3:] == history[-3:]
    assert len(compacted) < len(history)
    assert all(m.role is not Role.SYSTEM for m in compacted)


# ------------------------------------------------------------------ I_act ---
def _action_interface() -> ActionInterface:
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="echo",
            description="echo text",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            fn=lambda args: ToolOutcome(ok=True, output=str(args["text"])),
        )
    )
    return ActionInterface(registry)


@needs_blank
@pytest.mark.parametrize(
    "reply",
    [
        '{"thought": "say it", "tool": "echo", "args": {"text": "hi"}}',
        'Sure, here is the action:\n```json\n{"tool": "echo", "args": {"text": "hi"}}\n```',
        '{"tool": "echo", "args": {"text": "hi"}, "thought": "say it"} trailing words',
    ],
)
def test_b06_parse_tolerates_real_replies(reply: str):
    action = _action_interface().parse(reply)
    assert action.tool == "echo"
    assert action.args == {"text": "hi"}


@needs_blank
def test_b06_parse_rejects_garbage():
    with pytest.raises(ActionParseError):
        _action_interface().parse("I think we should list the files first.")


@needs_blank
def test_b07_dispatch_absorbs_bad_input():
    iface = _action_interface()
    assert iface.dispatch(Action("nope", {})).ok is False
    assert iface.dispatch(Action("echo", {})).ok is False
    assert iface.dispatch(Action("echo", {"text": "hi"})).ok is True


# ---------------------------------------------------------------------- S ---
@needs_blank
def test_b08_artifact_stays_inside_the_run(tmp_path: Path):
    store = StateStore(tmp_path, "run-art")
    path = store.save_artifact("notes/a.md", "# hello")
    assert path.read_text() == "# hello"
    assert path.is_relative_to(store.dir)
    assert any(e["t"] == "artifact" for e in store.events())
    with pytest.raises(ValueError):
        store.save_artifact("../escape.txt", "nope")


@needs_blank
def test_b09_resume_replays_the_log(tmp_path: Path):
    store = StateStore(tmp_path, "run-resume")
    store.append({"t": "message", "role": "user", "content": "do it", "name": None})
    store.append({"t": "message", "role": "assistant", "content": "ok", "name": None})
    store.append({"t": "step", "index": 0, "tool": "list_dir", "ok": True})
    store.append({"t": "plan", "steps": ["look", "report"]})
    store.append({"t": "finish", "answer": "done", "steps": 1})

    state = store.load_latest()
    assert state.task == "do it"
    assert state.step == 1
    assert state.plan == ["look", "report"]
    assert state.answer == "done"
    assert state.finished is True
    assert [m.role for m in state.history] == [Role.USER, Role.ASSISTANT]


# ---------------------------------------------------------------------- V ---
@needs_blank
def test_b10_policy_denies_escape_and_danger(tmp_path: Path):
    gov = Governance(tmp_path, max_steps=5, tool_names=["shell", "read_file", "write_file"])
    assert gov.check(Action("write_file", {"path": "../x.txt", "content": "a"})).allowed is False
    assert gov.check(Action("write_file", {"path": "/etc/passwd", "content": "a"})).allowed is False
    assert gov.check(Action("shell", {"command": "rm -rf /"})).allowed is False
    assert gov.check(Action("does_not_exist", {})).allowed is False
    assert gov.check(Action("read_file", {"path": "README.md"})).allowed is True


@needs_blank
def test_b11_repair_explains_and_redirects(tmp_path: Path):
    gov = Governance(tmp_path, max_steps=5, tool_names=["write_file"])
    action = Action("write_file", {"path": "../x.txt", "content": "a"})
    verdict = gov.check(action)
    text = gov.repair(action, verdict)
    assert "write_file" in text
    assert str(tmp_path) in text
    assert len(text) < 500
