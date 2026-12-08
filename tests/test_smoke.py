"""Tests for the parts that are already written: wiring, types, tools, log."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import hegent
from hegent import Config, Harness, Message, Observation, Role, StateStore, ToolOutcome
from hegent.llm import ScriptedModel
from hegent.tools.builtin import default_registry


def test_package_exports():
    assert hegent.__version__
    assert hegent.Harness is Harness


def test_default_registry_shape():
    registry = default_registry(Path.cwd())
    assert registry.names() == ["list_dir", "read_file", "write_file", "shell", "update_plan", "finish"]
    for spec in registry.specs():
        assert spec.parameters["type"] == "object"
        assert isinstance(spec.parameters["properties"], dict)
        assert callable(spec.fn)


def test_tools_fail_cleanly():
    registry = default_registry(Path.cwd())
    read = registry.get("read_file")
    outcome = read.fn({"path": "definitely/not/here.txt"})
    assert outcome.ok is False
    assert "no such file" in outcome.output


def test_message_roundtrip():
    message = Message(Role.ASSISTANT, "hello", name="m1")
    assert message.to_api() == {"role": "assistant", "content": "hello", "name": "m1"}
    assert Message.from_api(message.to_api()) == message


def test_observation_render_marks_errors():
    ok = Observation("tool_result", "fine").render()
    bad = Observation("reflection", "denied", ok=False).render()
    assert "kind=tool_result" in ok
    assert "kind=reflection:error" in bad
    assert "<observation" in ok and "</observation>" in ok


def test_state_log_is_append_only(tmp_path: Path):
    store = StateStore(tmp_path, "run-1")
    store.append({"t": "message", "role": "user", "content": "hi", "name": None})
    store.append({"t": "step", "index": 0, "tool": "finish", "ok": True})
    events = store.events()
    assert [e["t"] for e in events] == ["message", "step"]
    assert all("ts" in e for e in events)
    assert store.events_path.read_text().count("\n") == 2


def test_state_tolerates_torn_last_line(tmp_path: Path):
    store = StateStore(tmp_path, "run-2")
    store.append({"t": "message", "role": "user", "content": "hi", "name": None})
    with store.events_path.open("a") as fh:
        fh.write('{"t": "ste')
    assert len(store.events()) == 1


def test_checkpoint_is_human_readable(tmp_path: Path):
    store = StateStore(tmp_path, "run-3")
    store.checkpoint(type("S", (), {"task": "t", "step": 2, "plan": ["a"], "finished": False, "answer": None})())
    payload = json.loads((store.dir / "state.json").read_text())
    assert payload["task"] == "t" and payload["step"] == 2


def test_config_overrides():
    config = Config.load(workspace=Path("/tmp/ws"), runs_dir=Path("/tmp/runs"), max_steps=3)
    assert config.workspace == Path("/tmp/ws")
    assert config.max_steps == 3
    with pytest.raises(TypeError):
        Config.load(nonsense=1)


def test_harness_builds_without_network(tmp_path: Path):
    config = Config.load(workspace=tmp_path, runs_dir=tmp_path / ".hegent", api_key="test")
    harness = Harness.build(config, models=[ScriptedModel(['{"tool": "finish", "args": {"answer": "ok"}}'])])
    assert harness.loop.models[0].name == "scripted"
    assert harness.store.dir.is_dir()
    assert isinstance(harness.governance, object)
    assert harness.actions.registry.names()[-1] == "finish"
