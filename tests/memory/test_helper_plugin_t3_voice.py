"""End-to-end test of agentkit.memory.helper_plugin running via agentkit.helper on T3 voice threads."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import T3SessionTarget, _view
from agentkit.agent._proc import ProcOutcome
from agentkit.agent._sub_scope import T3_TOKEN_PREFIX
from agentkit.helper import _cli, _config
from agentkit.memory import Pool, format_item, init_v3_pool
from agentkit.memory._ids import encode_base32
from agentkit.memory._session_state import load_session_context
from tests.helper.conftest import FakeAgent, FakeInbox, FakeTree


def _t3_token(base_dir: Path, thread_id: str) -> str:
    raw = json.dumps(
        {"b": str(base_dir), "t": thread_id}, separators=(",", ":")
    ).encode()
    enc = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"{T3_TOKEN_PREFIX}{enc}"


def _setup_memory_host(tmp_path: Path) -> tuple[Path, Path, str]:
    synced = tmp_path / "synced-pool"
    state_dir = tmp_path / "mem-state"
    init_v3_pool(synced, Pool.SYNCED)
    item_id = f"s-03k9ma1{encode_base32(1, 4)}"
    raw = format_item(
        item_id,
        "cloud, offload, pytest, merge",
        "Always run cloud-run checks before merging",
        ["t3:thr-prev#item:m1#sha:0123456789ab"],
        "Run cloud-run checks before merging.",
        as_of="2026-12-20",
        recorded_at="2026-12-20T10:00:00Z",
    )
    (synced / "v3" / "items" / f"{item_id}.md").write_text(raw, encoding="utf-8")
    cfg_path = tmp_path / "memory-host.toml"
    cfg_path.write_text(
        f'[paths]\nsynced = "{synced}"\nstate_dir = "{state_dir}"\n',
        encoding="utf-8",
    )
    return cfg_path, state_dir, item_id


def test_memory_helper_receives_t3_voice_transcript_and_holds_until_finalized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree = FakeTree(tmp_path)
    monkeypatch.setenv("HOME", str(tree.home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tree.config_home))
    monkeypatch.setenv("XDG_STATE_HOME", str(tree.state_home))
    monkeypatch.setenv("XDG_DATA_HOME", str(tree.data_home))
    monkeypatch.delenv("AGENTKIT_AUTOMATED", raising=False)

    fake_agent = FakeAgent()
    monkeypatch.setattr("agentkit.agent", fake_agent.module)
    inbox = FakeInbox(tmp_path)

    host_cfg, mem_state, item_id = _setup_memory_host(tree.tmp)
    t3_dir = tree.tmp / "t3-mem"
    t3_dir.mkdir()
    decoy = tree.write_transcript("decoy-mem.jsonl", ["DECOY_VOICE_PLACEHOLDER"])
    token = _t3_token(t3_dir, "thr-mem-voice")

    t3_state: dict[str, Any] = {
        "items": [
            {
                "position": 0,
                "itemId": "voice-0",
                "kind": "user",
                "text": "[Voice transcribing...]",
                "ts": "2026-12-20T11:00:00Z",
                "status": "completed",
                "finalized": False,
            }
        ]
    }

    def _fake_run(
        cmd: list[str],
        *,
        stdin: bytes = b"",
        env: dict[str, str] | None = None,
        timeout_seconds: float = 0.0,
    ) -> ProcOutcome:
        return ProcOutcome(
            returncode=0,
            stdout=json.dumps(t3_state).encode("utf-8"),
            stderr=b"",
            timed_out=False,
            memory_exceeded=False,
        )

    monkeypatch.setattr(_view, "run_process", _fake_run)

    tree.write_config(
        f"inbox_cmd = {json.dumps(inbox.cmd)}\n"
        '[helper.memory]\nworkspace = "empty"\nstateless = true\n'
        'launch = { runner = "claude", model = "m" }\n'
        'launches = ["t3-thread"]\n'
        'when = [{ events = ["PromptSubmit", "Stop"] }]\n'
        '[plugin.mem]\nentry = "agentkit.memory.helper_plugin"\nhelper = "memory"\n'
        f'options = {{ host_config = "{host_cfg}" }}\n'
    )
    root = tree.root_for("sess-mem-t3", "memory")
    ev = tree.event(
        event="PromptSubmit",
        launch="t3-thread",
        session_id="sess-mem-t3",
        inbox_target=token,
        t3_thread_id="thr-mem-voice",
        prompt="[Voice](t3-context://v1/file/file_pending)",
        transcript_path=str(decoy),
    )
    tree.enqueue("sess-mem-t3", "memory", ev, name="1.json")

    assert _cli.entrypoint(["run", str(root)]) == 0
    assert fake_agent.runs == []
    assert inbox.records() == []
    assert tree.queue_files(root) == ["1.json"]

    t3_state["items"][0] = {
        "position": 0,
        "itemId": "voice-0",
        "kind": "user",
        "text": "Should I run cloud-run checks before merging this PR?",
        "ts": "2026-12-20T11:00:04Z",
        "status": "completed",
        "finalized": True,
    }
    fake_agent.add_run(json.dumps({"channels": [], "picks": [[item_id, 3]]}))

    assert _cli.entrypoint(["run", str(root)]) == 0
    assert len(fake_agent.runs) == 1
    sent_prompt = fake_agent.runs[0]["prompt"]
    assert "Should I run cloud-run checks before merging this PR?" in sent_prompt
    assert "[Voice](t3-context://v1/file/file_pending)" not in sent_prompt
    assert "DECOY_VOICE_PLACEHOLDER" not in sent_prompt
    assert len(inbox.records()) == 1
    assert inbox.records()[0]["args"] == [token, "-"]
    assert item_id in inbox.records()[0]["text"]
    assert tree.queue_files(root) == []

    ctx = load_session_context("sess-mem-t3", state_dir=mem_state)
    assert ctx.target == T3SessionTarget(
        thread_id="thr-mem-voice", base_dir=str(t3_dir)
    )


def test_memory_helper_waits_with_earlier_completed_message_and_drops_raw_voice_link(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree = FakeTree(tmp_path)
    monkeypatch.setenv("HOME", str(tree.home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tree.config_home))
    monkeypatch.setenv("XDG_STATE_HOME", str(tree.state_home))
    monkeypatch.setenv("XDG_DATA_HOME", str(tree.data_home))
    monkeypatch.delenv("AGENTKIT_AUTOMATED", raising=False)

    fake_agent = FakeAgent()
    monkeypatch.setattr("agentkit.agent", fake_agent.module)
    inbox = FakeInbox(tmp_path)

    host_cfg, _, item_id = _setup_memory_host(tree.tmp)
    t3_dir = tree.tmp / "t3-mem-2"
    t3_dir.mkdir()
    token = _t3_token(t3_dir, "thr-mem-voice-2")

    t3_state: dict[str, Any] = {
        "items": [
            {
                "position": 0,
                "itemId": "m0",
                "kind": "user",
                "text": "Earlier typed setup message.",
                "ts": "2026-12-20T11:00:00Z",
                "status": "completed",
                "finalized": True,
            },
            {
                "position": 1,
                "itemId": "voice-1",
                "kind": "user",
                "text": "[Voice transcribing...]",
                "ts": "2026-12-20T11:00:05Z",
                "status": "completed",
                "finalized": False,
            },
        ]
    }

    def _fake_run(
        cmd: list[str],
        *,
        stdin: bytes = b"",
        env: dict[str, str] | None = None,
        timeout_seconds: float = 0.0,
    ) -> ProcOutcome:
        return ProcOutcome(
            returncode=0,
            stdout=json.dumps(t3_state).encode("utf-8"),
            stderr=b"",
            timed_out=False,
            memory_exceeded=False,
        )

    monkeypatch.setattr(_view, "run_process", _fake_run)

    tree.write_config(
        f"inbox_cmd = {json.dumps(inbox.cmd)}\n"
        '[helper.memory]\nworkspace = "empty"\nstateless = true\n'
        'launch = { runner = "claude", model = "m" }\n'
        'launches = ["t3-thread"]\n'
        'when = [{ events = ["PromptSubmit", "Stop"] }]\n'
        '[plugin.mem]\nentry = "agentkit.memory.helper_plugin"\nhelper = "memory"\n'
        f'options = {{ host_config = "{host_cfg}" }}\n'
    )
    root = tree.root_for("sess-mem-t3-2", "memory")
    ev = tree.event(
        event="PromptSubmit",
        launch="t3-thread",
        session_id="sess-mem-t3-2",
        inbox_target=token,
        t3_thread_id="thr-mem-voice-2",
        prompt="Prefix: [Voice](t3-context://v1/file/file_pending_2)",
    )
    tree.enqueue("sess-mem-t3-2", "memory", ev, name="1.json")

    assert _cli.entrypoint(["run", str(root)]) == 0
    assert fake_agent.runs == []
    assert inbox.records() == []
    assert tree.queue_files(root) == ["1.json"]

    t3_state["items"][1] = {
        "position": 1,
        "itemId": "voice-1",
        "kind": "user",
        "text": "Prefix: run cloud-run checks before merging.",
        "ts": "2026-12-20T11:00:09Z",
        "status": "completed",
        "finalized": True,
    }
    fake_agent.add_run(json.dumps({"channels": [], "picks": [[item_id, 3]]}))

    assert _cli.entrypoint(["run", str(root)]) == 0
    assert len(fake_agent.runs) == 1
    sent_prompt = fake_agent.runs[0]["prompt"]
    assert "Earlier typed setup message." in sent_prompt
    assert "Prefix: run cloud-run checks before merging." in sent_prompt
    assert sent_prompt.index("Earlier typed setup message.") < sent_prompt.index(
        "Prefix: run cloud-run checks before merging."
    )
    assert "[Voice](t3-context://v1/file/file_pending_2)" not in sent_prompt
    assert len(inbox.records()) == 1
    assert tree.queue_files(root) == []


def test_memory_helper_t3_offline_empty_and_duplicate_never_leak_voice_link(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree = FakeTree(tmp_path)
    monkeypatch.setenv("HOME", str(tree.home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tree.config_home))
    monkeypatch.setenv("XDG_STATE_HOME", str(tree.state_home))
    monkeypatch.setenv("XDG_DATA_HOME", str(tree.data_home))
    monkeypatch.delenv("AGENTKIT_AUTOMATED", raising=False)

    fake_agent = FakeAgent()
    monkeypatch.setattr("agentkit.agent", fake_agent.module)
    inbox = FakeInbox(tmp_path)
    host_cfg, _, item_id = _setup_memory_host(tree.tmp)
    t3_dir = tree.tmp / "t3-edge"
    t3_dir.mkdir()
    token = _t3_token(t3_dir, "thr-edge")

    offline = [True]
    t3_state: dict[str, Any] = {"items": []}

    def _fake_run(
        cmd: list[str],
        *,
        stdin: bytes = b"",
        env: dict[str, str] | None = None,
        timeout_seconds: float = 0.0,
    ) -> ProcOutcome:
        if offline[0]:
            return ProcOutcome(
                returncode=1,
                stdout=b"",
                stderr=b"TEMPORARILY_OFFLINE",
                timed_out=False,
                memory_exceeded=False,
            )
        items = list(t3_state["items"])
        if "--after-position" in cmd:
            after = int(cmd[cmd.index("--after-position") + 1])
            items = [it for it in items if int(it["position"]) > after]
        return ProcOutcome(
            returncode=0,
            stdout=json.dumps({"items": items}).encode("utf-8"),
            stderr=b"",
            timed_out=False,
            memory_exceeded=False,
        )

    monkeypatch.setattr(_view, "run_process", _fake_run)
    tree.write_config(
        f"inbox_cmd = {json.dumps(inbox.cmd)}\n"
        '[helper.memory]\nworkspace = "empty"\nstateless = true\n'
        'launch = { runner = "claude", model = "m" }\n'
        'launches = ["t3-thread"]\n'
        'when = [{ events = ["PromptSubmit"] }]\n'
        '[plugin.mem]\nentry = "agentkit.memory.helper_plugin"\nhelper = "memory"\n'
        f'options = {{ host_config = "{host_cfg}" }}\n'
    )
    root = tree.root_for("sess-edge", "memory")
    link = "[Voice](t3-context://v1/file/file_edge)"
    ev = tree.event(
        event="PromptSubmit",
        launch="t3-thread",
        session_id="sess-edge",
        inbox_target=token,
        t3_thread_id="thr-edge",
        prompt=f"Prefix {link} suffix",
    )
    tree.enqueue("sess-edge", "memory", ev, name="1.json")

    now = [1_700_000_000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])

    assert _cli.entrypoint(["run", str(root)]) == 0
    assert fake_agent.runs == []
    assert tree.queue_files(root) == ["1.json"]

    offline[0] = False
    now[0] += _config.RETRY_S + 1
    assert _cli.entrypoint(["run", str(root)]) == 0
    assert fake_agent.runs == []
    assert tree.queue_files(root) == ["1.json"]

    t3_state["items"] = [
        {
            "position": 0,
            "itemId": "v0",
            "kind": "user",
            "text": "Prefix run cloud-run checks suffix",
            "ts": "2026-12-20T11:00:00Z",
            "status": "completed",
            "finalized": True,
        }
    ]
    fake_agent.add_run(json.dumps({"channels": [], "picks": [[item_id, 3]]}))
    assert _cli.entrypoint(["run", str(root)]) == 0
    assert len(fake_agent.runs) == 1
    assert "Prefix run cloud-run checks suffix" in fake_agent.runs[0]["prompt"]
    assert link not in fake_agent.runs[0]["prompt"]
    assert tree.queue_files(root) == []

    tree.enqueue("sess-edge", "memory", ev, name="2.json")
    assert _cli.entrypoint(["run", str(root)]) == 0
    assert len(fake_agent.runs) == 1
    assert tree.queue_files(root) == []


def test_memory_helper_local_cli_preserves_unflushed_and_long_prompts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree = FakeTree(tmp_path)
    monkeypatch.setenv("HOME", str(tree.home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tree.config_home))
    monkeypatch.setenv("XDG_STATE_HOME", str(tree.state_home))
    monkeypatch.setenv("XDG_DATA_HOME", str(tree.data_home))
    monkeypatch.delenv("AGENTKIT_AUTOMATED", raising=False)

    fake_agent = FakeAgent()
    monkeypatch.setattr("agentkit.agent", fake_agent.module)
    inbox = FakeInbox(tmp_path)
    host_cfg, _, item_id = _setup_memory_host(tree.tmp)
    tree.write_config(
        f"inbox_cmd = {json.dumps(inbox.cmd)}\n"
        '[helper.memory]\nworkspace = "empty"\nstateless = true\n'
        'launch = { runner = "claude", model = "m" }\n'
        'launches = ["interactive-cli"]\n'
        'when = [{ events = ["PromptSubmit"] }]\n'
        '[plugin.mem]\nentry = "agentkit.memory.helper_plugin"\nhelper = "memory"\n'
        f'options = {{ host_config = "{host_cfg}" }}\n'
    )

    tx1 = tree.write_transcript("unflushed.jsonl", ["NATIVE_DECOY"])
    root1 = tree.root_for("sess-cli-1", "memory")
    tree.enqueue(
        "sess-cli-1",
        "memory",
        tree.event(
            event="PromptSubmit",
            launch="interactive-cli",
            session_id="sess-cli-1",
            transcript_path=str(tx1),
            prompt="NEW_TYPED_PROMPT",
        ),
        name="1.json",
    )
    fake_agent.add_run(json.dumps({"channels": [], "picks": [[item_id, 3]]}))
    assert _cli.entrypoint(["run", str(root1)]) == 0
    assert "NEW_TYPED_PROMPT" in fake_agent.runs[-1]["prompt"]
    assert "NATIVE_DECOY" in fake_agent.runs[-1]["prompt"]

    long_prompt = (
        "Beginning " + "check " * 180 + "NEW_TYPED_PROMPT " + "details " * 115 + "end"
    )
    tx2 = tree.write_transcript("long.jsonl", [long_prompt])
    root2 = tree.root_for("sess-cli-2", "memory")
    tree.enqueue(
        "sess-cli-2",
        "memory",
        tree.event(
            event="PromptSubmit",
            launch="interactive-cli",
            session_id="sess-cli-2",
            transcript_path=str(tx2),
            prompt=long_prompt,
        ),
        name="1.json",
    )
    fake_agent.add_run(json.dumps({"channels": [], "picks": [[item_id, 3]]}))
    assert _cli.entrypoint(["run", str(root2)]) == 0
    assert "Beginning " in fake_agent.runs[-1]["prompt"]
    assert "NEW_TYPED_PROMPT" in fake_agent.runs[-1]["prompt"]
