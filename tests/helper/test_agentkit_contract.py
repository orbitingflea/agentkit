"""Contract tests against the real agentkit Python launcher."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

import agentkit.agent as aa
from agentkit.helper import _agent
from agentkit.helper._stream import (
    ASSISTANT_MAX_CHARS,
    DEFAULT_MAX_CHARS,
    USER_MAX_CHARS,
)


def test_open_session_transcript_workspace_and_mcp_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    seen: list[Any] = []

    def runner_fn(req: Any) -> Any:
        seen.append(req)
        return aa.RunnerResult(
            reply='{"nudge": null}',
            native_session_id="sess-42",
            usage=aa.TokenUsage(input_tokens=10, context_tokens=200),
        )

    helper = {
        "workspace": "transcript",
        "launch": {
            "runner": aa.CustomRunner("fake-helper", runner_fn),
            "model": "test-model",
            "effort": "low",
            "timeout_seconds": 30,
            "extra_env": {"CUSTOM_FLAG": "yes"},
        },
    }
    mcp = {
        "agentkit-task": {"command": ["agentkit", "task", "state-mcp"]},
        "override": {
            "command": ["custom-mcp"],
            "env": {"HOME": "/custom/home", "K": "V"},
        },
    }
    work_dir = tmp_path / "transcripts"
    work_dir.mkdir()

    session = _agent.open_session(
        helper, mcp, work_dir, ["agentkit-task/list_tasks"], "prev-id"
    )
    assert session.session_id == "prev-id"

    res = session.turn("hello")
    assert res.record.status == "ok"
    assert res.record.source == "agentkit-helper"
    assert session.session_id == "sess-42"

    req = seen[0]
    assert req.resume_id == "prev-id"
    assert req.persist_session is True
    assert req.config.extra_env == {"CUSTOM_FLAG": "yes"}
    assert isinstance(req.workspace, aa.HostWorkspace)
    assert req.workspace.cwd == work_dir.resolve()
    assert req.workspace.writable is False
    assert isinstance(req.tools, aa.AllowlistTools)
    assert req.tools.allow_readonly_builtins is True
    assert req.tools.allowed_mcp_tools == ("agentkit-task/list_tasks",)
    assert req.tools.mcp_servers["agentkit-task"].env["HOME"] == str(fake_home)
    assert req.tools.mcp_servers["override"].env["HOME"] == "/custom/home"
    assert req.tools.mcp_servers["override"].env["K"] == "V"


def test_open_session_empty_workspace_disables_builtins(tmp_path: Path) -> None:
    seen: list[Any] = []

    def runner_fn(req: Any) -> Any:
        seen.append(req)
        return aa.RunnerResult(reply="ok", native_session_id="empty-1")

    helper = {
        "workspace": "empty",
        "launch": {
            "runner": aa.CustomRunner("fake-empty", runner_fn),
            "model": "test-model",
            "effort": "low",
        },
    }
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    session = _agent.open_session(helper, {}, empty_dir, [], None)
    session.turn("turn 1")

    req = seen[0]
    assert isinstance(req.tools, aa.AllowlistTools)
    assert req.tools.allow_readonly_builtins is False
    assert req.tools.allowed_mcp_tools == ()
    assert req.workspace.writable is False
    assert req.config.extra_env == {}

    helper_no_read = {
        "workspace": "transcript",
        "read_files": False,
        "launch": helper["launch"],
    }
    _agent.open_session(helper_no_read, {}, empty_dir, [], None).turn("turn 2")
    assert seen[1].tools.allow_readonly_builtins is False


def test_open_session_omits_prompt_from_ledger_and_keeps_in_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    def runner_fn(_req: Any) -> Any:
        return aa.RunnerResult(reply="ok", native_session_id="sess-no-prompt")

    helper = {
        "workspace": "empty",
        "launch": {
            "runner": aa.CustomRunner("fake-no-prompt", runner_fn),
            "model": "test-model",
            "effort": "low",
        },
    }
    work_dir = tmp_path / "empty"
    work_dir.mkdir()

    session = _agent.open_session(helper, {}, work_dir, [], None)
    prompt = "repeated helper prompt"
    res = session.turn(prompt)

    assert res.ledger_error is None
    assert res.record.prompt == prompt

    ledger = aa.default_ledger_path()
    assert ledger == fake_home / ".agentkit" / "state" / "calls.sqlite"
    stored = aa.read_call(res.record.call_id, ledger_path=ledger)
    assert stored is not None
    assert stored.prompt is None
    assert stored.reply == "ok"
    assert stored.source == "agentkit-helper"


def test_run_once_passes_system_prompt_store_prompt_false_and_enforces_input_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    seen: list[Any] = []

    def runner_fn(req: Any) -> Any:
        seen.append(req)
        return aa.RunnerResult(reply="stateless-ok")

    helper = {
        "workspace": "empty",
        "stateless": True,
        "launch": {
            "runner": aa.CustomRunner("fake-stateless", runner_fn),
            "model": "test-model",
            "effort": "low",
            "max_input_tokens": 2_000,
        },
    }
    work_dir = tmp_path / "empty"
    work_dir.mkdir()

    res = _agent.run_once(
        helper, {}, work_dir, [], "short prompt", system_prompt="static rules"
    )
    assert res.record.status == "ok"
    assert res.record.reply == "stateless-ok"
    assert res.record.prompt == "short prompt"
    assert len(seen) == 1
    assert seen[0].system_prompt == "static rules"
    assert seen[0].persist_session is False

    ledger = aa.default_ledger_path()
    stored = aa.read_call(res.record.call_id, ledger_path=ledger)
    assert stored is not None
    assert stored.prompt is None
    assert stored.source == "agentkit-helper"

    # Oversized prompt triggers agentkit's pre-flight input_too_large without calling runner.
    big = _agent.run_once(
        helper, {}, work_dir, [], "x" * 10_000, system_prompt="static rules"
    )
    assert big.record.status == "error"
    assert big.record.error_kind == "input_too_large"
    assert len(seen) == 1


def test_open_session_forwards_prior_context_tokens_and_triggers_input_too_large(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    seen: list[Any] = []

    def runner_fn(req: Any) -> Any:
        seen.append(req)
        return aa.RunnerResult(reply="ok", native_session_id="sid-prior")

    helper = {
        "workspace": "empty",
        "launch": {
            "runner": aa.CustomRunner("fake-prior", runner_fn),
            "model": "test-model",
            "effort": "low",
            "max_input_tokens": 10_000,
        },
    }
    work_dir = tmp_path / "empty"
    work_dir.mkdir()

    s = _agent.open_session(
        helper, {}, work_dir, [], "sid-prior", prior_context_tokens=9_900
    )
    res = s.turn("a" * 500)
    assert res.record.status == "error"
    assert res.record.error_kind == "input_too_large"
    assert seen == []


def test_open_session_uses_short_lane_and_run_once_uses_call_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    work_dir = tmp_path / "empty"
    work_dir.mkdir()
    events_file = tmp_path / "hook-events.jsonl"

    hook = tmp_path / "hook.py"
    hook.write_text(
        "import json, sys\n"
        f"log = {str(events_file)!r}\n"
        "cmd = sys.argv[1]\n"
        "req = json.load(sys.stdin)\n"
        "with open(log, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'cmd': cmd, 'req': req}) + '\\n')\n"
        "if cmd == 'prepare':\n"
        "    print(json.dumps({'lease_id': 'l-1', 'lease_epoch': 1, "
        "'host_config_dir': '/tmp', 'mounts': [], 'env': {}, 'extra_args': []}))\n",
        encoding="utf-8",
    )
    cli = tmp_path / "claude"
    cli.write_text(
        f"#!{sys.executable}\n"
        "import json\n"
        "print(json.dumps({'subtype': 'success', 'is_error': False, "
        "'session_id': 's-1', 'result': 'ok'}))\n",
        encoding="utf-8",
    )
    cli.chmod(0o755)

    helper = {
        "workspace": "empty",
        "launch": {"runner": "claude", "model": "test-model", "binary_path": cli},
    }
    helper_long = {
        "workspace": "empty",
        "launch": {
            "runner": "claude",
            "model": "test-model",
            "binary_path": cli,
            "lane": "long",
        },
    }

    # With launch hook configured, stateful sessions use "short" and stateless use "call".
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.delenv("AGENT_LAUNCH_HOOK", raising=False)
    assert _agent.open_session(helper, {}, work_dir, [], None).turn("s1").record.ok
    assert _agent.run_once(helper, {}, work_dir, [], "once").record.ok
    assert _agent.open_session(helper_long, {}, work_dir, [], None).turn("s2").record.ok

    events = [
        json.loads(line)
        for line in events_file.read_text(encoding="utf-8").splitlines()
    ]
    prepare_lanes = [e["req"]["lane"] for e in events if e["cmd"] == "prepare"]
    assert prepare_lanes == ["short", "call", "long"]

    # With no launch hook configured, both stateful and stateless runs still succeed.
    monkeypatch.delenv("AGENTKIT_LAUNCH_HOOK", raising=False)
    monkeypatch.delenv("AGENT_LAUNCH_HOOK", raising=False)
    assert _agent.open_session(helper, {}, work_dir, [], None).turn("nohook").record.ok
    assert _agent.run_once(helper, {}, work_dir, [], "nohook-once").record.ok


def test_extract_delta_unwraps_proxies_keeps_briefs_and_fails_loud_on_compact_agy(
    tmp_path: Path,
) -> None:
    long_brief = "B" * 350 + " tail-marker"
    chat_cmd = (
        "agentkit chat post --thread t-1 <<'EOF'\n" + ("M" * 350) + " end-post\nEOF"
    )
    data = (
        json.dumps(
            {
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {
                        "name": "call_mcp_tool",
                        "args": {
                            "ServerName": '"t3-code"',
                            "ToolName": '"tool_call"',
                            "Arguments": json.dumps(
                                {
                                    "name": "delegate_task",
                                    "arguments": {
                                        "task": long_brief,
                                        "mode": "async",
                                    },
                                }
                            ),
                        },
                    },
                    {
                        "name": "run_command",
                        "args": {"CommandLine": json.dumps(chat_cmd)},
                    },
                ],
            }
        )
        + "\n"
    ).encode("utf-8")
    full_path = tmp_path / "transcript_full.jsonl"
    full_path.write_bytes(data)
    batch = aa.FileSessionTarget.from_input(full_path).read_delta()
    assert batch is not None
    out = batch.render_delta(
        max_chars=DEFAULT_MAX_CHARS,
        user_max_chars=USER_MAX_CHARS,
        assistant_max_chars=ASSISTANT_MAX_CHARS,
        preserve_last_user=True,
    )
    assert "Tool: delegate_task(" in out
    assert long_brief in out
    assert "Tool: run_command(" in out
    assert "end-post" in out

    compact_path = tmp_path / "transcript.jsonl"
    compact_path.write_bytes(data)
    with pytest.raises(aa.SessionViewError):
        aa.FileSessionTarget.from_input(compact_path).read_delta()

    truncated = (
        json.dumps(
            {
                "type": "USER_INPUT",
                "content": "cut",
                "truncated_fields": ["content"],
            }
        )
        + "\n"
    ).encode("utf-8")
    trunc_path = tmp_path / "trunc_transcript_full.jsonl"
    trunc_path.write_bytes(truncated)
    with pytest.raises(aa.SessionViewError):
        aa.FileSessionTarget.from_input(trunc_path).read_delta()
