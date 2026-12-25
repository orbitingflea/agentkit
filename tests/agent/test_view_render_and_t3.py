"""Tests for view projection, trace rendering, T3 CLI forwarding, and agentkit view CLI."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from fake_t3 import serve_t3

import agentkit.agent
from agentkit.agent._cli import main
from agentkit.agent._proc import ProcOutcome


def _jsonl(rows: list[Any]) -> bytes:
    return ("\n".join(json.dumps(row) for row in rows) + "\n").encode("utf-8")


def _outcome(
    rc: int, stdout: str, stderr: str = "", *, timed_out: bool = False
) -> ProcOutcome:
    return ProcOutcome(
        returncode=rc,
        stdout=stdout.encode("utf-8"),
        stderr=stderr.encode("utf-8"),
        timed_out=timed_out,
        memory_exceeded=False,
    )


def test_filter_and_render_preserve_delegation_briefs_and_heredocs() -> None:
    long_brief = (
        "IMPLEMENT EVERY DETAIL: " + ("requirement-segment-" * 60) + "END_BRIEF"
    )
    heredoc_cmd = (
        "agentkit chat t3 post --thread abc123 <<'EOF'\n"
        + ("important-user-visible-reply-line " * 40)
        + "\nEND_HEREDOC\nEOF"
    )
    big_file = "x = 1\n" * 400

    events = agentkit.agent.decode_transcript_bytes(
        _jsonl(
            [
                {"step_index": 0, "type": "SYSTEM_MESSAGE", "content": "sys"},
                {"step_index": 1, "type": "USER_INPUT", "content": "Start work"},
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "thinking": "private thought",
                    "content": "Delegating and replying.",
                    "tool_calls": [
                        {
                            "name": "call_mcp_tool",
                            "args": {
                                "ServerName": "t3-code",
                                "ToolName": "delegate_task",
                                "Arguments": {"task": long_brief, "mode": "wait"},
                            },
                        },
                        {
                            "name": "run_command",
                            "args": {"CommandLine": heredoc_cmd},
                        },
                        {
                            "name": "write_file",
                            "args": {"Path": "/repo/a.py", "Content": big_file},
                        },
                    ],
                },
                {"step_index": 3, "type": "GENERIC", "status": "DONE", "content": "ok"},
                {"step_index": 4, "type": "GENERIC", "status": "DONE", "content": "ok"},
                {
                    "step_index": 5,
                    "type": "GENERIC",
                    "status": "ERROR",
                    "error": "disk full",
                },
            ]
        )
    )

    msg_events = agentkit.agent.filter_session_events(events, "messages")
    assert [e.kind for e in msg_events] == ["user", "assistant"]

    trace_events = agentkit.agent.filter_session_events(events, "trace")
    assert [e.kind for e in trace_events] == [
        "user",
        "assistant",
        "tool_call",
        "tool_call",
        "tool_call",
        "tool_result",
    ]
    assert trace_events[-1].is_error is True

    act_events = agentkit.agent.filter_session_events(events, "activity")
    assert len(act_events) == len(events)

    rendered = agentkit.agent.render_session_view(trace_events)
    assert long_brief in rendered
    assert "END_BRIEF" in rendered
    assert heredoc_cmd in rendered
    assert "END_HEREDOC" in rendered
    assert "Tool: delegate_task(" in rendered
    assert "ToolError: disk full" in rendered
    assert "private thought" not in rendered
    assert "ToolResult:" not in rendered
    assert len(rendered) < len(long_brief) + len(heredoc_cmd) + 700

    rendered_act = agentkit.agent.render_session_view(act_events)
    assert "Control: sys" in rendered_act
    assert "Thinking: private thought" in rendered_act
    assert "ToolResult: ok" in rendered_act


def test_render_budget_and_preserve_last_user() -> None:
    events = [
        agentkit.agent.SessionEvent(kind="user", text="First ask"),
        agentkit.agent.SessionEvent(kind="user", text="Latest ask"),
        agentkit.agent.SessionEvent(kind="assistant", text="a" * 60),
        agentkit.agent.SessionEvent(kind="assistant", text="b" * 60),
        agentkit.agent.SessionEvent(kind="assistant", text="c" * 30),
    ]
    out = agentkit.agent.render_session_view(
        events, max_chars=80, preserve_last_user=True
    )
    assert len(out) <= 80
    assert out.splitlines() == ["User: Latest ask", "Assistant: " + "c" * 30]
    assert agentkit.agent.render_session_view(events, max_chars=0) == ""


def test_render_keeps_the_indentation_of_a_message() -> None:
    kinds = ("user", "agent_message", "assistant", "thinking", "notice", "control")
    for kind in kinds:
        event = agentkit.agent.SessionEvent(kind=kind, text="\n    if x:\n  go\n\n")
        out = agentkit.agent.render_session_view([event])
        assert out.partition(": ")[2] == "    if x:\n  go"
        blank = agentkit.agent.SessionEvent(kind=kind, text=" \n")
        assert agentkit.agent.render_session_view([blank]) == ""


def test_read_session_view_t3_forwarding_and_base_dir_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[list[str]] = []

    def fake_run_process(cmd: list[str], **_kwargs: Any) -> ProcOutcome:
        captured.append(list(cmd))
        payload = {
            "thread": {
                "threadId": "thr-1",
                "title": "Demo",
                "providerInstanceId": "antigravity",
            },
            "view": "trace",
            "messages": [],
            "items": [
                {
                    "itemId": "it-1",
                    "runId": "run-1",
                    "kind": "user",
                    "text": "Fix bug",
                    "ts": "2026-12-09T10:00:00Z",
                    "toolName": None,
                    "proxyName": None,
                    "args": None,
                    "callId": None,
                    "isError": None,
                    "status": None,
                    "output": None,
                },
                {
                    "itemId": "it-2",
                    "runId": "run-1",
                    "kind": "tool_call",
                    "text": "",
                    "ts": "2026-12-09T10:00:01Z",
                    "toolName": "delegate_task",
                    "proxyName": "call_mcp_tool",
                    "args": {"task": "Check invariants"},
                    "callId": "call-1",
                    "isError": None,
                    "status": "completed",
                    "output": None,
                },
            ],
            "error": None,
        }
        return _outcome(0, json.dumps(payload))

    serve_t3(monkeypatch, fake_run_process)
    monkeypatch.delenv("T3CODE_BASE_DIR", raising=False)
    monkeypatch.setenv("T3CODE_HOME", "/env/t3-home")

    v1 = agentkit.agent.read_session_view(thread_id="thr-1", view="trace")
    assert captured[-1] == [
        "t3",
        "thread",
        "show",
        "--base-dir",
        "/env/t3-home",
        "--view",
        "trace",
        "--all",
        "--json",
        "--",
        "thr-1",
    ]
    assert v1.source == "t3"
    assert v1.provider == "antigravity"
    assert len(v1.events) == 2
    assert v1.events[0].line is None and v1.events[0].item_id == "it-1"
    assert v1.events[1].tool_name == "delegate_task"
    assert v1.events[1].proxy_name == "call_mcp_tool"

    monkeypatch.setenv("T3CODE_BASE_DIR", "/env/t3-base")
    agentkit.agent.read_session_view(thread_id="thr-1", view="messages", limit=5)
    assert captured[-1] == [
        "t3",
        "thread",
        "show",
        "--base-dir",
        "/env/t3-base",
        "--view",
        "messages",
        "--all",
        "--json",
        "--",
        "thr-1",
    ]

    agentkit.agent.read_session_view(
        thread_id="thr-1",
        base_dir="/explicit/dir",
        environment_id="env-vps",
        view="activity",
        all_items=False,
    )
    assert captured[-1] == [
        "t3",
        "thread",
        "show",
        "--base-dir",
        "/explicit/dir",
        "--environment",
        "env-vps",
        "--view",
        "activity",
        "--json",
        "--",
        "thr-1",
    ]


def test_read_session_view_t3_fail_loud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    def _mock(
        rc: int, stdout: str, stderr: str = "", *, timed_out: bool = False
    ) -> None:
        serve_t3(
            monkeypatch,
            lambda _cmd, **_kw: _outcome(rc, stdout, stderr, timed_out=timed_out),
        )

    _mock(
        0,
        json.dumps(
            {
                "thread": {"threadId": "thr-1"},
                "messages": [
                    {"role": "user", "runId": "r1", "text": "Hi"},
                ],
                "error": None,
            }
        ),
    )
    with pytest.raises(agentkit.agent.SessionViewError, match="missing 'items'"):
        agentkit.agent.read_session_view(thread_id="thr-1", view="messages")
    with pytest.raises(agentkit.agent.SessionViewError, match="missing 'items'"):
        agentkit.agent.read_session_view(thread_id="thr-1", view="trace")
    with pytest.raises(agentkit.agent.ConfigError, match="environment_id"):
        agentkit.agent.read_session_view(
            path=tmp_path / "x.jsonl", environment_id="env-1"
        )

    _mock(1, "", "No running T3 Code server")
    with pytest.raises(agentkit.agent.SessionViewError, match="t3 exited 1"):
        agentkit.agent.read_session_view(thread_id="thr-1")

    _mock(0, "", "", timed_out=True)
    with pytest.raises(agentkit.agent.SessionViewError, match="timed out"):
        agentkit.agent.read_session_view(thread_id="thr-1")

    _mock(0, "not-json")
    with pytest.raises(agentkit.agent.SessionViewError, match="invalid JSON"):
        agentkit.agent.read_session_view(thread_id="thr-1")

    _mock(0, json.dumps({"items": [{"kind": "mystery", "text": "x"}]}))
    with pytest.raises(agentkit.agent.SessionViewError, match="unknown event kind"):
        agentkit.agent.read_session_view(thread_id="thr-1")

    def _raise_missing(*_a: Any, **_kw: Any) -> Any:
        raise FileNotFoundError("t3")

    serve_t3(monkeypatch, _raise_missing)
    with pytest.raises(agentkit.agent.SessionViewError, match="could not start t3"):
        agentkit.agent.read_session_view(thread_id="thr-1")

    with pytest.raises(agentkit.agent.ConfigError):
        agentkit.agent.read_session_view()
    with pytest.raises(agentkit.agent.ConfigError):
        agentkit.agent.read_session_view(path=tmp_path / "a.jsonl", thread_id="thr-1")
    with pytest.raises(agentkit.agent.ConfigError):
        agentkit.agent.read_session_view(thread_id="thr-1", start_line=2)
    with pytest.raises(agentkit.agent.ConfigError):
        agentkit.agent.read_session_view(path=tmp_path / "a.jsonl", base_dir="/tmp")
    with pytest.raises(agentkit.agent.SessionViewError, match="not a regular file"):
        agentkit.agent.read_session_view(path=tmp_path)


def test_cli_view_local_and_real_fake_t3_subprocess(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    transcript = tmp_path / "transcript_full.jsonl"
    transcript.write_bytes(
        _jsonl(
            [
                {"step_index": 0, "type": "USER_INPUT", "content": "Check repo"},
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "content": "Checking.",
                    "tool_calls": [
                        {"name": "run_command", "args": {"CommandLine": "git status"}}
                    ],
                },
                {
                    "step_index": 2,
                    "type": "GENERIC",
                    "status": "DONE",
                    "content": "clean",
                },
            ]
        )
    )

    assert main(["view", str(transcript)]) == 0
    out = capsys.readouterr().out
    assert "User: Check repo" in out
    assert "Tool: run_command(CommandLine=git status)" in out
    assert "clean" not in out

    assert (
        main(["view", "--path", str(transcript), "--view", "activity", "--json"]) == 0
    )
    data = json.loads(capsys.readouterr().out)
    assert data["source"] == "local"
    assert data["provider"] == "agy"
    assert data["total_lines"] == 3
    assert [e["kind"] for e in data["events"]] == [
        "user",
        "assistant",
        "tool_call",
        "tool_result",
    ]

    compact = tmp_path / "transcript.jsonl"
    compact.write_bytes(transcript.read_bytes())
    assert main(["view", str(compact)]) == 1
    assert "transcript_full.jsonl" in capsys.readouterr().err

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_t3 = fake_bin / "t3"
    fake_t3.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "args = sys.argv[1:]\n"
        "print(json.dumps({\n"
        "  'thread': {'threadId': args[-1], 'argv': args},\n"
        "  'view': 'messages',\n"
        "  'items': [{'itemId': 'i1', 'runId': 'r1', 'kind': 'user', 'text': 'From real t3', 'ts': None, 'toolName': None, 'proxyName': None, 'args': None, 'callId': None, 'isError': None, 'status': None, 'output': None}],\n"
        "  'error': None,\n"
        "}))\n",
        encoding="utf-8",
    )
    fake_t3.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ.get('PATH', '')}")

    assert (
        main(
            [
                "view",
                "5d35a936-96b5-4003-b99a-fdf2ef198e20",
                "--view",
                "messages",
                "--base-dir",
                "/tmp/t3",
                "--environment",
                "env-remote",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.strip() == "User: From real t3"

    assert main(["view"]) == 1
    assert "provide exactly one target" in capsys.readouterr().err


def test_review_fixes_tail_validation_apply_patch_and_surrogates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    single = [
        agentkit.agent.SessionEvent(
            kind="user", text="HEAD_PART " + "X" * 40 + " TAIL_END"
        )
    ]
    clipped = agentkit.agent.render_session_view(single, max_chars=15)
    assert len(clipped) == 15
    assert clipped.startswith("…")
    assert clipped.endswith("TAIL_END")

    with pytest.raises(agentkit.agent.ConfigError, match="user_max_chars"):
        agentkit.agent.render_session_view(single, user_max_chars=0)
    with pytest.raises(agentkit.agent.ConfigError, match="user_max_chars"):
        agentkit.agent.render_session_view(single, user_max_chars=-5)
    with pytest.raises(agentkit.agent.ConfigError, match="assistant_max_chars"):
        agentkit.agent.render_session_view(single, assistant_max_chars=0)

    big_patch = "*** Begin Patch\n" + "+line\n" * 100 + "*** End Patch"
    patch_rendered = agentkit.agent.render_session_view(
        [
            agentkit.agent.SessionEvent(
                kind="tool_call", tool_name="apply_patch", args=big_patch
            )
        ]
    )
    assert len(patch_rendered) < 230
    assert patch_rendered.startswith("Tool: apply_patch(")

    surrogate_file = tmp_path / "claude.jsonl"
    surrogate_file.write_bytes(
        b'{"type":"user","message":{"content":"bad \\ud800 surrogate"}}\n'
    )
    assert main(["view", str(surrogate_file), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["events"][0]["text"] == "bad ? surrogate"
    assert main(["view", str(surrogate_file)]) == 0
    assert "bad ? surrogate" in capsys.readouterr().out


def test_t3_tool_call_inline_errors_outputs_and_bare_compact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _mock_items(view_name: str, items: list[dict[str, Any]]) -> None:
        payload = {
            "thread": {"threadId": "thr-1", "providerInstanceId": "antigravity"},
            "view": view_name,
            "messages": [],
            "items": items,
            "error": None,
        }
        serve_t3(
            monkeypatch,
            lambda _cmd, **_kw: _outcome(0, json.dumps(payload)),
        )

    _mock_items(
        "trace",
        [
            {"kind": "user", "text": "Run pytest"},
            {
                "kind": "tool_call",
                "toolName": "command_execution",
                "args": {"command": "pytest -q"},
                "isError": True,
                "output": "AssertionError: boom",
            },
            {
                "kind": "tool_call",
                "toolName": "delegate_task",
                "args": {"task": "Full brief here"},
                "isError": True,
                "text": "Full brief here\n[error] provider timeout",
                "output": None,
            },
            {
                "kind": "tool_call",
                "toolName": "command_execution",
                "args": {"command": "echo ok"},
                "isError": False,
                "output": "should not show in trace",
            },
        ],
    )
    trace_view = agentkit.agent.read_session_view(thread_id="thr-1", view="trace")
    trace_text = agentkit.agent.render_session_view(trace_view)
    assert "Tool: command_execution(command=pytest -q)" in trace_text
    assert "ToolError: AssertionError: boom" in trace_text
    assert "Tool: delegate_task(task=Full brief here)" in trace_text
    assert "ToolError: provider timeout" in trace_text
    assert "should not show in trace" not in trace_text

    _mock_items(
        "activity",
        [
            {"kind": "user", "text": "Run pytest"},
            {
                "kind": "tool_call",
                "toolName": "command_execution",
                "args": {"command": "pytest -q"},
                "isError": False,
                "output": "429 passed",
            },
            {
                "kind": "tool_call",
                "toolName": "command_execution",
                "args": {"command": "false"},
                "isError": True,
                "output": "exit 1",
            },
        ],
    )
    activity_view = agentkit.agent.read_session_view(thread_id="thr-1", view="activity")
    activity_text = agentkit.agent.render_session_view(activity_view)
    assert "ToolResult: 429 passed" in activity_text
    assert "ToolError: exit 1" in activity_text

    reprojected = agentkit.agent.render_session_view(activity_view, view="trace")
    assert "429 passed" not in reprojected
    assert "ToolError: exit 1" in reprojected

    raw_compact = _jsonl(
        [
            {"step_index": 0, "type": "USER_INPUT", "content": "/compact"},
            {"step_index": 1, "type": "USER_INPUT", "content": "Real prompt"},
        ]
    )
    events = agentkit.agent.decode_transcript_bytes(raw_compact)
    assert [(e.kind, e.text) for e in events] == [
        ("control", "/compact"),
        ("user", "Real prompt"),
    ]
    assert [
        e.text for e in agentkit.agent.filter_session_events(events, "messages")
    ] == ["Real prompt"]
