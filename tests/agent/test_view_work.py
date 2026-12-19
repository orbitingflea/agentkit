"""Contract tests for shared pre-filtering work-token estimation."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

import agentkit.agent


def _jsonl(rows: list[dict[str, Any]]) -> bytes:
    return ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode(
        "utf-8"
    )


def _claude_user(content: Any, **extra: Any) -> dict[str, Any]:
    return {"type": "user", **extra, "message": {"role": "user", "content": content}}


def _claude_assistant(content: Any) -> dict[str, Any]:
    return {"type": "assistant", "message": {"role": "assistant", "content": content}}


def _codex(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "response_item",
        "timestamp": "2026-12-17T10:00:00Z",
        "payload": payload,
    }


def test_event_work_tokens_counts_full_work_excludes_control_and_handles_cjk() -> None:
    assert (
        agentkit.agent.estimate_event_work_tokens(
            agentkit.agent.SessionEvent(kind="control", text="x" * 10_000, line=1)
        )
        == 0
    )
    assert (
        agentkit.agent.estimate_event_work_tokens(
            agentkit.agent.SessionEvent(kind="user", text="   ", line=1)
        )
        == 0
    )
    assert (
        agentkit.agent.estimate_event_work_tokens(
            agentkit.agent.SessionEvent(kind="user", text="a" * 40, line=1)
        )
        == 10
    )
    assert (
        agentkit.agent.estimate_event_work_tokens(
            agentkit.agent.SessionEvent(kind="assistant", text="工作量测试", line=1)
        )
        == 5
    )
    assert (
        agentkit.agent.estimate_event_work_tokens(
            agentkit.agent.SessionEvent(kind="thinking", text="a" * 80, line=1)
        )
        == 20
    )
    assert (
        agentkit.agent.estimate_event_work_tokens(
            agentkit.agent.SessionEvent(kind="notice", text="done", line=1)
        )
        == 1
    )
    assert (
        agentkit.agent.estimate_event_work_tokens(
            agentkit.agent.SessionEvent(kind="user", text="ab\ud800cd", line=1)
        )
        == 2
    )

    ok_res = agentkit.agent.SessionEvent(
        kind="tool_result", text="", output="z" * 4_000, is_error=False, line=2
    )
    err_res = agentkit.agent.SessionEvent(
        kind="tool_result", text="z" * 4_000, output="z" * 4_000, is_error=True, line=3
    )
    assert agentkit.agent.estimate_event_work_tokens(ok_res) == 1_000
    assert agentkit.agent.estimate_event_work_tokens(err_res) == 1_000

    big_body = "x" * 20_000
    write_call = agentkit.agent.SessionEvent(
        kind="tool_call",
        tool_name="Write",
        args=MappingProxyType({"file_path": "/a.py", "content": big_body}),
        line=4,
    )
    assert agentkit.agent.estimate_event_work_tokens(write_call) > 5_000

    t3_call = agentkit.agent.SessionEvent(
        kind="tool_call",
        tool_name="Bash",
        args={"command": "pytest"},
        text="short",
        output="o" * 800,
    )
    assert agentkit.agent.estimate_event_work_tokens(t3_call) >= 200


def test_work_tokens_across_claude_codex_and_agy_transcripts(tmp_path: Path) -> None:
    claude_data = _jsonl(
        [
            {"type": "progress", "data": "p" * 40_000},
            _claude_user("system meta " + "m" * 20_000, isMeta=True),
            _claude_user("old compact summary " + "c" * 20_000, isCompactSummary=True),
            _claude_user("Run the checks."),
            _claude_assistant(
                [
                    {"type": "thinking", "thinking": "t" * 4_000},
                    {
                        "type": "tool_use",
                        "id": "tu-1",
                        "name": "Write",
                        "input": {"file_path": "/w.py", "content": "w" * 8_000},
                    },
                ]
            ),
            _claude_user(
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu-1",
                        "is_error": False,
                        "content": "r" * 16_000,
                    }
                ]
            ),
            _claude_assistant([{"type": "text", "text": "Done."}]),
        ]
    )
    claude_events = agentkit.agent.decode_transcript_bytes(claude_data)
    total_claude = sum(map(agentkit.agent.estimate_event_work_tokens, claude_events))
    assert 7_000 <= total_claude <= 7_200
    trace_only = agentkit.agent.filter_session_events(claude_events, "trace")
    trace_tokens = sum(map(agentkit.agent.estimate_event_work_tokens, trace_only))
    assert trace_tokens < total_claude - 4_500

    codex_data = _jsonl(
        [
            {"type": "event_msg", "payload": {"type": "token_count", "total": 999_999}},
            _codex(
                {
                    "type": "message",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "d" * 24_000}],
                }
            ),
            _codex(
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "# AGENTS.md instructions\n" + "a" * 24_000,
                        },
                        {"type": "input_text", "text": "Check status."},
                    ],
                }
            ),
            _codex(
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "exec_command",
                    "arguments": json.dumps({"cmd": "pytest -q"}),
                }
            ),
            _codex(
                {
                    "type": "function_call_output",
                    "call_id": "c1",
                    "output": "Exit code: 0\n" + "o" * 12_000,
                }
            ),
        ]
    )
    codex_events = agentkit.agent.decode_transcript_bytes(codex_data)
    total_codex = sum(map(agentkit.agent.estimate_event_work_tokens, codex_events))
    assert 3_000 <= total_codex <= 3_100

    agy_file = tmp_path / "transcript_full.jsonl"
    agy_file.write_bytes(
        _jsonl(
            [
                {
                    "step_index": 0,
                    "source": "SYSTEM_SDK",
                    "type": "SYSTEM_MESSAGE",
                    "status": "DONE",
                    "content": "s" * 20_000,
                },
                {
                    "step_index": 1,
                    "source": "USER_EXPLICIT",
                    "type": "USER_INPUT",
                    "status": "DONE",
                    "content": "Inspect build.",
                },
                {
                    "step_index": 2,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "status": "DONE",
                    "thinking": "h" * 2_000,
                    "content": "Checking.",
                    "tool_calls": [
                        {"name": "run_command", "args": {"CommandLine": "make test"}}
                    ],
                },
                {
                    "step_index": 3,
                    "source": "MODEL",
                    "type": "GENERIC",
                    "status": "DONE",
                    "content": "Command exited with code 0.\n" + "g" * 10_000,
                },
            ]
        )
    )
    agy_activity = agentkit.agent.read_session_view(path=agy_file, view="activity")
    total_agy = sum(map(agentkit.agent.estimate_event_work_tokens, agy_activity.events))
    assert 3_000 <= total_agy <= 3_100


def test_tool_work_counts_each_payload_once() -> None:
    task = "run this check " * 1000
    failed = agentkit.agent.SessionEvent(
        kind="tool_call",
        tool_name="delegate",
        args={"task": task},
        text=task + "failed",
        is_error=True,
    )
    assert 3750 <= agentkit.agent.estimate_event_work_tokens(failed) < 3800
    error = agentkit.agent.SessionEvent(
        kind="tool_result", output="part", text="failure " * 1000, is_error=True
    )
    assert agentkit.agent.estimate_event_work_tokens(error) >= 2000
