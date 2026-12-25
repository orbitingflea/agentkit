"""Contract tests for T3 user-channel classification, proxy unwrapping, and bounded walks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fake_t3 import serve_t3

import agentkit.agent
from agentkit.agent._proc import ProcOutcome


def _jsonl(rows: list[Any], *, trailing_newline: bool = True) -> bytes:
    lines = [row if isinstance(row, str) else json.dumps(row) for row in rows]
    joined = "\n".join(lines) + ("\n" if trailing_newline else "")
    return joined.encode("utf-8")


def _codex(payload: dict[str, Any]) -> dict[str, Any]:
    return {"type": "response_item", "payload": payload}


def test_t3_user_channel_classification_and_pinned_notices() -> None:
    rows = [
        {
            "role": "user",
            "content": (
                "Context handoff (merge_back / fork_delta_summary):\n"
                "Prior summary.\n\nUser message:\nReal user follow-up"
            ),
        },
        {
            "role": "user",
            "content": (
                "Context handoff (manual_context):\nPrior.\n\nUser message:\n"
                '[T3 Code: the agent in T3 thread "p" sent this.]\n\nDo step 2'
            ),
        },
        {"role": "user", "content": "[T3 Code: automated wake]"},
        {
            "role": "user",
            "content": (
                "[T3 Code: server]\n\n"
                "You have unread inbox message(s). Check and address them."
            ),
        },
        {
            "role": "user",
            "content": "Delegated task node:1 (Build) [completed]:\nVERDICT: PASS",
        },
        {
            "role": "user",
            "content": "Delegated task node:2 [failed]. Use task_status.",
        },
        {
            "role": "user",
            "content": "Delegated task node:3 [cancelled]: stopped",
        },
        {
            "role": "user",
            "content": "Delegated task node:4 [interrupted]: timeout",
        },
        {
            "role": "user",
            "content": "Delegated task node:5 reached a terminal state.",
        },
        {
            "role": "user",
            "content": "Delegated tasks t-1, t-2 reached terminal states. Use task_status.",
        },
        {
            "role": "user",
            "content": "Delegated task t-1 asked a question and is still working.",
        },
        {
            "role": "user",
            "content": "Delegated task t-1 is blocked on a question and cannot continue until it is answered.",
        },
        {
            "role": "user",
            "content": "[T3 Code: server]\n\nDelegated task t-9 [completed]: ok",
        },
        {"role": "user", "content": "Delegated task tests are failing."},
        {"role": "user", "content": "Literal tag </runtime_info>"},
    ]
    events = agentkit.agent.decode_transcript_bytes(_jsonl(rows))
    assert [e.text for e in events if e.kind == "user"] == [
        "Real user follow-up",
        "Delegated task tests are failing.",
        "Literal tag </runtime_info>",
    ]
    assert [e.text for e in events if e.kind == "agent_message"] == [
        '[T3 Code: the agent in T3 thread "p" sent this.]\n\nDo step 2'
    ]
    notices = [e for e in events if e.kind == "notice"]
    assert len(notices) == 9
    controls = [e for e in events if e.kind == "control"]
    assert len(controls) == 4


def test_proxy_tool_unwrapping_across_three_clis() -> None:
    rows = [
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [
                {
                    "name": "call_mcp_tool",
                    "args": {
                        "ServerName": "t3-code",
                        "ToolName": "delegate_task",
                        "Arguments": {"task": "Run tests", "mode": "wait"},
                    },
                },
                {
                    "name": "call_mcp_tool",
                    "args": {
                        "ServerName": "t3-code",
                        "ToolName": "tool_call",
                        "Arguments": json.dumps(
                            {
                                "name": "t3_thread_read",
                                "arguments": {"threadId": "abc", "view": "messages"},
                            }
                        ),
                    },
                },
                {
                    "name": "call_mcp_tool",
                    "args": {
                        "ServerName": "demo",
                        "ToolName": "ping",
                        "Arguments": {"x": 1},
                    },
                },
                {
                    "name": "mcp_t3-code_tool_call",
                    "args": {
                        "name": " pull_request_create ",
                        "arguments": {"title": "t"},
                    },
                },
                {
                    "name": "mcp_t3_code_tool_call",
                    "args": {"name": "tool_call", "arguments": {"name": "nested"}},
                },
                {
                    "name": "mcp_t3_code_tool_call",
                    "args": {"name": "tool_search", "arguments": {}},
                },
                {
                    "name": "mcp_t3_code_tool_call",
                    "args": {"name": "valid", "arguments": None},
                },
            ],
        },
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "c1",
                        "name": "mcp__t3-code__tool_call",
                        "input": {"name": "t3_thread_list"},
                    }
                ],
            },
        },
        _codex(
            {
                "type": "function_call",
                "call_id": "x1",
                "name": "mcp__T3_CODE__tool_call",
                "arguments": json.dumps(
                    {"name": "t3_thread_send", "arguments": {"message": "hi"}}
                ),
            }
        ),
    ]
    calls = [
        e
        for e in agentkit.agent.decode_transcript_bytes(_jsonl(rows))
        if e.kind == "tool_call"
    ]
    assert [(c.tool_name, c.proxy_name, c.args) for c in calls] == [
        ("delegate_task", "call_mcp_tool", {"task": "Run tests", "mode": "wait"}),
        (
            "t3_thread_read",
            "call_mcp_tool/tool_call",
            {"threadId": "abc", "view": "messages"},
        ),
        ("demo/ping", "call_mcp_tool", {"x": 1}),
        ("pull_request_create", "mcp_t3-code_tool_call", {"title": "t"}),
        (
            "mcp_t3_code_tool_call",
            None,
            {"name": "tool_call", "arguments": {"name": "nested"}},
        ),
        ("mcp_t3_code_tool_call", None, {"name": "tool_search", "arguments": {}}),
        ("mcp_t3_code_tool_call", None, {"name": "valid", "arguments": None}),
        ("t3_thread_list", "mcp__t3-code__tool_call", {}),
        ("t3_thread_send", "mcp__T3_CODE__tool_call", {"message": "hi"}),
    ]


def test_fault_isolation_and_bounded_tail_walk() -> None:
    deep = ("[" * 5000) + ("]" * 5000)
    raw = (
        b"\xff\xfe\n"
        + deep.encode("ascii")
        + b"\n"
        + _jsonl(
            [
                ["not-a-dict"],
                {"type": ["user"], "message": {"content": "bad"}},
                {"role": {"k": "v"}, "content": "bad"},
                {"role": "user", "content": "line 6"},
                {"role": "user", "content": "line 7"},
            ],
            trailing_newline=True,
        )
        + b'{"role":"user","content":"incomplete"}'
    )
    events = agentkit.agent.decode_transcript_bytes(raw)
    assert [(e.line, e.text) for e in events] == [(6, "line 6"), (7, "line 7")]

    bounded = agentkit.agent.decode_transcript_bytes(
        raw, start_line=7, tail_start_line=1, max_tail_lines=1
    )
    assert [(e.line, e.text) for e in bounded] == [(7, "line 7")]

    assert (
        agentkit.agent.decode_transcript_bytes(b'{"role":"user","content":"no nl"}')
        == ()
    )
    assert agentkit.agent.decode_transcript_bytes(raw, max_tail_lines=0) == ()
    assert agentkit.agent.decode_transcript_bytes(raw, max_line_bytes=0) == ()
    assert agentkit.agent.decode_transcript_bytes(raw, max_scan_bytes=0) == ()


@pytest.mark.parametrize("view", ["messages", "trace", "activity"])
def test_a_live_t3_thread_looks_like_its_saved_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, view: Any
) -> None:
    call = {"kind": "tool_call", "toolName": "Bash", "text": "raw", "output": "why"}
    items = [
        {"kind": "user", "text": "Fix it"},
        {"kind": "thinking", "text": "hm"},
        {**call, "status": "completed", "isError": False},
        {**call, "status": "failed", "isError": False},
        {"kind": "assistant", "text": "Done"},
        {"kind": "thinking", "text": "ok"},
    ]
    items = [{"position": at, **item} for at, item in enumerate(items)]
    data = json.dumps({"thread": {"threadId": "t"}, "items": items}).encode()
    serve_t3(monkeypatch, lambda cmd, **_: ProcOutcome(0, data, b"", False, False))

    read = agentkit.agent.read_session_view
    for limit in (1, 2, None):
        live = read(thread_id="t", base_dir=tmp_path, view=view, limit=limit)
        saved = agentkit.agent.decode_t3_session_view(data, view=view, limit=limit)
        assert live.events == saved.events
    calls = [event for event in live.events if event.kind == "tool_call"]
    expected = {"messages": [], "trace": [None, "why"], "activity": ["why", "why"]}
    assert [event.output for event in calls] == expected[view]
    assert [event.is_error for event in calls] == [False, True][: len(calls)]


def test_a_very_long_number_does_not_hide_the_session(tmp_path: Path) -> None:
    digits = "9" * 5000
    call = (
        f'{{"type":"tool_use","id":"x","name":"Bash","input":{{"n":{digits},"m":7}}}}'
    )
    path = tmp_path / "bbbb1111-1111-4111-8111-111111111111.jsonl"
    path.write_text(
        f'{{"type":"assistant","message":{{"role":"assistant","content":[{call}]}}}}\n'
    )
    (event,) = agentkit.agent.read_session_view(path=path).events
    assert event.args == {"n": digits, "m": 7}
