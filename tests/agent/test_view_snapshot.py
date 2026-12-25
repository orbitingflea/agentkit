from __future__ import annotations

import json

import pytest

from agentkit.agent import (
    ConfigError,
    SessionViewError,
    decode_jsonl_session_view,
    decode_t3_session_view,
    render_session_view,
)

_T3_RAW = json.dumps(
    {
        "thread": {"threadId": "thr-1", "providerInstanceId": "codex"},
        "sessionViewV1": {"designTreeMarkdown": "## Tree\n- root"},
        "items": [
            {"kind": "user", "text": "check status", "itemId": "u1"},
            {"kind": "thinking", "text": "thought", "itemId": "th1"},
            {
                "kind": "tool_call",
                "toolName": "bash",
                "args": {"cmd": "ls"},
                "isError": False,
                "text": '{"output":"secret-ok"}',
                "output": "secret-ok",
            },
            {
                "kind": "tool_call",
                "toolName": "bash",
                "args": {"cmd": "false"},
                "status": "failed",
                "output": "boom",
            },
            {"kind": "notice", "text": "Import stopped, disk full", "isError": True},
            {"kind": "notice", "text": "background note"},
            {"kind": "assistant", "text": "child", "parentItemId": "tc1"},
            {"kind": "assistant", "text": "all green", "itemId": "a1"},
        ],
    }
).encode()

_CLAUDE_RAW = (
    b'{"type":"user","timestamp":"2026-12-21T00:00:00Z",'
    b'"message":{"role":"user","content":"hi"}}\n'
    b'{"type":"assistant","timestamp":"2026-12-21T00:00:01Z",'
    b'"message":{"role":"assistant","content":['
    b'{"type":"thinking","thinking":"hmm"},{"type":"text","text":"ok"}]}}\n'
)


def test_decode_t3_session_view_projections() -> None:
    msg = decode_t3_session_view(_T3_RAW, view="messages")
    assert msg.source == "t3"
    assert msg.provider == "codex"
    assert [ev.text for ev in msg.events] == ["check status", "all green"]
    assert msg.design_tree_markdown == "## Tree\n- root"

    act = decode_t3_session_view(_T3_RAW, view="activity")
    assert [ev.kind for ev in act.events] == [
        "user",
        "thinking",
        "tool_call",
        "tool_call",
        "notice",
        "notice",
        "assistant",
        "assistant",
    ]
    assert act.events[2].output == "secret-ok"
    assert act.design_tree_markdown is None

    trace = decode_t3_session_view(_T3_RAW, view="trace")
    assert [ev.kind for ev in trace.events] == [
        "user",
        "tool_call",
        "tool_call",
        "notice",
        "assistant",
        "assistant",
    ]
    assert trace.events[1].output is None and trace.events[1].text == ""
    assert trace.events[2].output == "boom" and trace.events[2].is_error is True
    assert trace.events[3].text == "Import stopped, disk full"
    rendered_trace = render_session_view(trace)
    assert "ToolError: boom" in rendered_trace
    assert "Notice: Import stopped, disk full" in rendered_trace

    limited = decode_t3_session_view(_T3_RAW, view="trace", limit=2)
    assert [ev.text for ev in limited.events] == ["child", "all green"]

    for bad_limit in (0, -5):
        with pytest.raises(ConfigError, match="limit"):
            decode_t3_session_view(_T3_RAW, limit=bad_limit)

    with pytest.raises(SessionViewError, match="UTF-8"):
        decode_t3_session_view(b"\xff\xfe")
    with pytest.raises(SessionViewError, match="invalid JSON"):
        decode_t3_session_view(b"not-json")


def test_decode_jsonl_session_view_and_validation() -> None:
    msg = decode_jsonl_session_view(_CLAUDE_RAW, view="messages")
    assert msg.source == "archive"
    assert msg.provider == "claude"
    assert [ev.text for ev in msg.events] == ["hi", "ok"]

    act = decode_jsonl_session_view(_CLAUDE_RAW, view="activity", start_line=2)
    assert [ev.kind for ev in act.events] == ["thinking", "assistant"]

    limited = decode_jsonl_session_view(_CLAUDE_RAW, view="messages", limit=1)
    assert [ev.text for ev in limited.events] == ["ok"]

    with pytest.raises(ConfigError, match="start_line"):
        decode_jsonl_session_view(_CLAUDE_RAW, start_line=0)
    with pytest.raises(ConfigError, match="end_line"):
        decode_jsonl_session_view(_CLAUDE_RAW, start_line=3, end_line=2)
    with pytest.raises(ConfigError, match="limit"):
        decode_jsonl_session_view(_CLAUDE_RAW, limit=0)

    compact_agy = (
        b'{"step_index":1,"type":"USER_INPUT","truncated_fields":["content"]}\n'
    )
    with pytest.raises(SessionViewError, match="truncated_fields"):
        decode_jsonl_session_view(compact_agy)
