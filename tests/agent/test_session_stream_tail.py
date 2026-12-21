from __future__ import annotations

import json
import tracemalloc
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import (
    ConfigError,
    FileSessionCursor,
    FileSessionTarget,
    SessionStreamTail,
    SessionViewError,
    T3SessionCursor,
    T3SessionTarget,
    render_session_view,
)
from agentkit.agent._proc import ProcOutcome


def _jline(obj: dict[str, Any]) -> bytes:
    return (json.dumps(obj) + "\n").encode("utf-8")


def test_file_read_tail_continuity_pending_work_budget_and_reanchor(
    tmp_path: Path,
) -> None:
    tr = tmp_path / "session.jsonl"
    tr.write_bytes(
        _jline({"role": "user", "content": "first"})
        + b'{"role":"assistant","content":"half'
    )
    tgt = FileSessionTarget.from_input(tr)

    t1 = tgt.read_tail()
    assert isinstance(t1, SessionStreamTail)
    assert (t1.continued, t1.has_pending, t1.has_more) == (False, True, False)
    assert [ev.text for ev in t1.events] == ["first"]
    assert [ev.line for ev in t1.events] == [1]
    assert t1.updated_at == tr.stat().st_mtime
    batch_same = tgt.read()
    assert batch_same is not None and t1.end_cursor == batch_same.end_cursor

    t1_wait = tgt.read_tail(cursor=t1.end_cursor)
    assert (t1_wait.continued, t1_wait.has_pending, t1_wait.events) == (True, True, ())
    assert t1_wait.end_cursor == t1.end_cursor

    with tr.open("ab") as fh:
        fh.write(
            b' done"}\n'
            + _jline({"role": "user", "content": "a" * 400})
            + _jline({"role": "assistant", "content": "tail-reply"})
        )

    t2 = tgt.read_tail(cursor=t1.end_cursor, max_work_tokens=50)
    assert (t2.continued, t2.has_pending, t2.has_more) == (True, False, True)
    assert t2.work_tokens >= 50 and [ev.text for ev in t2.events] == [
        "half done",
        "a" * 400,
    ]
    assert [ev.line for ev in t2.events] == [2, 3]

    t3 = tgt.read_tail(cursor=t2.end_cursor, max_work_tokens=50)
    assert (t3.continued, t3.has_pending, t3.has_more) == (True, False, False)
    assert [ev.line for ev in t3.events] == [4]
    assert render_session_view(t3.events, view="trace") == "Assistant: tail-reply"

    tr.write_bytes(_jline({"role": "user", "content": "replaced"}))
    t4 = tgt.read_tail(cursor=t3.end_cursor)
    assert t4.continued is False and [ev.text for ev in t4.events] == ["replaced"]

    with pytest.raises(ConfigError, match="file cursor"):
        tgt.read_tail(cursor=T3SessionCursor(position=0))
    with pytest.raises(ConfigError, match="max_items"):
        tgt.read_tail(max_items=0)
    with pytest.raises(ConfigError, match="max_work_tokens"):
        tgt.read_tail(max_work_tokens=0)


def test_file_read_tail_bounded_memory_oversized_and_pre_trace_work(
    tmp_path: Path,
) -> None:
    thinking_tr = tmp_path / "thinking.jsonl"
    thinking_tr.write_bytes(
        _jline({"type": "PLANNER_RESPONSE", "thinking": "x" * 1000})
    )
    thinking_tail = FileSessionTarget.from_input(thinking_tr).read_tail()
    assert thinking_tail.events == () and thinking_tail.work_tokens == 250

    multi_tr = tmp_path / "multi.jsonl"
    multi_tr.write_bytes(
        _jline(
            {
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"name": "Read", "args": {"path": "a"}},
                    {"name": "Read", "args": {"path": "b"}},
                ],
            }
        )
        + _jline(
            {
                "type": "PLANNER_RESPONSE",
                "tool_calls": [{"name": "Read", "args": {"path": "c"}}],
            }
        )
    )
    multi_tail = FileSessionTarget.from_input(multi_tr).read_tail(max_items=2)
    assert [ev.line for ev in multi_tail.events] == [1, 2]
    assert len({ev.call_id for ev in multi_tail.events}) == 2

    tr = tmp_path / "large.jsonl"
    blob = _jline({"role": "user", "content": "B" * 600_000})
    normal = _jline({"role": "user", "content": "m" * 3800})
    with tr.open("wb") as fh:
        fh.write(blob)
        for _ in range(3000):
            fh.write(normal)
        fh.write(b'{"role":"user","content":"' + b"Z" * 600_000)

    tgt = FileSessionTarget.from_input(tr)
    tracemalloc.start()
    try:
        tail = tgt.read_tail(max_items=20)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(tail.events) == 20 and tail.has_pending is True and not tail.has_more
    assert peak < 5 * 1024 * 1024
    full_batch = tgt.read()
    assert full_batch is not None and tail.end_cursor == full_batch.end_cursor


def test_t3_read_tail_forward_pagination_watermark_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    items_state: list[dict[str, Any]] = [
        {
            "position": i,
            "itemId": f"m-{i}",
            "kind": "user" if i % 2 == 0 else "assistant",
            "text": f"msg-{i}",
            "ts": f"2026-12-20T10:00:{i:02d}Z",
            "status": "completed",
            "finalized": i != 3,
        }
        for i in range(6)
    ]

    def fake_run(cmd: list[str], **_kw: Any) -> ProcOutcome:
        calls.append(cmd)
        after_pos = int(cmd[cmd.index("--after-position") + 1])
        limit = int(cmd[cmd.index("--limit") + 1])
        matching = [it for it in items_state if it["position"] > after_pos]
        payload = {
            "thread": {"threadId": "thr-tail", "updatedAt": "2026-12-20T10:00:59Z"},
            "items": matching[:limit],
            "hasMore": len(matching) > limit,
        }
        return ProcOutcome(0, json.dumps(payload).encode("utf-8"), b"", False, False)

    monkeypatch.setattr("agentkit.agent._view.run_process", fake_run)
    tgt = T3SessionTarget(thread_id="thr-tail", base_dir=str(tmp_path))

    t1 = tgt.read_tail(max_items=2)
    assert (t1.continued, t1.has_pending, t1.has_more) == (False, True, False)
    assert t1.end_cursor == T3SessionCursor(position=2) and t1.updated_at is not None
    assert [ev.text for ev in t1.events] == ["msg-1", "msg-2"]
    assert ["--after-position", "-1", "--limit", "2"] == calls[0][
        calls[0].index("--after-position") : calls[0].index("--limit") + 2
    ]
    assert ["--after-position", "1", "--limit", "2"] == calls[1][
        calls[1].index("--after-position") : calls[1].index("--limit") + 2
    ]

    items_state[3] |= {"finalized": True, "text": "voice-transcribed-3"}
    t2 = tgt.read_tail(cursor=t1.end_cursor, max_items=2, max_work_tokens=1)
    assert (t2.continued, t2.has_pending, t2.has_more) == (True, False, True)
    assert t2.end_cursor == T3SessionCursor(position=3)
    assert [ev.text for ev in t2.events] == ["voice-transcribed-3"]

    t3 = tgt.read_tail(cursor=t2.end_cursor, max_items=2)
    assert (t3.continued, t3.has_pending, t3.has_more) == (True, False, False)
    assert t3.end_cursor == T3SessionCursor(position=5)
    assert [ev.text for ev in t3.events] == ["msg-4", "msg-5"]

    with pytest.raises(ConfigError, match="t3 cursor"):
        tgt.read_tail(cursor=FileSessionCursor(byte_offset=10))

    for bad_payload, pattern in (
        (
            {"thread": {"threadId": "thr-tail"}, "items": [], "hasMore": "yes"},
            "hasMore",
        ),
        ({"thread": {"threadId": "thr-tail"}, "items": []}, "hasMore"),
        ({"thread": {"threadId": "thr-tail"}, "items": [], "hasMore": True}, "empty"),
    ):
        monkeypatch.setattr(
            "agentkit.agent._view.run_process",
            lambda _cmd, p=bad_payload, **_kw: ProcOutcome(
                0, json.dumps(p).encode("utf-8"), b"", False, False
            ),
        )
        with pytest.raises(SessionViewError, match=pattern):
            tgt.read_tail(max_items=2)
