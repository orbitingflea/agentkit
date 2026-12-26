from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fake_t3 import serve_t3
from fakes import t3_token as _t3_token

from agentkit._source_hash import parse_source_locator
from agentkit.agent import (
    ConfigError,
    FileSessionCursor,
    FileSessionTarget,
    SessionEvent,
    SessionStreamEvent,
    SessionViewError,
    T3SessionCursor,
    T3SessionTarget,
    parse_session_cursor,
    parse_session_target,
    resolve_hook_batch_target,
    resolve_session_source_excerpt,
)
from agentkit.agent._proc import ProcOutcome


def test_file_session_stream_incremental_reanchor_pending_and_snapshot_excerpt(
    tmp_path: Path,
) -> None:
    tr = tmp_path / "standalone.jsonl"
    tr.write_text(
        json.dumps(
            {
                "role": "user",
                "content": "First durable note.",
                "timestamp": "2026-12-19T10:00:00Z",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    tgt = FileSessionTarget.from_input(tr)
    assert tgt.check() == "live"
    assert parse_session_target(tgt.to_dict()) == tgt

    b1 = tgt.read()
    assert b1 is not None
    assert not b1.has_pending
    assert len(b1.events) == 1
    assert b1.events[0].seq == 1
    assert b1.events[0].as_of == "2026-12-19"
    assert b1.unread_work_tokens > 0
    assert tgt.is_quiet(b1.quiet_stamp)
    assert "#L1#sha:" in b1.source_locator(1, 1, "First durable note.", session_id="s1")

    with tr.open("a", encoding="utf-8") as fh:
        fh.write('{"role":"assistant","content":"partial')
    assert not tgt.is_quiet(b1.quiet_stamp)

    b2 = tgt.read(cursor=b1.end_cursor)
    assert b2 is not None
    assert b2.has_pending is True
    assert not b2.has_unread
    assert b2.through_seq == 1
    assert b2.end_cursor == b1.end_cursor

    with tr.open("a", encoding="utf-8") as fh:
        fh.write(' finished"}\n')
    assert tgt.read(cursor=b1.end_cursor, min_work=1000) is None
    b3 = tgt.read(cursor=b1.end_cursor)
    assert b3 is not None
    assert b3.has_pending is False
    assert b3.has_unread is True
    assert b3.through_seq == 1
    assert [ev.seq for ev in b3.events] == [1, 2]
    assert "partial finished" in b3.events[1].text

    full = tgt.read()
    assert full is not None
    tr.write_text(
        json.dumps({"role": "user", "content": "Replaced completely."}) + "\n",
        encoding="utf-8",
    )
    snap_excerpt = full.source_excerpt(1, 2)
    assert snap_excerpt is not None
    assert "First durable note." in snap_excerpt
    assert "partial finished" in snap_excerpt

    reanchored = tgt.read(cursor=b3.end_cursor)
    assert reanchored is not None
    assert reanchored.through_seq == 0
    assert len(reanchored.events) == 1
    assert "Replaced completely." in reanchored.events[0].text

    with pytest.raises(ConfigError, match="file cursor"):
        tgt.read(cursor=T3SessionCursor(position=0))

    link = tmp_path / "link.jsonl"
    link.symlink_to(tr)
    sym_tgt = FileSessionTarget.from_input(link)
    assert sym_tgt.path == tgt.path
    assert sym_tgt.check() == "live"
    sym_batch = sym_tgt.read()
    assert sym_batch is not None and len(sym_batch.events) == 1

    raw_sym = FileSessionTarget(path=str(link))
    assert raw_sym.check() == "unreadable"
    with pytest.raises(SessionViewError):
        raw_sym.read()

    tr.unlink()
    assert tgt.check() == "missing"
    with pytest.raises(SessionViewError):
        tgt.read()


def test_t3_session_stream_watermark_hold_advance_and_strict_finalized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items_state: list[dict[str, Any]] = [
        {
            "position": 0,
            "itemId": "m-0",
            "kind": "user",
            "text": "First message.",
            "ts": "2026-12-19T12:00:00Z",
            "status": "completed",
            "finalized": True,
        },
        {
            "position": 1,
            "itemId": "m-1",
            "kind": "user",
            "text": "[Voice transcribing...]",
            "ts": "2026-12-19T12:00:05Z",
            "status": "completed",
            "finalized": False,
        },
        {
            "position": 2,
            "itemId": "m-2",
            "kind": "assistant",
            "text": "Later finalized reply.",
            "ts": "2026-12-19T12:00:10Z",
            "status": "completed",
            "finalized": True,
        },
    ]

    def fake_run(cmd: list[str], **_kw: Any) -> ProcOutcome:
        if "--after-position" in cmd:
            after_pos = int(cmd[cmd.index("--after-position") + 1])
            out_items = [it for it in items_state if it["position"] > after_pos]
        elif "--messages" in cmd and cmd[cmd.index("--messages") + 1] == "0":
            out_items = []
        else:
            out_items = list(items_state)
        return ProcOutcome(
            0,
            json.dumps({"thread": {"threadId": "thr-1"}, "items": out_items}).encode(
                "utf-8"
            ),
            b"",
            False,
            False,
        )

    serve_t3(monkeypatch, fake_run)
    tgt = T3SessionTarget(thread_id="thr-1", base_dir=str(tmp_path))
    assert tgt.check() == "live"
    assert parse_session_target(tgt.to_dict()) == tgt
    assert parse_session_cursor(
        T3SessionCursor(position=2).to_dict()
    ) == T3SessionCursor(position=2)

    b1 = tgt.read()
    assert b1 is not None
    assert b1.has_pending is True
    assert b1.quiet_stamp == ()
    assert [ev.seq for ev in b1.events] == [1]
    assert b1.end_cursor == T3SessionCursor(position=0)
    assert b1.source_locator(1, 1, "User: First message.").startswith(
        "t3:thr-1#item:m-0#sha:"
    )
    assert not tgt.is_quiet(b1.quiet_stamp)

    items_state[1] = {
        "position": 1,
        "itemId": "m-1",
        "kind": "user",
        "text": "Real voice transcript.",
        "ts": "2026-12-19T12:00:05Z",
        "status": "completed",
        "finalized": True,
    }
    assert tgt.read(cursor=b1.end_cursor, min_work=1000) is None
    b2 = tgt.read(cursor=b1.end_cursor)
    assert b2 is not None
    assert b2.has_pending is False
    assert b2.through_seq == 1
    assert [ev.seq for ev in b2.events] == [1, 2, 3]
    assert b2.end_cursor == T3SessionCursor(position=2)
    assert b2.quiet_stamp == (2,)
    assert b2.source_locator(2, 3, "User: Real voice transcript.").startswith(
        "t3:thr-1#pos:1-2#sha:"
    )
    assert b2.source_excerpt(2, 3) == (
        "User: Real voice transcript.\nAssistant: Later finalized reply."
    )
    assert tgt.is_quiet(b2.quiet_stamp)

    with pytest.raises(ConfigError, match="t3 cursor"):
        tgt.read(cursor=FileSessionCursor(byte_offset=10))

    items_state.append(
        {
            "position": 3,
            "itemId": "m-3",
            "kind": "user",
            "text": "Missing finalized field.",
            "status": "completed",
        }
    )
    with pytest.raises(SessionViewError, match="finalized"):
        tgt.read(cursor=b2.end_cursor)


def test_resolve_hook_session_target_never_falls_back_on_t3_launches(
    tmp_path: Path,
) -> None:
    native = tmp_path / "native.jsonl"
    native.write_text('{"role":"user","content":"hello"}\n', encoding="utf-8")
    t3_dir = tmp_path / "t3-base"
    t3_dir.mkdir()

    t3_tgt = resolve_hook_batch_target(
        (
            {
                "launch": "t3-thread",
                "inbox_target": _t3_token(t3_dir, "thr-99"),
                "transcript_path": str(native),
            },
        )
    )
    assert t3_tgt == T3SessionTarget(thread_id="thr-99", base_dir=str(t3_dir))

    assert (
        resolve_hook_batch_target(
            (
                {
                    "launch": "t3-thread",
                    "transcript_path": str(native),
                },
            )
        )
        is None
    )

    file_tgt = resolve_hook_batch_target(
        (
            {
                "launch": "interactive-cli",
                "transcript_path": str(native),
            },
        )
    )
    assert file_tgt == FileSessionTarget.from_input(native)


def test_t3_stream_validates_thread_id_and_locators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_t3(
        monkeypatch,
        lambda _cmd, **_kw: ProcOutcome(
            0,
            json.dumps({"thread": {"threadId": "other-thr"}, "items": []}).encode(
                "utf-8"
            ),
            b"",
            False,
            False,
        ),
    )
    with pytest.raises(SessionViewError, match="mismatched threadId"):
        T3SessionTarget(thread_id="thr-want").read()

    items = [
        {
            "position": 0,
            "itemId": "bad#id",
            "kind": "user",
            "text": "Hello",
            "status": "completed",
            "finalized": True,
        },
    ]
    serve_t3(
        monkeypatch,
        lambda cmd, **_kw: ProcOutcome(
            0,
            json.dumps(
                {
                    "thread": {"threadId": cmd[-1]},
                    "items": items,
                    "error": "latest provider run failed",
                }
            ).encode("utf-8"),
            b"",
            False,
            False,
        ),
    )
    target = T3SessionTarget(thread_id="thr-proj")
    assert target.check() == "live"
    batch = target.read()
    assert batch is not None
    assert [ev.text for ev in batch.events] == ["User: Hello"]
    loc = batch.source_locator(1, 1, "User: Hello")
    assert loc.startswith("t3:thr-proj#pos:0#sha:")
    resolved = resolve_session_source_excerpt(parse_source_locator(loc))
    assert resolved.found is True and resolved.excerpt == "User: Hello"

    bad_batch = T3SessionTarget(thread_id="bad#thr").read()
    assert bad_batch is not None
    with pytest.raises(ConfigError, match="invalid thread_id"):
        bad_batch.source_locator(1, 1, "User: Hello")


def test_session_stream_event_constructor_backward_compat_and_raw_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cur = FileSessionCursor(byte_offset=12)

    four_pos = SessionStreamEvent(1, "User: hi", "2026-12-20", cur)
    assert (four_pos.seq, four_pos.text, four_pos.as_of, four_pos.cursor_after) == (
        1,
        "User: hi",
        "2026-12-20",
        cur,
    )
    assert (four_pos.item_id, four_pos.kind, four_pos.event) == (None, None, None)

    five_pos = SessionStreamEvent(2, "User: hi", None, cur, "item-2")
    assert five_pos.item_id == "item-2"
    assert (five_pos.kind, five_pos.event) == (None, None)

    kw_without_kind = SessionStreamEvent(
        seq=3, text="User: hi", as_of=None, cursor_after=cur
    )
    assert (kw_without_kind.seq, kw_without_kind.kind, kw_without_kind.event) == (
        3,
        None,
        None,
    )

    raw = SessionEvent(kind="assistant", text="done")
    from_event = SessionStreamEvent(
        seq=4, text="Assistant: done", as_of=None, cursor_after=cur, event=raw
    )
    assert from_event.kind == "assistant" and from_event.event == raw

    tr = tmp_path / "s.jsonl"
    tr.write_text(
        json.dumps({"role": "user", "content": "Hello from file"}) + "\n",
        encoding="utf-8",
    )
    file_batch = FileSessionTarget.from_input(tr).read()
    assert file_batch is not None and len(file_batch.events) == 1
    assert file_batch.events[0].kind == "user"
    assert file_batch.events[0].event is not None
    assert file_batch.events[0].event.text == "Hello from file"

    serve_t3(
        monkeypatch,
        lambda cmd, **_kw: ProcOutcome(
            0,
            json.dumps(
                {
                    "thread": {"threadId": cmd[-1]},
                    "items": [
                        {
                            "position": 0,
                            "itemId": "it-1",
                            "kind": "user",
                            "text": "Hello from t3",
                            "status": "completed",
                            "finalized": True,
                        }
                    ],
                }
            ).encode("utf-8"),
            b"",
            False,
            False,
        ),
    )
    t3_batch = T3SessionTarget(thread_id="thr-compat").read()
    assert t3_batch is not None and len(t3_batch.events) == 1
    assert t3_batch.events[0].kind == "user"
    assert t3_batch.events[0].event is not None
    assert t3_batch.events[0].event.text == "Hello from t3"
