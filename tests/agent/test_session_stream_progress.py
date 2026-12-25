"""Reading a file in parts gives the same as one reading, and spares the old lines."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest
import test_view_archive_t3 as t3
from fake_t3 import serve_t3

from agentkit._source_hash import parse_source_locator
from agentkit.agent import (
    FileSessionTarget,
    SessionViewError,
    resolve_session_source_excerpt,
)
from agentkit.agent._proc import ProcOutcome
from agentkit.agent._session_stream_types import (
    FileSessionCursor,
    parse_session_cursor,
)


def _call(*names: str) -> dict[str, Any]:
    calls = [{"id": name, "name": "Bash", "args": {"cmd": name}} for name in names]
    return {"type": "PLANNER_RESPONSE", "content": "plan", "tool_calls": calls}


def _result(text: str) -> dict[str, Any]:
    return {"type": "GENERIC", "status": "ERROR", "error": text}


def _write(path: Path, records: list[dict[str, Any]]) -> FileSessionTarget:
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return FileSessionTarget.from_input(path)


def test_reading_in_parts_gives_the_same_as_one_reading(tmp_path: Path) -> None:
    records = [
        {"type": "USER_INPUT", "content": "build it"},
        _call("a", "b"),
        _result("first"),
        {"type": "USER_INPUT", "content": "go on"},
        _result("second"),
        _call("c"),
        _result("third"),
    ]
    target = _write(tmp_path / "transcript_full.jsonl", records)
    whole = target.read_tail()
    calls = [event.call_id for event in whole.events if event.kind == "tool_result"]
    assert calls == ["a", "b", "c"]

    cursor, events, starts = target.initial_cursor(), [], []
    while (part := target.read_tail(cursor=cursor, work_limit=1)).events:
        events += part.events
        starts.append(part.start_seq)
        assert part.has_more == (part.end_seq < len(records))
        saved = json.loads(json.dumps(part.end_cursor.to_dict()))
        cursor = parse_session_cursor(saved)
        assert cursor == part.end_cursor
    assert tuple(events) == whole.events
    assert starts == list(range(len(records)))
    assert part.end_cursor == whole.end_cursor
    assert not part.has_more and not part.omitted


def test_a_bookmark_spares_the_lines_before_it(tmp_path: Path) -> None:
    unreadable = {"type": "GENERIC", "truncated_fields": ["output"]}
    old = [unreadable, _call("a"), _result("one"), _call("b")]
    target = _write(tmp_path / "transcript_full.jsonl", [*old, _result("two")])
    data = Path(target.path).read_bytes()
    size = data.rindex(b"\n", 0, -1) + 1
    place = (size, hashlib.sha256(data[:size]).hexdigest(), os.stat(target.path).st_ino)

    known = FileSessionCursor(*place, open_calls=("b",))
    tail = target.read_tail(cursor=known)
    assert tail.continued and (tail.start_seq, tail.end_seq) == (4, 5)
    assert [(event.line, event.call_id) for event in tail.events] == [(5, "b")]

    tail = target.read_tail(cursor=known, context_after=2)
    assert [event.line for event in tail.events if event.call_id] == [4, 5]
    assert {event.line for event in tail.events} == {3, 4, 5}

    with pytest.raises(SessionViewError, match="truncated_fields"):
        target.read_tail(cursor=FileSessionCursor(*place))


def test_an_unfinished_line_does_not_hide_that_the_file_changed(
    tmp_path: Path,
) -> None:
    path = tmp_path / "growing.jsonl"
    line = json.dumps({"role": "user", "content": "old text"}) + "\n"
    path.write_text(line * 5000 + '{"role":"user"')
    target = FileSessionTarget.from_input(path)
    is_read = threading.Event()

    def change_until_read() -> None:
        for step in itertools.count():
            os.utime(path, ns=(step, step))
            if is_read.is_set():
                return

    writer = threading.Thread(target=change_until_read, daemon=True)
    writer.start()
    raced = target.read_tail()
    is_read.set()
    writer.join()
    assert raced.has_pending and raced.has_more

    settled = target.read_tail(cursor=raced.end_cursor)
    assert settled.has_pending and not settled.has_more


def test_archived_t3_pos_range_matches_turn_positions_with_handoff_empty_and_extra_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uid = "thr-pos-align"
    data = t3.fixture(uid=uid)
    data["tables"][t3.PREFIX + "messages"] = [
        {
            "thread_id": uid,
            "message_id": "m-unused",
            "role": "user",
            "created_at": "2026-12-20T00:00:00Z",
            "payload_json": json.dumps(
                {"id": "m-unused", "role": "user", "text": "UNLINKED_MSG"}
            ),
        },
        {
            "thread_id": uid,
            "message_id": "m4",
            "role": "assistant",
            "run_id": "r2",
            "payload_json": json.dumps({"id": "m4", "text": "RUN_IN_MESSAGE"}),
        },
    ]

    def _turn(
        ordinal: int, tid: str, run: str | None, kind: str, msg: str, text: str
    ) -> dict[str, Any]:
        return {
            "thread_id": uid,
            "ordinal": ordinal,
            "turn_item_id": tid,
            "run_id": run,
            "type": kind,
            "payload_json": json.dumps(
                {"type": kind, "threadId": uid, "messageId": msg, "text": text}
            ),
        }

    data["tables"][t3.PREFIX + "turn_items"] = [
        _turn(
            1,
            "t0",
            "r1",
            "user_message",
            "m0",
            "Context handoff (s)\n\nUser message:\nASK",
        ),
        _turn(2, "t1", "r1", "user_message", "m1", ""),
        {
            "thread_id": uid,
            "ordinal": 3,
            "turn_item_id": "t-call",
            "run_id": "r1",
            "type": "command_execution",
            "status": "failed",
            "payload_json": json.dumps(
                {"type": "command_execution", "threadId": uid, "input": "false"}
            ),
        },
        _turn(4, "t2", "r1", "assistant_message", "m2", "TARGET_REPLY"),
        _turn(5, "t3", "r2", "assistant_message", "m3", "SECOND_RUN_REPLY"),
        _turn(6, "t4", None, "assistant_message", "m4", "RUN_IN_MESSAGE"),
    ]
    t3.write(tmp_path, data)
    (tmp_path / ".agentkit").mkdir()
    (tmp_path / ".agentkit" / "config.json").write_text(
        json.dumps({"transcriptArchive": {"index": "~/index.tsv", "packDir": "~"}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    serve_t3(
        monkeypatch,
        lambda _cmd, **_kw: ProcOutcome(1, b"", b"thread not found", False, False),
    )
    sha = "#sha:000000000000"
    res = resolve_session_source_excerpt(parse_source_locator(f"t3:{uid}#pos:3-3{sha}"))
    assert res.found and res.excerpt == "Assistant: TARGET_REPLY"
    run2 = resolve_session_source_excerpt(
        parse_source_locator(f"t3:{uid}@r2#pos:0-0{sha}")
    )
    assert run2.found and run2.excerpt == "Assistant: SECOND_RUN_REPLY"
    stored = resolve_session_source_excerpt(
        parse_source_locator(f"t3:{uid}@r2#pos:1-1{sha}")
    )
    assert stored.found and stored.excerpt == "Assistant: RUN_IN_MESSAGE"
    oob = resolve_session_source_excerpt(parse_source_locator(f"t3:{uid}#pos:6-6{sha}"))
    assert not oob.found and oob.reason == "line_range_out_of_bounds"
    from agentkit.agent import read_session_view

    msg_view = read_session_view(thread_id=uid, view="messages")
    act_view = read_session_view(thread_id=uid, view="activity")
    assert (msg_view.thread or {})["turn_count"] == (act_view.thread or {})[
        "turn_count"
    ]
    msg_target = next(ev for ev in msg_view.events if ev.text == "TARGET_REPLY")
    act_target = next(ev for ev in act_view.events if ev.text == "TARGET_REPLY")
    assert msg_target.line == act_target.line == 4
