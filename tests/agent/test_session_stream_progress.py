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

from agentkit.agent import FileSessionTarget, SessionViewError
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
