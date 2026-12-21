from __future__ import annotations

import json
import os
import tracemalloc
from pathlib import Path
from typing import Any

import pytest

from agentkit._stream_limits import (
    DEFAULT_MAX_LINE_BYTES,
    DEFAULT_TAIL_MAX_BYTES,
    STREAM_CHUNK_BYTES,
)
from agentkit.agent import (
    DEFAULT_TAIL_MAX_ITEMS,
    ConfigError,
    FileSessionCursor,
    FileSessionTarget,
    SessionViewError,
    T3SessionCursor,
    T3SessionTarget,
    resolve_hook_batch_target,
    resolve_hook_session_target,
)
from agentkit.agent import _session_stream_file as stream_file
from agentkit.agent._proc import ProcOutcome
from agentkit.helper import _transcript as helper_transcript


def _jsonl(records: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(rec) + "\n" for rec in records)


def _t3_item(
    pos: int, kind: str, text: str, *, finalized: bool = True
) -> dict[str, Any]:
    return {
        "position": pos,
        "itemId": f"i{pos}",
        "kind": kind,
        "text": text,
        "status": "completed",
        "finalized": finalized,
    }


def test_shared_stream_tail_constants_single_source() -> None:
    assert helper_transcript.CHUNK_BYTES == STREAM_CHUNK_BYTES
    assert helper_transcript.TAIL_MAX_BYTES == DEFAULT_TAIL_MAX_BYTES
    assert helper_transcript.TAIL_MAX_LINES == DEFAULT_TAIL_MAX_ITEMS
    assert helper_transcript.DEFAULT_MAX_LINE_BYTES == DEFAULT_MAX_LINE_BYTES


def test_resolve_hook_batch_target_pure_and_t3_authoritative(tmp_path: Path) -> None:
    unborn = tmp_path / "unborn.jsonl"
    rotated = tmp_path / "rotated.jsonl"
    file_target = FileSessionTarget.from_input(unborn)
    rotated_target = FileSessionTarget.from_input(rotated)
    t3_target = T3SessionTarget(thread_id="thr-7")

    assert (
        resolve_hook_session_target(
            {"launch": "interactive-cli", "transcript_path": str(unborn)}
        )
        == file_target
    )
    assert (
        resolve_hook_session_target(
            {"launch": "t3-thread"}, fallback_target=file_target
        )
        is None
    )
    assert (
        resolve_hook_session_target({"launch": "t3-thread"}, fallback_target=t3_target)
        == t3_target
    )
    assert (
        resolve_hook_batch_target(
            [
                {"launch": "interactive-cli", "transcript_path": str(unborn)},
                {"launch": "t3-thread"},
            ],
            fallback_target=rotated_target,
        )
        is None
    )
    assert (
        resolve_hook_batch_target(
            [
                {"launch": "t3-thread", "t3_thread_id": "thr-7"},
                {"launch": "t3-thread"},
            ]
        )
        == t3_target
    )
    assert (
        resolve_hook_batch_target(
            [
                {"launch": "interactive-cli", "transcript_path": str(unborn)},
                {"launch": "interactive-cli"},
            ]
        )
        == file_target
    )
    assert (
        resolve_hook_batch_target(
            [
                {"launch": "interactive-cli", "transcript_path": str(unborn)},
                {"launch": "interactive-cli"},
            ],
            fallback_target=rotated_target,
        )
        == rotated_target
    )
    assert (
        resolve_hook_batch_target(
            [
                {"launch": "interactive-cli", "transcript_path": str(unborn)},
                {"launch": "interactive-cli", "transcript_path": "bad\x00path"},
            ],
            fallback_target=rotated_target,
        )
        is None
    )
    assert (
        resolve_hook_batch_target(
            [
                {"launch": "t3-thread", "t3_thread_id": "thr-7"},
                {"launch": "t3-thread", "inbox_target": "agentkit:t3:v1:corrupt"},
            ],
            fallback_target=t3_target,
        )
        is None
    )
    assert (
        resolve_hook_batch_target(
            [
                {"launch": "t3-thread"},
                {"launch": "interactive-cli", "transcript_path": str(unborn)},
            ],
            fallback_target=rotated_target,
        )
        is None
    )
    assert (
        resolve_hook_batch_target(
            [
                {"launch": ["malformed"], "transcript_path": str(unborn)},
                {"launch": "interactive-cli"},
            ]
        )
        == file_target
    )


def test_file_read_tail_incremental_pending_reanchor_and_work_limit(
    tmp_path: Path,
) -> None:
    tr = tmp_path / "session.jsonl"
    tr.write_text(
        _jsonl(
            [
                {"role": "user", "content": "one"},
                {"role": "assistant", "content": "two"},
            ]
        ),
        encoding="utf-8",
    )
    tgt = FileSessionTarget.from_input(tr)

    t1 = tgt.read_tail()
    assert (t1.continued, t1.has_pending, t1.has_more) == (False, False, False)
    assert [ev.text for ev in t1.events] == ["one", "two"]
    assert [ev.line for ev in t1.events] == [1, 2]
    assert t1.work_tokens > 0 and tgt.is_quiet(t1.quiet_stamp)
    full = tgt.read()
    assert full is not None and t1.end_cursor == full.end_cursor

    with tr.open("a", encoding="utf-8") as fh:
        fh.write('{"role":"user","content":"in-flight')
    t2 = tgt.read_tail(cursor=t1.end_cursor)
    assert (t2.continued, t2.has_pending, t2.has_more) == (True, True, False)
    assert t2.events == () and t2.end_cursor == t1.end_cursor and t2.quiet_stamp == ()

    with tr.open("a", encoding="utf-8") as fh:
        fh.write(' done"}\n')
    t3 = tgt.read_tail(cursor=t2.end_cursor)
    assert (t3.continued, t3.has_pending, t3.has_more) == (True, False, False)
    assert [ev.text for ev in t3.events] == ["in-flight done"]
    assert [ev.line for ev in t3.events] == [3]

    with tr.open("a", encoding="utf-8") as fh:
        fh.write(
            _jsonl(
                [
                    {
                        "type": "user",
                        "isMeta": True,
                        "message": {"content": "x" * 2000},
                    },
                    {
                        "type": "user",
                        "message": {
                            "content": [{"type": "tool_result", "content": "a" * 400}]
                        },
                    },
                    {"role": "assistant", "content": "after work"},
                ]
            )
        )
    w1 = tgt.read_tail(cursor=t3.end_cursor, work_limit=100)
    assert (w1.continued, w1.work_tokens, w1.events) == (True, 100, ())
    assert (w1.has_pending, w1.has_more, w1.quiet_stamp) == (False, True, ())

    w2 = tgt.read_tail(cursor=w1.end_cursor, work_limit=100)
    assert (w2.continued, w2.has_more) == (True, False)
    assert [ev.text for ev in w2.events] == ["after work"] and tgt.is_quiet(
        w2.quiet_stamp
    )

    tr.write_text(_jsonl([{"role": "user", "content": "replaced"}]), encoding="utf-8")
    reanchored = tgt.read_tail(cursor=w2.end_cursor)
    assert reanchored.continued is False
    assert [ev.text for ev in reanchored.events] == ["replaced"]


def test_file_read_tail_oversized_line_rolling_cap_and_validation(
    tmp_path: Path,
) -> None:
    tr = tmp_path / "big.jsonl"
    oversized = json.dumps(
        {"role": "user", "content": "z" * (DEFAULT_MAX_LINE_BYTES + 100)}
    )
    tr.write_text(
        _jsonl([{"role": "user", "content": f"m{i}"} for i in range(6)])
        + oversized
        + "\n"
        + _jsonl([{"role": "assistant", "content": "after-big"}]),
        encoding="utf-8",
    )
    tgt = FileSessionTarget.from_input(tr)

    tracemalloc.start()
    t1 = tgt.read_tail(max_items=3)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 4 * 1024 * 1024
    assert [ev.text for ev in t1.events] == ["m4", "m5", "after-big"]

    with tr.open("a", encoding="utf-8") as fh:
        fh.write(_jsonl([{"role": "user", "content": "next"}]))
    t2 = tgt.read_tail(cursor=t1.end_cursor)
    assert t2.continued is True and [ev.text for ev in t2.events] == ["next"]

    with tr.open("a", encoding="utf-8") as fh:
        fh.write(oversized)
    t3 = tgt.read_tail(cursor=t2.end_cursor)
    assert (t3.continued, t3.has_pending, t3.end_cursor) == (True, True, t2.end_cursor)
    with tr.open("a", encoding="utf-8") as fh:
        fh.write("\n" + _jsonl([{"role": "user", "content": "after-partial-big"}]))
    t4 = tgt.read_tail(cursor=t3.end_cursor)
    assert t4.continued is True and t4.has_pending is False
    assert [ev.text for ev in t4.events] == ["after-partial-big"]

    with pytest.raises(ConfigError, match="file cursor"):
        tgt.read_tail(cursor=T3SessionCursor(position=0))
    with pytest.raises(ConfigError, match="work_limit"):
        tgt.read_tail(work_limit=0)
    with pytest.raises(ConfigError, match="max_items"):
        tgt.read_tail(max_items=0)

    sym = tmp_path / "sym.jsonl"
    sym.symlink_to(tr)
    with pytest.raises(SessionViewError):
        FileSessionTarget(path=str(sym)).read_tail()


def test_file_read_tail_resumes_agy_call_id_and_rejects_mid_read_rewrite_quiet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agy = tmp_path / "transcript_full.jsonl"
    agy.write_text(
        _jsonl(
            [
                {
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [
                        {"id": "build-1", "name": "Bash", "args": {"cmd": "x"}}
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    tgt = FileSessionTarget.from_input(agy)
    t1 = tgt.read_tail()
    assert [ev.call_id for ev in t1.events] == ["build-1"]

    with agy.open("a", encoding="utf-8") as fh:
        fh.write(
            _jsonl([{"type": "GENERIC", "status": "ERROR", "output": "failed boom"}])
        )
    t2 = tgt.read_tail(cursor=t1.end_cursor)
    assert t2.continued is True
    assert [(ev.kind, ev.call_id) for ev in t2.events] == [("tool_result", "build-1")]

    race_file = tmp_path / "race.jsonl"
    race_file.write_text(
        _jsonl([{"role": "user", "content": "old text"}]), encoding="utf-8"
    )
    race_tgt = FileSessionTarget.from_input(race_file)
    orig_decode = stream_file.decode_json_line
    mutated = False

    def _mutate_mid_read(*args: Any, **kwargs: Any) -> Any:
        nonlocal mutated
        if not mutated:
            mutated = True
            race_file.write_text(
                _jsonl([{"role": "user", "content": "new text"}]), encoding="utf-8"
            )
            st = race_file.stat()
            os.utime(race_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        return orig_decode(*args, **kwargs)

    monkeypatch.setattr(stream_file, "decode_json_line", _mutate_mid_read)
    raced = race_tgt.read_tail()
    assert raced.quiet_stamp == () and not race_tgt.is_quiet(raced.quiet_stamp)


def test_t3_read_tail_pagination_pending_work_limit_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    items_state = [
        _t3_item(0, "user", "u0"),
        _t3_item(1, "assistant", "a1"),
        _t3_item(2, "user", "pending voice", finalized=False),
        _t3_item(3, "assistant", "a3"),
    ]

    def fake_run(cmd: list[str], **_kw: Any) -> ProcOutcome:
        calls.append(cmd)
        after_pos = int(cmd[cmd.index("--after-position") + 1])
        limit = int(cmd[cmd.index("--limit") + 1]) if "--limit" in cmd else None
        filtered = [it for it in items_state if it["position"] > after_pos]
        page = filtered[:limit] if limit is not None else filtered
        has_more = limit is not None and len(filtered) > limit
        payload = {"thread": {"threadId": "thr-1"}, "items": page, "hasMore": has_more}
        return ProcOutcome(0, json.dumps(payload).encode("utf-8"), b"", False, False)

    monkeypatch.setattr("agentkit.agent._view.run_process", fake_run)
    tgt = T3SessionTarget(thread_id="thr-1", base_dir=str(tmp_path))

    t1 = tgt.read_tail(max_items=2)
    assert (t1.continued, t1.has_pending, t1.has_more) == (False, True, False)
    assert t1.end_cursor == T3SessionCursor(position=1)
    assert [ev.text for ev in t1.events] == ["u0", "a1"] and t1.quiet_stamp == ()
    assert any("--limit" in cmd for cmd in calls)

    items_state[2] = _t3_item(2, "user", "transcribed " + ("w" * 400))
    t2 = tgt.read_tail(cursor=t1.end_cursor, work_limit=100, max_items=2)
    assert (t2.continued, t2.has_pending, t2.has_more) == (True, False, True)
    assert t2.end_cursor == T3SessionCursor(position=2) and t2.quiet_stamp == ()
    assert [ev.text for ev in t2.events] == [items_state[2]["text"]]

    t3 = tgt.read_tail(cursor=t2.end_cursor, work_limit=100, max_items=2)
    assert (t3.continued, t3.has_pending, t3.has_more) == (True, False, False)
    assert t3.end_cursor == T3SessionCursor(position=3) and t3.quiet_stamp == (3,)
    assert [ev.text for ev in t3.events] == ["a3"]

    full_tail = tgt.read_tail(max_items=2)
    assert [ev.text for ev in full_tail.events] == [items_state[2]["text"], "a3"]
    assert full_tail.end_cursor == T3SessionCursor(position=3)

    with pytest.raises(ConfigError, match="t3 cursor"):
        tgt.read_tail(cursor=FileSessionCursor(byte_offset=1))
    with pytest.raises(ConfigError, match="work_limit"):
        tgt.read_tail(work_limit=False)
    with pytest.raises(ConfigError, match="max_items"):
        tgt.read_tail(max_items=-1)

    for bad_payload, msg in (
        ({"thread": {"threadId": "thr-1"}, "items": []}, "hasMore"),
        (
            {"thread": {"threadId": "thr-1"}, "items": [], "hasMore": True},
            "empty items",
        ),
        (
            {
                "thread": {"threadId": "thr-1"},
                "items": [_t3_item(0, "user", "stale")],
                "hasMore": False,
            },
            "non-advancing",
        ),
    ):
        monkeypatch.setattr(
            "agentkit.agent._view.run_process",
            lambda _cmd, payload=bad_payload, **_kw: ProcOutcome(
                0, json.dumps(payload).encode("utf-8"), b"", False, False
            ),
        )
        with pytest.raises(SessionViewError, match=msg):
            tgt.read_tail(cursor=T3SessionCursor(position=0))
