"""Unit tests for JSONL log codec, torn-tail recovery, folding, and ThreadLog."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, cast

import pytest

from agentkit.chat import Core, MockAdapter
from agentkit.chat._log import (
    append_record,
    encode_add,
    encode_delete,
    encode_edit,
    read_log,
)
from agentkit.chat._store import ThreadStore
from agentkit.chat._types import (
    LogEntry,
    Message,
    Thread,
    ThreadLog,
)
from agentkit.chat._voice_part import VoicePart


def _msg(
    msg_id: str,
    text: str = "body",
    *,
    role: str = "user",
    ts: str = "2026-12-07T00:00:00Z",
    reply_to: str = "",
    files: tuple[str, ...] = (),
    author_id: str | None = None,
    reply_hint: str | None = None,
) -> Message:
    return Message(
        id=msg_id,
        role=cast(Any, role),
        text=text,
        ts=ts,
        reply_to=reply_to,
        files=files,
        author_id=author_id,
        reply_hint=reply_hint,
    )


def test_thread_log_empty_and_live_deleted_anchor_queries() -> None:
    empty = ThreadLog()
    assert empty.entries == ()
    assert empty.live == []
    assert empty.pos(None) is None
    assert empty.pos("m-1") is None

    m1 = _msg("m-1", "one", role="user")
    m2 = _msg("m-2", "two", role="agent", author_id="sess-1")
    m3 = _msg("m-3", "three", role="user")
    m4 = _msg("m-4", "four", role="agent", author_id="sess-1")
    m5 = _msg("m-5", "five", role="agent", author_id="sess-1")
    log = ThreadLog(
        (
            LogEntry(m1, deleted=False),
            LogEntry(m2, deleted=True),
            LogEntry(m3, deleted=False),
            LogEntry(m4, deleted=False),
            LogEntry(m5, deleted=True),
        )
    )

    assert log.live == [m1, m3, m4]
    assert [log.pos(mid) for mid in ("m-1", "m-2", "m-3", "m-4", "m-5")] == [
        0,
        1,
        2,
        3,
        4,
    ]
    assert log.pos(None) is None
    assert log.pos("missing") is None

    all_deleted = ThreadLog((LogEntry(m1, deleted=True),))
    assert all_deleted.live == []
    assert all_deleted.pos("m-1") == 0


def test_codec_and_folding_add_edit_delete_match_store_schema(tmp_path: Path) -> None:
    log_path = tmp_path / "t1.jsonl"
    assert read_log(log_path) == ThreadLog()

    m1 = _msg(
        "m-1",
        "hi\u2028there\u2029next\x85end",
        role="user",
        reply_hint="reply via agentkit-chat",
    )
    m2 = _msg(
        "m-2",
        "draft",
        role="agent",
        reply_to="m-1",
        files=("a.txt", "b.png"),
        author_id="sess-1",
    )
    m3 = _msg("m-3", "temp", role="agent", author_id="sess-1")

    r1 = encode_add(m1, ext_id="e-1")
    r2 = encode_add(m2, ext_id="e-2")
    r3 = encode_add(m3, ext_id="e-3")
    assert set(r1) == {"op", "id", "role", "text", "ts", "ext_id", "reply_hint"}
    assert r1["reply_hint"] == "reply via agentkit-chat"
    assert r2["reply_to"] == "m-1"
    assert r2["files"] == ["a.txt", "b.png"]
    assert r2["author_id"] == "sess-1"
    assert "reply_hint" not in r2
    assert encode_edit("m-2", "v2") == {"op": "edit", "id": "m-2", "text": "v2"}
    assert encode_edit("m-2", "v3", ext_id="e-2b") == {
        "op": "edit",
        "id": "m-2",
        "text": "v3",
        "ext_id": "e-2b",
    }
    assert encode_delete("m-3") == {"op": "delete", "id": "m-3"}

    for rec in (
        r1,
        r2,
        encode_edit("m-2", "v2"),
        encode_edit("m-2", "v3", ext_id="e-2b"),
        r3,
        encode_delete("m-3"),
    ):
        append_record(log_path, rec)

    log = read_log(log_path)
    assert log.entries == (
        LogEntry(message=m1, deleted=False, ext_id="e-1"),
        LogEntry(
            message=Message(
                id="m-2",
                role="agent",
                text="v3",
                ts=m2.ts,
                reply_to="m-1",
                files=("a.txt", "b.png"),
                author_id="sess-1",
            ),
            deleted=False,
            ext_id="e-2b",
        ),
        LogEntry(message=m3, deleted=True, ext_id="e-3"),
    )
    assert [m.id for m in log.live] == ["m-1", "m-2"]
    assert log.pos("m-3") == 2


def test_torn_tail_read_and_append_recovery(tmp_path: Path) -> None:
    only_torn = tmp_path / "only_torn.jsonl"
    only_torn.write_bytes(b'{"op":"add","id":"m-1","text":"\xe2\x80')
    assert read_log(only_torn) == ThreadLog()

    m1 = _msg("m-1", "first")
    append_record(only_torn, encode_add(m1, ext_id="1"))
    assert read_log(only_torn).live == [m1]

    path = tmp_path / "with_tail.jsonl"
    append_record(path, encode_add(m1, ext_id="1"))
    # Append a torn fragment > 4 KB ending mid-UTF-8 multibyte sequence.
    with path.open("ab") as handle:
        handle.write(b'{"op":"add","id":"m-torn","text":"' + b"x" * 5000 + b"\xe2\x80")

    assert read_log(path).live == [m1]

    m2 = _msg("m-2", "second", role="agent")
    append_record(path, encode_add(m2, ext_id="2"))
    recovered = read_log(path)
    assert recovered.live == [m1, m2]
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 2
    assert json.loads(raw_lines[1])["id"] == "m-2"


@pytest.mark.parametrize(
    "content",
    [
        "\n",
        "not-json\n",
        "[]\n",
        '{"id":"m-1"}\n',
        '{"op":["add"],"id":"m-1"}\n',
        '{"op":"bogus","id":"m-1"}\n',
        '{"op":"add","id":"m-1"}\n',
        '{"op":"add","id":"m-1","role":"user","text":"x","ts":"t","ext_id":"","reply_hint":123}\n',
        '{"op":"add","id":"m-1","role":"system","text":"x","ts":"t","ext_id":""}\n',
        (
            '{"op":"add","id":"m-1","role":"user","text":"a","ts":"t","ext_id":""}\n'
            '{"op":"add","id":"m-1","role":"user","text":"b","ts":"t","ext_id":""}\n'
        ),
        '{"op":"edit","id":"m-1","text":"x"}\n',
        (
            '{"op":"add","id":"m-1","role":"agent","text":"a","ts":"t","ext_id":""}\n'
            '{"op":"edit","id":"m-1","text":"b","extra":1}\n'
        ),
        (
            '{"op":"add","id":"m-1","role":"agent","text":"a","ts":"t","ext_id":""}\n'
            '{"op":"delete","id":"m-1"}\n'
            '{"op":"edit","id":"m-1","text":"late"}\n'
        ),
        '{"op":"delete","id":"m-1"}\n',
        (
            '{"op":"add","id":"m-1","role":"agent","text":"a","ts":"t","ext_id":""}\n'
            '{"op":"delete","id":"m-1","extra":1}\n'
        ),
        (
            '{"op":"add","id":"m-1","role":"agent","text":"a","ts":"t","ext_id":""}\n'
            '{"op":"delete","id":"m-1"}\n'
            '{"op":"delete","id":"m-1"}\n'
        ),
        # Mid-file corruption (terminated line) must still fail, never silently drop.
        (
            '{"op":"add","id":"m-1","role":"user","text":"a","ts":"t","ext_id":""}\n'
            "corrupt-mid-line\n"
            '{"op":"add","id":"m-2","role":"user","text":"b","ts":"t","ext_id":""}\n'
        ),
    ],
)
def test_read_log_rejects_malformed_terminated_records(
    tmp_path: Path, content: str
) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        read_log(path)


def test_store_log_and_core_thread_log_integration(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    store.save("p1", Thread(id="t1", key="k1", title="Topic"))
    m1 = store.append_message("p1", "t1", "user", "hello", ext_id="u-1")
    m2 = store.append_message("p1", "t1", "agent", "draft", ext_id="a-1")
    store.append_edit("p1", "t1", m2.id, "final", ext_id="a-2")
    store.append_delete("p1", "t1", m2.id)
    m3 = store.append_message("p1", "t1", "user", "follow-up", ext_id="u-2")

    # Add a torn tail directly to disk; ThreadStore.log and Core.thread_log tolerate it.
    jsonl_path = tmp_path / "p1" / "threads" / "t1.jsonl"
    with jsonl_path.open("ab") as handle:
        handle.write(b'{"op": "add", "id": "m-to')

    store_log = store.log("p1", "t1")
    assert [m.id for m in store_log.live] == [m1.id, m3.id]
    assert store_log.pos(m2.id) == 1

    core = Core(data_dir=tmp_path, adapter=MockAdapter())
    try:
        core_log = core.thread_log("p1", "t1")
        assert core_log == store_log
        with pytest.raises(RuntimeError, match="Thread missing"):
            core.thread_log("p1", "missing")
    finally:
        core.close()

    with pytest.raises(RuntimeError, match="Core is closed"):
        core.thread_log("p1", "t1")


@pytest.mark.parametrize("role", ["preliminary", "final"])
def test_voice_part_survives_a_restart(
    tmp_path: Path, role: Literal["preliminary", "final"]
) -> None:
    store, part = ThreadStore(tmp_path), VoicePart("u-a", role)
    store.append_message("p1", "t1", "user", "plain")
    store.append_message("p1", "t1", "user", "clip", voice_part=part)
    messages = ThreadStore(tmp_path).list_messages("p1", "t1")
    assert [message.voice_part for message in messages] == [None, part]
    with pytest.raises(TypeError, match="voice_part must be a VoicePart"):
        store.append_message("p1", "t1", "user", "x", voice_part=cast(Any, role))


@pytest.mark.parametrize(
    "voice_part",
    [
        "null",
        '{"utterance_id":"u-a"}',
        '{"utterance_id":"u a","role":"final"}',
        '{"utterance_id":1,"role":"final"}',
        '{"utterance_id":"u-a","role":"other"}',
    ],
)
def test_read_log_rejects_a_malformed_voice_part(
    tmp_path: Path, voice_part: str
) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(
        '{"op":"add","id":"m-1","role":"user","text":"a","ts":"t","ext_id":"",'
        f'"voice_part":{voice_part}}}\n'
    )
    with pytest.raises(ValueError, match="Malformed add record"):
        read_log(path)
