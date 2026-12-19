"""Unit tests for JSONL log codec, torn-tail recovery, folding, and ThreadLog."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from agentkit.chat import Core, DeliveryUnknown, MockAdapter, PartialDelivery
from agentkit.chat._log import (
    append_record,
    encode_add,
    encode_delete,
    encode_edit,
    encode_record,
    read_log,
)
from agentkit.chat._store import ThreadStore
from agentkit.chat._types import (
    ListedThread,
    LogEntry,
    Message,
    Subscription,
    Thread,
    ThreadLog,
    ThreadPage,
)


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
    assert empty.ids == ()
    assert empty.last_id is None
    assert empty.pos(None) is None
    assert empty.pos("m-1") is None
    assert empty.after(None) == []
    assert empty.after("") == []
    assert empty.last_by("sess-1") is None
    with pytest.raises(ValueError, match="Unknown message id"):
        empty.after("m-1")
    with pytest.raises(ValueError, match="Unknown message id"):
        empty.before("m-1", 5)
    with pytest.raises(ValueError, match="Unknown message id"):
        empty.through("m-1", 5)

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
    assert log.ids == ("m-1", "m-2", "m-3", "m-4", "m-5")
    assert log.last_id == "m-4"
    assert [log.pos(mid) for mid in ("m-1", "m-2", "m-3", "m-4", "m-5")] == [
        0,
        1,
        2,
        3,
        4,
    ]
    assert log.pos(None) is None
    assert log.pos("missing") is None
    assert log.last_by("sess-1") == "m-5"
    assert log.last_by("sess-2") is None

    assert log.after(None) == [m1, m3, m4]
    assert log.after("") == [m1, m3, m4]
    assert log.after("m-1") == [m3, m4]
    assert log.after("m-2") == [m3, m4]
    assert log.after("m-4") == []
    assert log.after("m-5") == []

    assert log.before("m-1", 5) == []
    assert log.before("m-2", 5) == [m1]
    assert log.before("m-4", 1) == [m3]
    assert log.before("m-4", 5) == [m1, m3]
    assert log.before("m-5", 2) == [m3, m4]
    assert log.before("m-5", 0) == []

    assert log.through("m-1", 5) == [m1]
    assert log.through("m-2", 5) == [m1]
    assert log.through("m-4", 2) == [m3, m4]
    assert log.through("m-5", 2) == [m3, m4]
    assert log.through("m-5", 0) == []

    all_deleted = ThreadLog((LogEntry(m1, deleted=True),))
    assert all_deleted.live == []
    assert all_deleted.last_id is None
    assert all_deleted.pos("m-1") == 0
    assert all_deleted.after("m-1") == []

    for bad_limit in (-1, True, False, cast(Any, "2")):
        with pytest.raises(ValueError, match="non-negative integer"):
            log.before("m-4", bad_limit)
        with pytest.raises(ValueError, match="non-negative integer"):
            log.through("m-4", bad_limit)


def test_partial_delivery_and_list_contract_types() -> None:
    root = OSError("network dropped")
    err = PartialDelivery("100,101", root)
    assert isinstance(err, RuntimeError)
    assert err.ext_id == "100,101"
    assert err.cause is root
    assert "100,101" in str(err)

    empty_err = PartialDelivery("", root)
    assert empty_err.ext_id == ""

    with pytest.raises(TypeError, match="ext_id"):
        PartialDelivery(cast(Any, 123), root)
    with pytest.raises(TypeError, match="cause"):
        PartialDelivery("1", cast(Any, "not-an-exception"))

    unknown = DeliveryUnknown(root, visible_ext_id="100,101")
    assert isinstance(unknown, RuntimeError)
    assert not isinstance(unknown, PartialDelivery)
    assert unknown.cause is root
    assert unknown.visible_ext_id == "100,101"
    assert "100,101" in str(unknown)

    unknown_none = DeliveryUnknown(root)
    assert unknown_none.visible_ext_id is None
    with pytest.raises(TypeError, match="cause"):
        DeliveryUnknown(cast(Any, "not-an-exception"))
    with pytest.raises(TypeError, match="visible_ext_id"):
        DeliveryUnknown(root, visible_ext_id=cast(Any, 123))

    thread = Thread(id="t-1", key="k-1", title="Topic")
    assert thread.adoption_floor is None
    adopted = Thread(id="t-2", key="k-2", title="Adopted", adoption_floor=42)
    assert adopted.adoption_floor == 42
    assert Subscription("t-1", "s-1").sub_gen == 0
    assert Subscription("t-1", "s-1", "m-1", sub_gen=3).sub_gen == 3

    row = ListedThread(
        channel_id="discord-1",
        channel_label="#general",
        id="t-1",
        key="k-1",
        status="open",
        title="Audit",
        active_at=1700000000.0,
    )
    assert row.busy is False
    page = ThreadPage(threads=(row,))
    assert page.complete is True
    capped = ThreadPage(threads=[row], complete=False)
    assert list(capped.threads) == [row]
    assert capped.complete is False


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
    assert log.live[0].text == m1.text
    assert log.live[0].reply_hint == "reply via agentkit-chat"
    assert log.live[1].text == "v3"
    assert log.live[1].files == ("a.txt", "b.png")
    assert log.pos("m-3") == 2
    assert log.last_id == "m-2"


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
        handle.write(encode_record({"op": "add", "id": "m-torn"})[:-5].encode("utf-8"))

    store_log = store.log("p1", "t1")
    assert [m.id for m in store_log.live] == [m1.id, m3.id]
    assert store_log.pos(m2.id) == 1
    assert [m.id for m in store_log.after(m2.id)] == [m3.id]
    assert [m.id for m in store_log.before(m2.id, 5)] == [m1.id]
    assert [m.id for m in store_log.through(m2.id, 5)] == [m1.id]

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
