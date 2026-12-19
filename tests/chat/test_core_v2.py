"""Tests for Wave 1 Core composition, B0 commits, DeliveryUnknown, locks, and titles."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, cast

import pytest

from agentkit.chat import Core, DeliveryUnknown, MockAdapter, PartialDelivery, Thread
from agentkit.chat._core_outbox import (
    LogAppend,
    LogDelete,
    LogEdit,
    OutboxKind,
    outcome_op,
)
from agentkit.chat._store import ThreadStore
from agentkit.chat.testing import RecordingAdapter


def test_core_uses_composition_without_inheritance_or_getattr() -> None:
    assert Core.__bases__ == (object,)
    assert not hasattr(Core, "__getattr__")


def test_store_adoption_floor_round_trip_and_validation(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    store.save("p1", Thread("t1", "k1", "T", adoption_floor=0))
    store.save("p1", Thread("t2", "k2", "T", adoption_floor=987654321012345))
    store.save("p1", Thread("t3", "k3", "T"))

    def raw(tid: str) -> dict[str, Any]:
        return json.loads(
            (tmp_path / "p1" / "threads" / f"{tid}.json").read_text(encoding="utf-8")
        )

    assert raw("t1")["adoption_floor"] == 0
    assert raw("t2")["adoption_floor"] == 987654321012345
    assert "adoption_floor" not in raw("t3")

    t1, t2, t3 = store.load("p1", "t1"), store.load("p1", "t2"), store.load("p1", "t3")
    assert t1 is not None and t1.adoption_floor == 0
    assert t2 is not None and t2.adoption_floor == 987654321012345
    assert t3 is not None and t3.adoption_floor is None

    for bad in (True, -1, 1.5, "42"):
        with pytest.raises((TypeError, ValueError)):
            store.save("p1", Thread("tbad", "kb", "T", adoption_floor=cast(Any, bad)))
        assert not (tmp_path / "p1" / "threads" / "tbad.json").exists()

        path = tmp_path / "p1" / "threads" / "tcorrupt.json"
        path.write_text(
            json.dumps(
                {
                    "id": "tcorrupt",
                    "key": "kc",
                    "title": "T",
                    "session_id": "",
                    "status": "open",
                    "adoption_floor": bad,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Malformed thread file"):
            store.load("p1", "tcorrupt")


def test_store_find_by_ext_id_any_includes_tombstoned_entries(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    m1 = store.append_message("p1", "t1", "user", "hi", ext_id="100")
    m2 = store.append_message("p1", "t1", "agent", "chunks", ext_id="200,201")
    store.append_delete("p1", "t1", m2.id)

    assert store.find_by_ext_id("p1", "t1", "200") is None
    assert store.find_by_ext_id("p1", "t1", "201") is None

    e1 = store.find_by_ext_id_any("p1", "t1", "100")
    assert e1 is not None and e1.message == m1 and not e1.deleted
    e2_full = store.find_by_ext_id_any("p1", "t1", "200,201")
    e2_chunk = store.find_by_ext_id_any("p1", "t1", "201")
    assert e2_full is not None and e2_full.message.id == m2.id and e2_full.deleted
    assert e2_chunk is not None and e2_chunk.message.id == m2.id and e2_chunk.deleted
    assert store.find_by_ext_id_any("p1", "t1", "") is None
    assert store.find_by_ext_id_any("p1", "t1", "999") is None


def test_b0_receive_and_open_thread_write_jsonl_before_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observations: list[tuple[str, bool, int]] = []
    real_save = ThreadStore.save

    def spy_save(self: ThreadStore, project: str, thread: Thread) -> None:
        jsonl = tmp_path / project / "threads" / f"{thread.id}.jsonl"
        observations.append(
            (thread.key, jsonl.exists(), len(self.log(project, thread.id).entries))
        )
        real_save(self, project, thread)

    monkeypatch.setattr(ThreadStore, "save", spy_save)

    adapter = RecordingAdapter(next_thread_key="1234567890")
    with Core(data_dir=tmp_path, adapter=adapter) as core:
        t_recv, m_recv, _, is_first = core.receive(
            "p1",
            "k-recv",
            "hello",
            ext_id="555",
            reply_hint="alice: earlier",
            adoption_floor=555,
        )
        assert is_first is True
        assert t_recv.adoption_floor == 555
        assert m_recv.reply_hint == "alice: earlier"

        t_open = core.open_thread("p1", "Opened", "opener body")
        assert t_open.adoption_floor == 1234567890

    assert observations == [("k-recv", True, 1), ("1234567890", True, 0)]

    # Simulated crash before `.json` commit leaves no visible thread.
    def fail_save(self: ThreadStore, project: str, thread: Thread) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(ThreadStore, "save", fail_save)
    with Core(data_dir=tmp_path / "crash", adapter=MockAdapter()) as core:
        with pytest.raises(OSError, match="disk full"):
            core.receive("p1", "k-crash", "hi", ext_id="1")
        assert core.list_threads("p1") == []


def test_b0_receive_deduplicates_live_and_tombstoned_ext_id(tmp_path: Path) -> None:
    adapter = RecordingAdapter()
    with Core(data_dir=tmp_path, adapter=adapter) as core:
        thread, m1, fmt1, first1 = core.receive(
            "p1", "k1", "first", ext_id="u-1", reply_hint="bob: quote"
        )
        assert first1 is True
        assert "reply bob: quote" in fmt1
        assert core.on_close("p1", "k1") is True
        adapter.changes.clear()

        # Duplicate ext_id does not append, reopen, or notify.
        t_dup, m_dup, fmt_dup, first_dup = core.receive(
            "p1", "k1", "first again", ext_id="u-1"
        )
        assert (t_dup.id, m_dup.id, fmt_dup, first_dup) == (
            thread.id,
            m1.id,
            fmt1,
            False,
        )
        assert t_dup.status == "done"
        assert adapter.changes == []
        assert len(core.thread_log("p1", thread.id).entries) == 1

        # Tombstoned ext_id is still deduplicated by receive_by_id.
        ThreadStore(tmp_path).append_delete("p1", thread.id, m1.id)
        _, m_dead_dup, _, first_dead = core.receive_by_id(
            "p1", thread.id, "re-ingest", ext_id="u-1"
        )
        assert (m_dead_dup.id, first_dead) == (m1.id, False)
        assert len(core.thread_log("p1", thread.id).entries) == 1

        # Empty ext_id still appends normally and reopens done thread.
        t_new, m2, _, _ = core.receive("p1", "k1", "second")
        assert t_new.status == "open"
        assert m2.id != m1.id


@pytest.mark.parametrize(
    ("kind", "old_ext", "res_ext", "err", "expected"),
    [
        ("post", "", "10", None, LogAppend("10")),
        ("post", "", None, PartialDelivery("", RuntimeError("x")), None),
        ("post", "", None, PartialDelivery("10", RuntimeError("x")), LogAppend("10")),
        ("post", "", None, DeliveryUnknown(TimeoutError(), None), None),
        ("post", "", None, DeliveryUnknown(TimeoutError(), ""), None),
        ("post", "", None, DeliveryUnknown(TimeoutError(), "10"), LogAppend("10")),
        ("post", "", None, RuntimeError("plain"), None),
        ("edit", "10", None, None, LogEdit("new", None)),
        ("edit", "10", "10", None, LogEdit("new", None)),
        ("edit", "10", "11", None, LogEdit("new", "11")),
        ("edit", "10,11", None, PartialDelivery("", RuntimeError("x")), LogDelete()),
        (
            "edit",
            "10,11",
            None,
            PartialDelivery("10", RuntimeError("x")),
            LogEdit("old", "10"),
        ),
        ("edit", "10,11", None, PartialDelivery("10,11", RuntimeError("x")), None),
        ("edit", "10,11", None, DeliveryUnknown(TimeoutError(), None), None),
        ("edit", "10,11", None, DeliveryUnknown(TimeoutError(), ""), None),
        ("edit", "10,11", None, DeliveryUnknown(TimeoutError(), "10,11"), None),
        (
            "edit",
            "10,11",
            None,
            DeliveryUnknown(TimeoutError(), "10,11,12"),
            LogEdit("old", "10,11,12"),
        ),
        ("delete", "10,11", None, None, LogDelete()),
        ("delete", "10,11", None, PartialDelivery("", RuntimeError("x")), LogDelete()),
        (
            "delete",
            "10,11",
            None,
            PartialDelivery("11", RuntimeError("x")),
            LogEdit("old", "11"),
        ),
        ("delete", "10,11", None, PartialDelivery("10,11", RuntimeError("x")), None),
        ("delete", "10,11", None, DeliveryUnknown(TimeoutError(), None), None),
        ("delete", "10,11", None, DeliveryUnknown(TimeoutError(), ""), None),
        ("delete", "10,11", None, DeliveryUnknown(TimeoutError(), "10,11"), None),
        (
            "delete",
            "10,11",
            None,
            DeliveryUnknown(TimeoutError(), "11"),
            LogEdit("old", "11"),
        ),
    ],
)
def test_outcome_op_exhaustive_matrix(
    kind: OutboxKind,
    old_ext: str,
    res_ext: str | None,
    err: BaseException | None,
    expected: object,
) -> None:
    assert (
        outcome_op(
            kind,
            old_ext_id=old_ext,
            existing_text="old",
            new_text="new",
            result_ext_id=res_ext,
            error=err,
        )
        == expected
    )


def test_core_delivery_unknown_never_tombstones_or_false_appends(
    tmp_path: Path,
) -> None:
    class _UncertainAdapter:
        def __init__(self) -> None:
            self.send_plan: list[str | BaseException] = []
            self.edit_plan: list[str | None | BaseException] = []
            self.delete_plan: list[BaseException | None] = []
            self.changes: list[tuple[str, str]] = []

        def send(self, project: str, key: str, text: str) -> str:
            _ = (project, key, text)
            item = self.send_plan.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

        def edit(self, project: str, key: str, msg_id: str, text: str) -> str | None:
            _ = (project, key, msg_id, text)
            item = self.edit_plan.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

        def delete(self, project: str, key: str, msg_id: str) -> None:
            _ = (project, key, msg_id)
            item = self.delete_plan.pop(0)
            if isinstance(item, BaseException):
                raise item

        def on_change(self, project: str, key: str) -> None:
            self.changes.append((project, key))

    adapter = _UncertainAdapter()
    timeout = TimeoutError("rpc timed out")
    with Core(data_dir=tmp_path, adapter=adapter) as core:
        core.receive("p1", "k1", "hi", ext_id="u1")
        adapter.changes.clear()

        # post + DeliveryUnknown(None) leaves Core untouched.
        adapter.send_plan.append(DeliveryUnknown(timeout, visible_ext_id=None))
        with pytest.raises(DeliveryUnknown):
            core.post("p1", "k1", "uncertain-none")
        assert len(core.list_message_records("p1", "k1")) == 1
        assert adapter.changes == []

        # post + DeliveryUnknown("100") records known chunk ID and re-raises.
        adapter.send_plan.append(DeliveryUnknown(timeout, visible_ext_id="100"))
        with pytest.raises(DeliveryUnknown):
            core.post("p1", "k1", "uncertain-partial")
        recs = core.list_message_records("p1", "k1")
        assert len(recs) == 2 and recs[1][1] == "100"
        assert adapter.changes == [("p1", "k1")]
        msg_id = recs[1][0].id
        adapter.changes.clear()

        # edit + DeliveryUnknown(None or "") never tombstones.
        for vis in (None, ""):
            adapter.edit_plan.append(DeliveryUnknown(timeout, visible_ext_id=vis))
            with pytest.raises(DeliveryUnknown):
                core.edit("p1", "k1", msg_id, "edited")
        assert core.list_message_records("p1", "k1")[1][0].text == "uncertain-partial"
        assert core.list_message_records("p1", "k1")[1][1] == "100"
        assert adapter.changes == []

        # edit + DeliveryUnknown("100,101") updates known chunk IDs, keeps existing text.
        adapter.edit_plan.append(DeliveryUnknown(timeout, visible_ext_id="100,101"))
        with pytest.raises(DeliveryUnknown):
            core.edit("p1", "k1", msg_id, "grown")
        recs = core.list_message_records("p1", "k1")
        assert (recs[1][0].text, recs[1][1]) == ("uncertain-partial", "100,101")
        assert adapter.changes == [("p1", "k1")]
        adapter.changes.clear()

        # delete + DeliveryUnknown(None or "") never tombstones.
        for vis in (None, ""):
            adapter.delete_plan.append(DeliveryUnknown(timeout, visible_ext_id=vis))
            with pytest.raises(DeliveryUnknown):
                core.delete("p1", "k1", msg_id)
        assert len(core.list_message_records("p1", "k1")) == 2
        assert adapter.changes == []

        # delete + DeliveryUnknown("101") keeps message live with surviving ID.
        adapter.delete_plan.append(DeliveryUnknown(timeout, visible_ext_id="101"))
        with pytest.raises(DeliveryUnknown):
            core.delete("p1", "k1", msg_id)
        recs = core.list_message_records("p1", "k1")
        assert len(recs) == 2 and recs[1][1] == "101"
        assert adapter.changes == [("p1", "k1")]


def test_reentrant_thread_lock_open_thread_continuity_and_close_drain(
    tmp_path: Path,
) -> None:
    core_ref: list[Core] = []
    lock_counts: list[tuple[str, int]] = []

    def on_send(_p: str, _k: str, _t: str) -> None:
        lock_counts.append(("send", core_ref[0].io_lock_count))

    adapter = RecordingAdapter(on_send=on_send, next_thread_key="opened-1")
    core = Core(data_dir=tmp_path, adapter=adapter)
    core_ref.append(core)

    with pytest.raises(ValueError, match="non-empty"):
        core.thread_lock("")
    with pytest.raises(TypeError, match="thread_id"):
        core.thread_lock(cast(Any, 123))

    # open_thread holds τ[t] across on_committed -> opener post -> on_created.
    opened = core.open_thread(
        "p1",
        "Topic",
        "opener",
        on_committed=lambda _t: lock_counts.append(("committed", core.io_lock_count)),
        on_created=lambda _t: lock_counts.append(("created", core.io_lock_count)),
    )
    assert lock_counts == [("committed", 1), ("send", 1), ("created", 1)]
    assert core.io_lock_count == 0

    # Re-entrant acquisition on same thread + mutual exclusion across threads + close drain.
    entered = threading.Event()
    release = threading.Event()
    contender_acquired = threading.Event()

    def holder() -> None:
        with core.thread_lock(opened.id), core.thread_lock(opened.id):
            assert core.io_lock_count == 1
            core.post_by_id("p1", opened.id, "nested-post")
            entered.set()
            assert release.wait(timeout=3.0)
            # Nested Core call must still succeed while close() is waiting.
            assert core.list_threads("p1")

    t_hold = threading.Thread(target=holder)
    t_hold.start()
    assert entered.wait(timeout=3.0)

    def contender() -> None:
        try:
            with core.thread_lock(opened.id):
                contender_acquired.set()
        except RuntimeError:
            pass

    t_other = threading.Thread(target=contender)
    t_other.start()
    assert not contender_acquired.wait(timeout=0.05)

    close_done = threading.Event()
    t_close = threading.Thread(target=lambda: (core.close(), close_done.set()))
    t_close.start()
    assert not close_done.wait(timeout=0.08)

    release.set()
    t_hold.join(timeout=3.0)
    t_other.join(timeout=3.0)
    t_close.join(timeout=3.0)
    assert close_done.is_set()
    assert core.io_lock_count == 0

    # ThreadStore.locked() is a non-reentrant threading.Lock.
    store = ThreadStore(tmp_path)
    raw_lock = store.locked()
    assert type(raw_lock) is type(threading.Lock())


def test_adopt_title_and_mark_title_shown_spec_c(tmp_path: Path) -> None:
    adapter = RecordingAdapter()
    with Core(data_dir=tmp_path, adapter=adapter) as core:
        thread, _, _, _ = core.receive("p1", "k1", "hi", title="Starter")
        assert thread.title_auto == 0
        assert core.adopt_title("p1", "missing", "Nope") is False

        adapter.changes.clear()
        adapter.title_changes.clear()
        assert core.adopt_title("p1", "k1", "Starter", shown=("Old",)) is True
        loaded = core.find_thread_by_key("p1", "k1")
        assert loaded is not None
        assert (loaded.title, loaded.title_auto, loaded.title_shown) == (
            "Starter",
            None,
            ("Old", "Starter"),
        )
        assert adapter.changes == [("p1", "k1")]
        assert adapter.title_changes == [("p1", "k1")]

        assert core.adopt_title("p1", "k1", "Human") is True
        loaded = core.find_thread_by_key("p1", "k1")
        assert loaded is not None
        assert (loaded.title, loaded.title_auto, loaded.title_shown) == (
            "Human",
            None,
            ("Human",),
        )

        # mark_title_shown unifies record, unrecord, and confirm.
        assert core.mark_title_shown("p1", "k1", "Next", op="record") is True
        assert core.mark_title_shown("p1", "k1", "Next", op="record") is False
        assert core.mark_title_shown("p1", "k1", "Next", op="unrecord") is True
        assert core.mark_title_shown("p1", "k1", "Human", op="unrecord") is False
        assert core.mark_title_shown("p1", "k1", "Next", op="record") is True
        assert core.mark_title_shown("p1", "k1", "Next", op="confirm") is True
        loaded = core.find_thread_by_key("p1", "k1")
        assert loaded is not None and loaded.title_shown == ("Next",)

        # confirm also shrinks to thread.title even if not yet in title_shown.
        assert core.mark_title_shown("p1", "k1", "Human", op="confirm") is True
        loaded = core.find_thread_by_key("p1", "k1")
        assert loaded is not None and loaded.title_shown == ("Human",)
