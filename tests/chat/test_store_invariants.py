"""Regression tests for Store, SubscriptionStore, and AutoTitle invariants I8 and I11."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentkit.chat import Core, MockAdapter, Thread
from agentkit.chat._fsio import fsync_dir
from agentkit.chat._router_store import RouterStore, Row
from agentkit.chat._store import ThreadStore
from agentkit.chat.autotitle import AutoTitleWatcher, SetTitle


def test_i8_store_recovers_torn_tail_and_subscriptions_fsync_dir_and_thread_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ThreadStore(tmp_path)
    store.save("p1", Thread("t1", "k1", "Topic"))
    m1 = store.append_message("p1", "t1", "user", "hello", ext_id="e1")
    m2 = store.append_message("p1", "t1", "agent", "reply", ext_id="e2")
    jsonl = tmp_path / "p1" / "threads" / "t1.jsonl"
    with jsonl.open("ab") as handle:
        handle.write(b'{"op":"add","id":"m-torn","text":"cut\xe2\x80')

    assert [m.id for m in store.list_messages("p1", "t1")] == [m1.id, m2.id]
    assert len(store.list_message_records("p1", "t1")) == 2
    assert store.get_message_with_ext_id("p1", "t1", m2.id) == (m2, "e2")
    assert store.find_by_ext_id("p1", "t1", "e1") == m1
    assert store.has_user_messages("p1", "t1") is True
    assert [m.id for m in store.list_messages_after("p1", "t1", m1.id)] == [m2.id]

    # Appending truncates the torn tail before writing.
    store.append_edit("p1", "t1", m2.id, "edited")
    m3 = store.append_message("p1", "t1", "user", "next")
    assert [m.text for m in store.list_messages("p1", "t1")] == [
        "hello",
        "edited",
        "next",
    ]
    store.append_delete("p1", "t1", m2.id)

    # RouterStore uses atomic_write_text (calling fsync_dir) and persists v2 rows.
    fsynced: list[Path] = []

    def spy_fsync_dir(path: str | Path) -> None:
        fsynced.append(Path(path))
        fsync_dir(path)

    monkeypatch.setattr("agentkit._slots.fsync_dir", spy_fsync_dir)
    rstore = RouterStore(tmp_path)
    row = Row("t1", "s1", 2, False, "s1", 1)
    rstore.save((row,), 2)
    assert tmp_path / "router" in fsynced
    assert rstore.load_v2() == ((row,), 2)
    assert store.log("p1", "t1").entries[row.cur].message.id == m3.id


def test_i8_autotitle_reads_exclusively_through_gated_core(tmp_path: Path) -> None:
    core = Core(data_dir=tmp_path, adapter=MockAdapter())
    core.receive("p1", "k1", "hi")
    core.post("p1", "k1", "answer")
    watcher = AutoTitleWatcher(
        core,
        generate=lambda _t, _m, _i: SetTitle("Titled"),
        quiet_seconds=0,
        start=False,
    )
    assert watcher.poll_once() == 1
    found = core.find_thread_by_key("p1", "k1")
    assert found is not None and found.title == "Titled"

    core.close()
    with pytest.raises(RuntimeError, match="Core is closed"):
        watcher.poll_once()
    watcher.close()


def test_i11_autotitle_prunes_bad_files_after_removal(tmp_path: Path) -> None:
    errors: list[str] = []
    now = [0.0]
    with Core(data_dir=tmp_path, adapter=MockAdapter()) as core:
        watcher = AutoTitleWatcher(
            core,
            generate=lambda _t, _m, _i: SetTitle("Titled"),
            quiet_seconds=0,
            clock=lambda: now[0],
            on_error=lambda ctx, exc: errors.append(f"{ctx}: {exc}"),
            start=False,
        )
        core.receive("p1", "k1", "hi")
        bad_path = tmp_path / "p1" / "threads" / "corrupt.json"
        bad_path.write_text("{", encoding="utf-8")

        watcher.poll_once()
        watcher.poll_once()
        assert sum("corrupt" in err for err in errors) == 1

        # Removing and polling prunes corrupt from _bad_files; recreating reports again.
        bad_path.unlink()
        watcher.poll_once()
        bad_path.write_text("{", encoding="utf-8")
        watcher.poll_once()
        assert sum("corrupt" in err for err in errors) == 2
        watcher.close()


def test_i11_metacache_rescans_same_tick_dir_unlink_and_recreate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ThreadStore(tmp_path)
    store.save("p1", Thread("t1", "k1", "Base"))
    threads_dir = tmp_path / "p1" / "threads"
    bad = threads_dir / "corrupt.json"
    peer = threads_dir / "t2.json"
    peer_body = json.dumps(
        {"id": "t2", "key": "k2", "title": "Peer", "session_id": "", "status": "open"}
    )
    real_stat = os.stat
    base_st = real_stat(threads_dir)
    tick_ns = 1_700_000_000_000_000_000
    frozen = SimpleNamespace(
        st_mode=base_st.st_mode,
        st_dev=base_st.st_dev,
        st_ino=base_st.st_ino,
        st_size=base_st.st_size,
        st_mtime_ns=tick_ns,
        st_ctime_ns=tick_ns,
    )

    def same_tick_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
        if not args and not kwargs and Path(path) == threads_dir:
            return frozen
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", same_tick_stat)
    if hasattr(time, "clock_gettime_ns"):
        monkeypatch.setattr(time, "clock_gettime_ns", lambda _cid: tick_ns)
    monkeypatch.setattr(time, "time_ns", lambda: tick_ns)
    bad.write_text("{", encoding="utf-8")
    assert isinstance(dict(store.scan("p1")).get("corrupt"), Exception)
    bad.unlink()
    assert "corrupt" not in dict(store.scan("p1"))
    bad.write_text("{", encoding="utf-8")
    assert isinstance(dict(store.scan("p1")).get("corrupt"), Exception)
    bad.unlink()
    peer.write_text(peer_body, encoding="utf-8")
    found = store.find_by_key("p1", "k2")
    assert found is not None and found.id == "t2"
    exact = store.load_exact("p1", "t2")
    assert exact is not None and exact.key == "k2"
    peer.unlink()
    assert store.find_by_key("p1", "k2") is None
    assert store.load_exact("p1", "t2") is None


def test_i11_core_io_locks_stay_empty_after_many_threads_and_serialize_same_thread(
    tmp_path: Path,
) -> None:
    in_send = threading.Event()
    release_send = threading.Event()
    order: list[str] = []

    class _BlockingAdapter(MockAdapter):
        def send(self, project: str, key: str, text: str) -> str:
            if text == "first":
                order.append("enter-first")
                in_send.set()
                assert release_send.wait(timeout=3.0)
                order.append("exit-first")
            else:
                order.append(f"send-{text}")
            return super().send(project, key, text)

    with Core(data_dir=tmp_path, adapter=_BlockingAdapter()) as core:
        for i in range(40):
            core.receive("p1", f"k-{i}", "msg")
            core.post("p1", f"k-{i}", "reply")
            core.on_close("p1", f"k-{i}")
        assert core.io_lock_count == 0

        order.clear()

        t1 = threading.Thread(target=core.post, args=("p1", "k-0", "first"))
        t2 = threading.Thread(target=core.post, args=("p1", "k-0", "second"))
        t3 = threading.Thread(target=core.post, args=("p1", "k-1", "other"))
        t1.start()
        assert in_send.wait(timeout=3.0)
        assert core.io_lock_count == 1
        t2.start()
        t3.start()
        t3.join(timeout=3.0)
        assert order == ["enter-first", "send-other"]
        release_send.set()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        assert order == ["enter-first", "send-other", "exit-first", "send-second"]
        assert core.io_lock_count == 0
