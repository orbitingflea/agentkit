"""Regression tests for Store, SubscriptionStore, and AutoTitle invariants I8 and I11."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import pytest

from agentkit.chat import Core, MockAdapter, Thread
from agentkit.chat import _store_cache as store_cache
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


def test_i11_store_detects_same_tick_external_dir_mutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ThreadStore(tmp_path)
    store.save("p1", Thread("t1", "k1", "Seed"))
    threads_dir = tmp_path / "p1" / "threads"
    bad_path = threads_dir / "corrupt.json"
    ext_path = threads_dir / "ext.json"
    ext_body = (
        '{"id":"ext","key":"k-ext","title":"Ext","session_id":"","status":"open"}\n'
    )

    frozen_dir_stat = os.stat(threads_dir)
    real_stat = os.stat

    def stat_frozen_dir(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if (
            not args
            and not kwargs
            and isinstance(path, (str, os.PathLike))
            and Path(path) == threads_dir
        ):
            return frozen_dir_stat
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat_frozen_dir)

    for _ in range(5):
        bad_path.write_text("{", encoding="utf-8")
        assert isinstance(dict(store.scan("p1")).get("corrupt"), Exception)

        bad_path.unlink()
        assert "corrupt" not in dict(store.scan("p1"))

        bad_path.write_text("{", encoding="utf-8")
        assert isinstance(dict(store.scan("p1")).get("corrupt"), Exception)
        bad_path.unlink()

        ext_path.write_text(ext_body, encoding="utf-8")
        assert store.find_by_key("p1", "k-ext") is not None
        assert store.load_exact("p1", "ext") is not None
        assert "ext" in {t.id for t in store.list_all("p1")}

        store.save("p1", Thread("t2", "k2", "Own Save"))
        assert store.load_exact("p1", "t2") is not None

        ext_path.unlink()
        assert store.find_by_key("p1", "k-ext") is None
        assert store.load_exact("p1", "ext") is None

    scandir_calls = 0
    real_scandir = os.scandir

    def spy_scandir(*args: Any, **kwargs: Any) -> Any:
        nonlocal scandir_calls
        scandir_calls += 1
        return real_scandir(*args, **kwargs)

    monkeypatch.setattr(os, "scandir", spy_scandir)
    monkeypatch.setattr("agentkit._slots.fsync_dir", lambda _p: None)
    store.save("p1", Thread("t3", "k3", "Fast Save"))
    assert store.find_by_key("p1", "k3") is not None
    assert store.load_exact("p1", "t3") is not None
    assert scandir_calls == 0

    frozen_dir_stat = real_stat(threads_dir)
    monkeypatch.setattr(
        store_cache,
        "DIR_MONITOR",
        type(
            "_NoWatch", (), {"watch": lambda *_a: None, "release_all": lambda *_a: None}
        )(),
    )
    fallback_store = ThreadStore(tmp_path)
    assert fallback_store.scan("p1")
    ext_path.write_text(ext_body, encoding="utf-8")
    assert fallback_store.find_by_key("p1", "k-ext") is not None
    ext_path.unlink()
    assert fallback_store.find_by_key("p1", "k-ext") is None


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
