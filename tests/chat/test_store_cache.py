"""Tests for stat-validated metadata and bounded-LRU log caching in ThreadStore."""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import threading
from pathlib import Path
from typing import Any

import pytest

from agentkit.chat import Core, MockAdapter, Thread
from agentkit.chat import _log as chat_log
from agentkit.chat import _store_cache as store_cache
from agentkit.chat._store import ThreadStore


def test_caller_mutation_and_failed_save_do_not_corrupt_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ThreadStore(tmp_path)
    orig = Thread("t1", "k1", "Title One", "", "open")
    store.save("p1", orig)
    orig.title = "Mutated After Save"
    orig.key = "mutated-key"
    orig.status = "done"

    loaded = store.load("p1", "t1")
    assert loaded is not None
    assert (loaded.key, loaded.title, loaded.status, loaded.title_shown) == (
        "k1",
        "Title One",
        "open",
        ("Title One",),
    )

    for fn in (
        lambda: store.load("p1", "t1"),
        lambda: store.load_exact("p1", "t1"),
        lambda: store.find_by_key("p1", "k1"),
        lambda: store.list_all("p1")[0],
        lambda: store.scan("p1")[0][1],
        lambda: store.resolve("k1", ["p1"], None, None)[1],
    ):
        t = fn()
        assert isinstance(t, Thread)
        assert (t.key, t.title, t.status) == ("k1", "Title One", "open")
        t.title = "Mutated By Caller"
        t.key = "wrong"
        t.status = "done"

    final = store.find_by_key("p1", "k1")
    assert final is not None and final.title == "Title One"

    def fail_write(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("agentkit.chat._store.atomic_write_text", fail_write)
    with pytest.raises(OSError, match="disk full"):
        store.save("p1", Thread("t1", "k1", "Should Not Cache"))
    after_fail = store.load("p1", "t1")
    assert after_fail is not None and after_fail.title == "Title One"


def test_metadata_cache_avoids_redundant_scandir_and_json_parses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ThreadStore(tmp_path)
    for i in range(40):
        store.save("p1", Thread(f"t{i:03d}", f"k{i:03d}", f"Title {i}"))
    assert store.find_by_key("p1", "k000") is not None

    scandir_calls = 0
    loads_calls = 0
    real_scandir = os.scandir
    real_loads = json.loads

    def spy_scandir(*args: Any, **kwargs: Any) -> Any:
        nonlocal scandir_calls
        scandir_calls += 1
        return real_scandir(*args, **kwargs)

    def spy_loads(*args: Any, **kwargs: Any) -> Any:
        nonlocal loads_calls
        loads_calls += 1
        return real_loads(*args, **kwargs)

    monkeypatch.setattr(os, "scandir", spy_scandir)
    monkeypatch.setattr(json, "loads", spy_loads)

    for i in (0, 19, 39):
        hit = store.find_by_key("p1", f"k{i:03d}")
        assert hit is not None and hit.id == f"t{i:03d}"
        exact = store.load_exact("p1", f"t{i:03d}")
        assert exact is not None and exact.key == f"k{i:03d}"
        assert store.load_exact("p1", f"T{i:03d}") is None
    assert store.find_by_key("p1", "missing") is None
    assert len(store.list_all("p1")) == 40
    assert len(store.scan("p1")) == 40
    assert store.resolve("k020", ["p1"], None, None)[1].id == "t020"
    assert (scandir_calls, loads_calls) == (0, 0)

    store.create_empty_log("p1", "t040")
    store.save("p1", Thread("t040", "k040", "Title 40"))
    store.append_message("p1", "t041", "user", "hi")
    store.save("p1", Thread("t041", "k041", "Title 41"))
    assert store.find_by_key("p1", "k040") is not None
    assert store.find_by_key("p1", "k041") is not None
    assert store.find_by_key("p1", "missing-2") is None
    assert (scandir_calls, loads_calls) == (0, 0)


def test_external_metadata_create_edit_delete_corrupt_and_dir_removal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ThreadStore(tmp_path)
    other = ThreadStore(tmp_path)
    store.save("p1", Thread("t1", "k1", "V1"))
    store.save("p1", Thread("t2", "k2", "V2"))
    assert len(store.list_all("p1")) == 2

    other.save("p1", Thread("t3", "k3", "V3"))
    reads = 0
    real_loads = json.loads

    def spy_loads(*args: Any, **kwargs: Any) -> Any:
        nonlocal reads
        reads += 1
        return real_loads(*args, **kwargs)

    monkeypatch.setattr(json, "loads", spy_loads)
    found3 = store.find_by_key("p1", "k3")
    assert found3 is not None and found3.title == "V3"
    assert reads == 1

    other.save("p1", Thread("t4", "k4", "V4"))
    store.save("p1", Thread("t5", "k5", "V5"))
    assert store.find_by_key("p1", "k4") is not None
    assert store.find_by_key("p1", "k5") is not None

    t1_path = tmp_path / "p1" / "threads" / "t1.json"
    t1_path.write_text(
        t1_path.read_text(encoding="utf-8").replace("V1", "V1-inplace"),
        encoding="utf-8",
    )
    loaded = store.load("p1", "t1")
    assert loaded is not None and loaded.title == "V1-inplace"

    t2_path = tmp_path / "p1" / "threads" / "t2.json"
    t2_path.write_text(
        t2_path.read_text(encoding="utf-8").replace("V2", "V2-inplace"),
        encoding="utf-8",
    )
    by_key = store.find_by_key("p1", "k2")
    assert by_key is not None and by_key.title == "V2-inplace"

    t2_path.write_text(
        t2_path.read_text(encoding="utf-8").replace('"k2"', '"k2-moved"'),
        encoding="utf-8",
    )
    assert store.find_by_key("p1", "k2") is None
    moved = store.find_by_key("p1", "k2-moved")
    assert moved is not None and moved.id == "t2"

    t2_path.write_text(
        t2_path.read_text(encoding="utf-8").replace("V2-inplace", "V2-list"),
        encoding="utf-8",
    )
    by_id = {t.id: t for t in store.list_all("p1")}
    assert by_id["t2"].title == "V2-list"

    t1_path.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError):
        store.load("p1", "t1")
    with pytest.raises(ValueError):
        store.find_by_key("p1", "k1")
    with pytest.raises(ValueError):
        store.list_all("p1")
    scanned = dict(store.scan("p1"))
    assert isinstance(scanned["t1"], Exception)
    assert isinstance(scanned["t2"], Thread)

    other.save("p1", Thread("t1", "k1", "Repaired"))
    repaired = store.find_by_key("p1", "k1")
    assert repaired is not None and repaired.title == "Repaired"

    t3_path = tmp_path / "p1" / "threads" / "t3.json"
    t3_path.unlink()
    assert store.load("p1", "t3") is None
    assert store.load_exact("p1", "t3") is None
    assert store.find_by_key("p1", "k3") is None

    shutil.rmtree(tmp_path / "p1")
    assert store.list_all("p1") == []
    assert store.scan("p1") == []
    assert store.find_by_key("p1", "k1") is None
    assert store.load_exact("p1", "t1") is None

    other.save("p1", Thread("t9", "k9", "Recreated"))
    recreated = store.find_by_key("p1", "k9")
    assert recreated is not None and recreated.title == "Recreated"


def test_same_mtime_racy_edits_detected_for_json_jsonl_and_dir(
    tmp_path: Path,
) -> None:
    store = ThreadStore(tmp_path)
    store.save("p1", Thread("t1", "k1", "Title AAA"))
    m1 = store.append_message("p1", "t1", "user", "hello AAA", ext_id="e1")
    assert store.find_by_key("p1", "k1") is not None
    assert store.list_messages("p1", "t1")[0].text == "hello AAA"

    json_path = tmp_path / "p1" / "threads" / "t1.json"
    st_json = os.stat(json_path)
    new_json = json_path.read_text(encoding="utf-8").replace("Title AAA", "Title BBB")
    assert len(new_json.encode("utf-8")) == st_json.st_size
    json_path.write_text(new_json, encoding="utf-8")
    os.utime(json_path, ns=(st_json.st_atime_ns, st_json.st_mtime_ns))

    loaded = store.load("p1", "t1")
    assert loaded is not None and loaded.title == "Title BBB"
    listed = store.list_all("p1")
    assert len(listed) == 1 and listed[0].title == "Title BBB"

    jsonl_path = tmp_path / "p1" / "threads" / "t1.jsonl"
    st_jsonl = os.stat(jsonl_path)
    new_jsonl = jsonl_path.read_text(encoding="utf-8").replace("hello AAA", "hello BBB")
    assert len(new_jsonl.encode("utf-8")) == st_jsonl.st_size
    jsonl_path.write_text(new_jsonl, encoding="utf-8")
    os.utime(jsonl_path, ns=(st_jsonl.st_atime_ns, st_jsonl.st_mtime_ns))

    msgs = store.list_messages("p1", "t1")
    assert len(msgs) == 1 and msgs[0].id == m1.id and msgs[0].text == "hello BBB"
    found = store.find_by_ext_id("p1", "t1", "e1")
    assert found is not None and found.text == "hello BBB"

    tdir = tmp_path / "p1" / "threads"
    st_dir = os.stat(tdir)
    ThreadStore(tmp_path).save("p1", Thread("t2", "k2", "Added"))
    os.utime(tdir, ns=(st_dir.st_atime_ns, st_dir.st_mtime_ns))
    added = store.find_by_key("p1", "k2")
    assert added is not None and added.id == "t2"


def test_log_cache_incremental_ops_and_ext_id_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ThreadStore(tmp_path)
    read_calls = 0
    real_read = chat_log.read_log

    def spy_read(path: Path) -> Any:
        nonlocal read_calls
        read_calls += 1
        return real_read(path)

    monkeypatch.setattr(chat_log, "read_log", spy_read)

    m1 = store.append_message("p1", "t1", "agent", "chunked", ext_id="100,200")
    m2 = store.append_message("p1", "t1", "user", "exact", ext_id="100")
    m3 = store.append_message("p1", "t1", "agent", "third", ext_id="300")
    assert read_calls == 0

    assert store.has_user_messages("p1", "t1") is True
    hit_exact = store.find_by_ext_id("p1", "t1", "100")
    assert hit_exact is not None and hit_exact.id == m2.id
    hit_chunk = store.find_by_ext_id("p1", "t1", "200")
    assert hit_chunk is not None and hit_chunk.id == m1.id
    assert store.get_message_with_ext_id("p1", "t1", m3.id) == (m3, "300")
    assert [m.id for m in store.list_messages_after("p1", "t1", m1.id)] == [
        m2.id,
        m3.id,
    ]
    assert len(store.log("p1", "t1").entries) == 3

    store.append_edit("p1", "t1", m3.id, "third-edited", ext_id="301,302")
    assert store.find_by_ext_id("p1", "t1", "300") is None
    edited = store.find_by_ext_id("p1", "t1", "302")
    assert edited is not None and edited.text == "third-edited"
    assert store.get_message_with_ext_id("p1", "t1", m3.id) == (edited, "301,302")

    store.append_delete("p1", "t1", m2.id)
    assert store.has_user_messages("p1", "t1") is True
    assert store.get_message_with_ext_id("p1", "t1", m2.id) is None
    fallback = store.find_by_ext_id("p1", "t1", "100")
    assert fallback is not None and fallback.id == m1.id
    any_hit = store.find_by_ext_id_any("p1", "t1", "100")
    assert any_hit is not None and any_hit.message.id == m2.id and any_hit.deleted

    m4 = store.append_message("p1", "t1", "agent", "reused", ext_id="301")
    live_301 = store.find_by_ext_id("p1", "t1", "301")
    assert live_301 is not None and live_301.id == m4.id
    assert read_calls == 0

    fresh = ThreadStore(tmp_path)
    assert fresh.log("p1", "t1") == store.log("p1", "t1")


def test_external_log_append_truncate_corrupt_torn_tail_and_delete(
    tmp_path: Path,
) -> None:
    store = ThreadStore(tmp_path)
    other = ThreadStore(tmp_path)
    m1 = store.append_message("p1", "t1", "user", "one", ext_id="e1")
    m2 = store.append_message("p1", "t1", "agent", "two", ext_id="e2")
    assert len(store.log("p1", "t1").entries) == 2

    m3 = other.append_message("p1", "t1", "user", "three", ext_id="e3")
    assert [m.id for m in store.list_messages("p1", "t1")] == [m1.id, m2.id, m3.id]

    jsonl = tmp_path / "p1" / "threads" / "t1.jsonl"
    first_line = jsonl.read_text(encoding="utf-8").splitlines(keepends=True)[0]
    jsonl.write_text(first_line, encoding="utf-8")
    assert [m.id for m in store.list_messages("p1", "t1")] == [m1.id]
    assert store.find_by_ext_id("p1", "t1", "e2") is None

    with jsonl.open("ab") as fh:
        fh.write(b'{"op":"add","id":"m-torn"')
    assert [m.id for m in store.list_messages("p1", "t1")] == [m1.id]
    m4 = store.append_message("p1", "t1", "agent", "after-torn", ext_id="e4")
    assert [m.id for m in store.list_messages("p1", "t1")] == [m1.id, m4.id]

    jsonl.write_text(first_line + "bad-json\n", encoding="utf-8")
    with pytest.raises(ValueError):
        store.log("p1", "t1")
    with pytest.raises(ValueError):
        store.find_by_ext_id("p1", "t1", "e1")

    jsonl.write_text("", encoding="utf-8")
    assert store.list_messages("p1", "t1") == []
    assert store.has_user_messages("p1", "t1") is False

    jsonl.unlink()
    assert store.list_messages("p1", "t1") == []
    m5 = store.append_message("p1", "t1", "user", "reborn", ext_id="e5")
    assert [m.id for m in store.list_messages("p1", "t1")] == [m5.id]


def test_log_cache_bounds_threads_and_entries_with_lru_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store_cache, "LOG_CACHE_MAX_THREADS", 3)
    monkeypatch.setattr(store_cache, "LOG_CACHE_MAX_ENTRIES", 6)
    store = ThreadStore(tmp_path)
    for i in range(4):
        store.append_message("p1", f"t{i}", "user", f"msg {i}")

    reads: list[str] = []
    real_read = chat_log.read_log

    def spy_read(path: Path) -> Any:
        reads.append(path.stem)
        return real_read(path)

    monkeypatch.setattr(chat_log, "read_log", spy_read)

    assert len(store.log("p1", "t1").entries) == 1
    assert len(store.log("p1", "t2").entries) == 1
    assert len(store.log("p1", "t3").entries) == 1
    assert reads == []

    assert len(store.log("p1", "t0").entries) == 1
    assert reads == ["t0"]
    reads.clear()

    assert len(store.log("p1", "t2").entries) == 1
    assert len(store.log("p1", "t3").entries) == 1
    assert reads == []
    assert len(store.log("p1", "t1").entries) == 1
    assert reads == ["t1"]
    reads.clear()

    for j in range(6):
        store.append_message("p1", "t1", "agent", f"extra {j}")
    assert len(store.log("p1", "t1").entries) == 7
    assert reads == []
    assert len(store.log("p1", "t0").entries) == 1
    assert reads == ["t0"]


def test_concurrent_access_and_core_bulk_ingest_integrity(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    assert type(store.locked()) is type(threading.Lock())

    def worker(idx: int) -> None:
        for j in range(15):
            tid = f"w{idx}-{j}"
            key = f"key-{idx}-{j}"
            store.save("p1", Thread(tid, key, f"Title {idx}-{j}"))
            m = store.append_message("p1", tid, "user", f"hi {j}", ext_id=f"e-{j}")
            assert store.find_by_key("p1", key) is not None
            assert store.load_exact("p1", tid) is not None
            assert store.find_by_ext_id("p1", tid, f"e-{j}") == m
            assert store.has_user_messages("p1", tid) is True

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for fut in [pool.submit(worker, i) for i in range(4)]:
            fut.result(timeout=15.0)
    assert len(store.list_all("p1")) == 60

    class _ReplyAdapter(MockAdapter):
        supports_reply = True

    with Core(data_dir=tmp_path / "core", adapter=_ReplyAdapter()) as core:
        for i in range(25):
            core.receive(
                "p1",
                "deep",
                f"body {i}",
                ext_id=f"ext-{i}",
                reply_to_ext_id=f"ext-{i - 1}" if i else "",
            )
        msgs = core.list_messages("p1", "deep")
        assert len(msgs) == 25
        assert msgs[1].reply_to == msgs[0].id
        assert msgs[-1].reply_to == msgs[-2].id


def test_list_all_with_mtime_validation_errors_and_clone_isolation(
    tmp_path: Path,
) -> None:
    store = ThreadStore(tmp_path)
    store.save("p1", Thread("t1", "k1", "Open", "", "open"))
    store.save("p1", Thread("t2", "k2", "Done", "", "done"))
    os.utime(tmp_path / "p1" / "threads" / "t1.json", (123.5, 123.5))

    rows = store.list_all_with_mtime("p1", status="open")
    assert len(rows) == 1 and rows[0][0].id == "t1" and rows[0][1] == 123.5
    rows[0][0].title = "Mutated"
    assert store.list_all_with_mtime("p1", status="open")[0][0].title == "Open"

    with pytest.raises(ValueError, match="Invalid project"):
        store.list_all_with_mtime("../escape")
    with pytest.raises(ValueError, match="Invalid status"):
        store.list_all_with_mtime("p1", status="closed")  # type: ignore[arg-type]

    # Corrupt file in project still propagates even when filtering for open threads.
    (tmp_path / "p1" / "threads" / "t2.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError):
        store.list_all_with_mtime("p1", status="open")
    (tmp_path / "p1" / "threads" / "t2.json").unlink()

    # Invalid thread_id segment on disk still raises ValueError.
    bad_id = "bad\\id"
    (tmp_path / "p1" / "threads" / f"{bad_id}.json").write_text(
        json.dumps(
            {
                "id": bad_id,
                "key": "kb",
                "title": "Bad",
                "session_id": "",
                "status": "open",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid thread_id"):
        store.list_all_with_mtime("p1", status="open")


def test_has_exact_live_ext_id_ignores_deleted_and_comma_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ThreadStore(tmp_path)
    read_calls = 0
    real_read = chat_log.read_log

    def spy_read(path: Path) -> Any:
        nonlocal read_calls
        read_calls += 1
        return real_read(path)

    monkeypatch.setattr(chat_log, "read_log", spy_read)

    m_chunked = store.append_message("p1", "t1", "agent", "split", ext_id="100,101")
    m_single = store.append_message("p1", "t1", "user", "exact", ext_id="200")
    assert read_calls == 0

    assert store.has_exact_live_ext_id("p1", "t1", "200") is True
    assert store.has_exact_live_ext_id("p1", "t1", "100,101") is True
    assert store.has_exact_live_ext_id("p1", "t1", "100") is False
    assert store.has_exact_live_ext_id("p1", "t1", "101") is False
    assert store.has_exact_live_ext_id("p1", "t1", "") is False
    assert store.has_exact_live_ext_id("p1", "missing", "200") is False

    store.append_delete("p1", "t1", m_single.id)
    assert store.has_exact_live_ext_id("p1", "t1", "200") is False
    assert store.has_exact_ext_id("p1", "t1", "200") is True
    assert store.has_exact_ext_id("p1", "t1", "100") is False
    assert store.has_exact_ext_id("p1", "t1", "") is False
    assert store.has_exact_ext_id("p1", "missing", "200") is False
    assert store.find_by_ext_id_any("p1", "t1", "200") is not None

    # A later live entry with the same ext_id restores exact live match.
    store.append_message("p1", "t1", "user", "exact-again", ext_id="200")
    assert store.has_exact_live_ext_id("p1", "t1", "200") is True

    # Editing an entry's ext_id invalidates the old exact match and indexes the new one.
    store.append_edit("p1", "t1", m_chunked.id, "merged", ext_id="100")
    assert store.has_exact_live_ext_id("p1", "t1", "100,101") is False
    assert store.has_exact_live_ext_id("p1", "t1", "100") is True
    assert read_calls == 0


def test_same_tick_dir_unlink_and_recreate_is_rescanned(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    store.save("p1", Thread("t1", "k1", "Base"))
    threads_dir = tmp_path / "p1" / "threads"
    bad = threads_dir / "corrupt.json"
    peer = threads_dir / "t2.json"
    peer_body = json.dumps(
        {"id": "t2", "key": "k2", "title": "Peer", "session_id": "", "status": "open"}
    )
    for _ in range(20):
        bad.write_text("{", encoding="utf-8")
        assert isinstance(dict(store.scan("p1")).get("corrupt"), Exception)
        bad.unlink()
        assert "corrupt" not in dict(store.scan("p1"))
        bad.write_text("{", encoding="utf-8")
        assert isinstance(dict(store.scan("p1")).get("corrupt"), Exception)
        bad.unlink()
        assert "corrupt" not in dict(store.scan("p1"))
        peer.write_text(peer_body, encoding="utf-8")
        found = store.find_by_key("p1", "k2")
        assert found is not None and found.id == "t2"
        exact = store.load_exact("p1", "t2")
        assert exact is not None and exact.key == "k2"
        peer.unlink()
        assert store.find_by_key("p1", "k2") is None
        assert store.load_exact("p1", "t2") is None
