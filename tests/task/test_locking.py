from __future__ import annotations

import fcntl
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from agentkit.task import (
    AgentKitTaskError,
    ConflictError,
    TaskNotFoundError,
    TaskStore,
    TaskWatcher,
    ValidationError,
    _fs,
    _store,
    _types,
)


def test_lock_rejects_symlink_and_directory(tmp_path: Path) -> None:
    store = TaskStore(tmp_path)
    task = store.create(overview="Overview.", title="Locked")
    outside = tmp_path / "outside.lock"
    outside.write_bytes(b"")
    lock_path = tmp_path / ".agentkit.task.lock"
    lock_path.unlink()
    lock_path.symlink_to(outside)
    with pytest.raises(ValidationError, match="symlink"):
        store.update(task.id, status="fail")
    with pytest.raises(ValidationError, match="symlink"):
        store.create(overview="Overview.", title="Fail")
    lock_path.unlink()
    lock_path.mkdir()
    with pytest.raises(ValidationError, match="regular file"):
        store.update(task.id, status="fail")


def test_update_advances_revision_and_saturates_updated_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frozen = "2026-12-03T12:00:00.000000Z"
    monkeypatch.setattr(_types, "now_utc", lambda: frozen)
    monkeypatch.setattr(_store, "now_utc", lambda: frozen)
    store = TaskStore(tmp_path)
    first = store.create(overview="Overview.", title="Clock")
    assert first.revision == 1
    second = store.update(first.id, status="step 1", expected_revision=first.revision)
    assert second.revision == 2
    assert second.updated_at == "2026-12-03T12:00:00.000001Z"
    with pytest.raises(ConflictError):
        store.update(first.id, status="stale", expected_revision=first.revision)

    # Saturate updated_at at 9999-12-31T23:59:59.999999Z without OverflowError.
    max_ts = "9999-12-31T23:59:59.999999Z"
    (tmp_path / "t-9.md").write_text(
        "---\n"
        "id: t-9\n"
        "title: Max time\n"
        "state: todo\n"
        f"created_at: {max_ts}\n"
        f"updated_at: {max_ts}\n"
        "revision: 5\n"
        "---\n",
        encoding="utf-8",
    )
    bumped = store.update("t-9", status="saturated", expected_revision=5)
    assert bumped.updated_at == max_ts
    assert bumped.revision == 6
    with pytest.raises(ConflictError):
        store.update("t-9", status="stale", expected_revision=5)


def test_concurrent_cas_updates_allow_single_winner(tmp_path: Path) -> None:
    store = TaskStore(tmp_path)
    created = store.create(overview="Overview.", title="Race")
    barrier = threading.Barrier(8)

    def _race(i: int) -> str:
        barrier.wait()
        try:
            store.update(
                created.id,
                status=f"worker-{i}",
                expected_revision=created.revision,
            )
            return "ok"
        except ConflictError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_race, range(8)))

    assert results.count("ok") == 1
    assert results.count("conflict") == 7
    assert store.get(created.id).revision == 2


def test_store_delete_holds_root_lock_and_prevents_resurrection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = TaskStore(tmp_path)
    task = store.create(overview="Overview.", title="Do not resurrect")

    in_delete = threading.Event()
    release_delete = threading.Event()
    real_unlink = _fs.PinnedDir.unlink

    def _paused_unlink(self: _fs.PinnedDir, name: str) -> None:
        if name == f"{task.id}.md":
            in_delete.set()
            assert release_delete.wait(timeout=5)
        real_unlink(self, name)

    monkeypatch.setattr(_fs.PinnedDir, "unlink", _paused_unlink)

    with ThreadPoolExecutor(max_workers=2) as pool:
        del_fut = pool.submit(store.delete, task.id)
        assert in_delete.wait(timeout=5)

        upd_fut = pool.submit(store.update, task.id, status="zombie")
        with pytest.raises(TimeoutError):
            upd_fut.result(timeout=0.05)

        release_delete.set()
        del_fut.result(timeout=5)
        with pytest.raises(TaskNotFoundError):
            upd_fut.result(timeout=5)

    assert not (tmp_path / f"{task.id}.md").exists()


def test_store_update_lock_preserves_disjoint_concurrent_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = TaskStore(tmp_path)
    task = store.create(overview="Overview.", title="Original")

    in_first = threading.Event()
    release_first = threading.Event()
    real_write_temp = _fs.PinnedDir.write_temp
    paused = False

    def _pause_once(self: _fs.PinnedDir, payload: bytes) -> str:
        nonlocal paused
        if not paused and b"from-a" in payload:
            paused = True
            in_first.set()
            assert release_first.wait(timeout=5)
        return real_write_temp(self, payload)

    monkeypatch.setattr(_fs.PinnedDir, "write_temp", _pause_once)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(store.update, task.id, status="from-a")
        assert in_first.wait(timeout=5)

        fut_b = pool.submit(store.update, task.id, title="From B")
        with pytest.raises(TimeoutError):
            fut_b.result(timeout=0.05)

        release_first.set()
        fut_a.result(timeout=5)
        fut_b.result(timeout=5)

    final = store.get(task.id)
    assert final.status == "from-a"
    assert final.title == "From B"
    assert final.revision == 3


def test_cross_process_flock_serializes_delete_and_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = TaskStore(tmp_path)
    task = store.create(overview="Overview.", title="Cross proc")

    helper = (
        "import fcntl, os, sys; "
        "fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o600); "
        "fcntl.flock(fd, fcntl.LOCK_EX); "
        "print('locked', flush=True); "
        "sys.stdin.readline(); "
        "os.unlink(sys.argv[2]); "
        "fcntl.flock(fd, fcntl.LOCK_UN); "
        "os.close(fd)"
    )
    lock_path = tmp_path / ".agentkit.task.lock"
    task_path = tmp_path / f"{task.id}.md"
    proc = subprocess.Popen(
        [sys.executable, "-c", helper, str(lock_path), str(task_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None and proc.stdin is not None
    assert proc.stdout.readline().strip() == "locked"

    with ThreadPoolExecutor(max_workers=1) as pool:
        upd_fut = pool.submit(store.update, task.id, status="late")
        with pytest.raises(TimeoutError):
            upd_fut.result(timeout=0.05)

        proc.stdin.write("go\n")
        proc.stdin.flush()
        assert proc.wait(timeout=10) == 0
        with pytest.raises(TaskNotFoundError):
            upd_fut.result(timeout=10)

    assert not task_path.exists()

    # Fallback without dir_fd also honors root flock cleanly.
    monkeypatch.setattr(_fs, "_SUPPORTS_DIR_FD", False)
    task2 = store.create(overview="Overview.", title="Fallback")
    lock_fd = os.open(tmp_path / ".agentkit.task.lock", os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut2 = pool.submit(
            store.update,
            task2.id,
            status="after",
            expected_revision=task2.revision,
        )
        with pytest.raises(TimeoutError):
            fut2.result(timeout=0.05)
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)
        assert fut2.result(timeout=10).status == "after"


def test_missing_fcntl_blocks_writes_but_allows_reads_and_watch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = TaskStore(tmp_path)
    created = store.create(overview="Overview.", title="Readable")

    monkeypatch.setitem(sys.modules, "fcntl", None)
    assert store.get(created.id) == created
    assert store.list() == [created]
    watcher = TaskWatcher(tmp_path, emit_initial=True)
    assert [ev.task_id for ev in watcher.poll()] == [created.id]

    for op in (
        lambda: store.create(overview="O.", title="No lock"),
        lambda: store.update(created.id, status="no"),
        lambda: store.delete(created.id),
    ):
        with pytest.raises(AgentKitTaskError, match="unsupported on this platform"):
            op()


def test_next_id_never_reuses_deleted_or_legacy_lock_ids(tmp_path: Path) -> None:
    store = TaskStore(tmp_path)
    t1 = store.create(overview="O.", title="One")
    assert t1.id == "t-1"
    assert (tmp_path / ".next-id").read_text(encoding="ascii") == "2\n"
    store.delete("t-1")
    t2 = store.create(overview="O.", title="Two")
    assert t2.id == "t-2"
    assert (tmp_path / ".next-id").read_text(encoding="ascii") == "3\n"

    # Legacy root without .next-id seeds from both cards and legacy .t-<n>.lock files.
    legacy_root = tmp_path / "legacy"
    legacy_root.mkdir()
    (legacy_root / "t-1.md").write_text(
        "---\nid: t-1\ntitle: Old\nstate: todo\n"
        "created_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n",
        encoding="utf-8",
    )
    (legacy_root / ".t-5.lock").write_bytes(b"")
    legacy_store = TaskStore(legacy_root)
    assert legacy_store.get("t-1").revision == 0
    bumped = legacy_store.update("t-1", status="upgraded", expected_revision=0)
    assert bumped.revision == 1
    t6 = legacy_store.create(overview="O.", title="Six")
    assert t6.id == "t-6"
    assert (legacy_root / ".next-id").read_text(encoding="ascii") == "7\n"

    # Deleting from a legacy root without .next-id writes .next-id before unlink.
    del_root = tmp_path / "legacy_del"
    del_root.mkdir()
    (del_root / "t-3.md").write_text(
        "---\nid: t-3\ntitle: Del\nstate: todo\n"
        "created_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n",
        encoding="utf-8",
    )
    del_store = TaskStore(del_root)
    del_store.delete("t-3")
    assert (del_root / ".next-id").read_text(encoding="ascii") == "4\n"
    assert del_store.create(overview="O.", title="Four").id == "t-4"


def test_invalid_next_id_and_strict_dir_fsync_abort_mutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = TaskStore(tmp_path)
    created = store.create(overview="O.", title="Keep")

    for bad in ("", "\n", "42", "0\n", "01\n", "-2\n", " 3\n", "3\n\n", "abc\n"):
        (tmp_path / ".next-id").write_text(bad, encoding="utf-8")
        with pytest.raises(AgentKitTaskError):
            store.create(overview="O.", title="Fail")
        with pytest.raises(AgentKitTaskError):
            store.delete(created.id)
    assert (tmp_path / f"{created.id}.md").is_file()

    (tmp_path / ".next-id").write_text("2\n", encoding="ascii")

    # Strict fsync failure aborts create before publishing t-2.md and delete before unlink.
    def _fail_fsync(fd: int) -> None:
        raise OSError("disk fsync failed")

    real_fsync = os.fsync

    def _fail_dir_fsync(self: _fs.PinnedDir, strict: bool = False) -> None:
        if strict:
            raise OSError("dir fsync failed")

    monkeypatch.setattr(_fs.PinnedDir, "fsync", _fail_dir_fsync)
    with pytest.raises(OSError, match="dir fsync failed"):
        store.create(overview="O.", title="Unpublished")
    assert not (tmp_path / "t-2.md").exists()

    with pytest.raises(OSError, match="dir fsync failed"):
        store.delete(created.id)
    assert (tmp_path / f"{created.id}.md").is_file()

    # Verify real PinnedDir.fsync(strict=True) propagates OSError for both dir_fd and path modes.
    monkeypatch.undo()
    monkeypatch.setattr(os, "fsync", _fail_fsync)
    with _fs.open_root_dir(tmp_path, create=False) as pinned:
        assert pinned is not None
        pinned.fsync()
        with pytest.raises(OSError, match="disk fsync failed"):
            pinned.fsync(strict=True)
    st = tmp_path.stat()
    path_only = _fs.PinnedDir(
        dir_fd=None,
        base_dir=tmp_path,
        root=tmp_path,
        root_identity=(st.st_dev, st.st_ino),
    )
    path_only.fsync()
    with pytest.raises(OSError, match="disk fsync failed"):
        path_only.fsync(strict=True)
    monkeypatch.setattr(os, "fsync", real_fsync)

    # Validation rejects bool/negative/non-int expected_revision.
    for bad_rev in (True, False, -1, "1", 1.5):
        bad_arg: Any = bad_rev
        with pytest.raises(ValidationError, match="expected_revision"):
            store.update(created.id, status="bad", expected_revision=bad_arg)

    # Oversized 4300-digit revision and .next-id are rejected cleanly as ValidationError.
    huge_num = "9" * 4300
    (tmp_path / ".next-id").write_text(f"{huge_num}\n", encoding="ascii")
    with pytest.raises(ValidationError, match=r"\.next-id"):
        store.create(overview="O.", title="Too big counter")

    bad_card = tmp_path / "t-99.md"
    bad_card.write_text(
        "---\nid: t-99\ntitle: Big\nstate: todo\n"
        "created_at: 2026-12-01T00:00:00Z\nupdated_at: 2026-12-01T00:00:00Z\n"
        f"revision: {huge_num}\n---\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="revision"):
        store.get("t-99")

    # Non-POSIX create() must not create an empty root directory before failing on missing fcntl.
    new_root = tmp_path / "no-fcntl-root"
    monkeypatch.setitem(sys.modules, "fcntl", None)
    with pytest.raises(AgentKitTaskError, match="exclusive file locking"):
        TaskStore(new_root).create(overview="O.", title="Blocked")
    assert not new_root.exists()
