from __future__ import annotations

import errno
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from agentkit.task import (
    ConflictError,
    TaskEvent,
    TaskNotFoundError,
    TaskStore,
    TaskWatcher,
    ValidationError,
    _fs,
    should_notify,
)


def test_missing_root_lists_empty_and_get_raises(tmp_path: Path) -> None:
    root = tmp_path / "missing"
    store = TaskStore(root)
    assert store.list() == []
    with pytest.raises(TaskNotFoundError):
        store.get("t-1")
    assert not root.exists()


def test_invalid_create_does_not_create_root(tmp_path: Path) -> None:
    root = tmp_path / "missing"
    store = TaskStore(root)
    with pytest.raises(ValidationError):
        store.create(overview="Overview.", title="   ")
    with pytest.raises(ValidationError):
        store.create(overview="Overview.", title="Need input", state="blocked")
    with pytest.raises(ValidationError):
        store.create(overview="Overview.", title="Oops", state="todo", ask="Why?")
    assert not root.exists()


def _last(events: list[TaskEvent]) -> TaskEvent:
    return events[-1]


def test_create_dedups_projects_and_emits_quiet_event(tmp_path: Path) -> None:
    events: list[TaskEvent] = []
    store = TaskStore(tmp_path, on_event=events.append)
    t1 = store.create(
        overview="Overview.",
        title="Build parser",
        projects=["alpha", "beta", "alpha"],
        thread_key="zulip:1",
        status="drafting",
        body="initial",
    )
    assert t1.id == "t-1"
    assert t1.projects == ("alpha", "beta")
    assert _last(events).old is None
    assert _last(events).new == t1
    assert _last(events).notify is False


def test_blocked_ask_invariants_and_notify_matrix(tmp_path: Path) -> None:
    events: list[TaskEvent] = []
    store = TaskStore(tmp_path, on_event=events.append)
    store.create(
        overview="Overview.",
        title="Build parser",
        projects=["alpha", "beta"],
        thread_key="zulip:1",
        status="drafting",
    )

    with pytest.raises(ValidationError, match="requires a non-empty ask"):
        store.update("t-1", state="blocked")

    t1_b1 = store.update("t-1", state="blocked", ask="Pick format?")
    assert t1_b1.state == "blocked"
    assert t1_b1.ask == "Pick format?"
    assert _last(events).notify is True

    t1_b2 = store.update(
        "t-1",
        body="added details",
        status="still paused",
        projects=["alpha"],
    )
    assert t1_b2.ask == "Pick format?"
    assert _last(events).notify is False

    t1_b3 = store.update("t-1", ask="Pick JSON or YAML?")
    assert t1_b3.ask == "Pick JSON or YAML?"
    assert _last(events).notify is True

    store.update("t-1", ask="Pick JSON or YAML?")
    assert _last(events).notify is False

    with pytest.raises(ValidationError, match="must not carry an ask"):
        store.update("t-1", state="in_progress", ask="leftover")

    t1_run = store.update("t-1", state="in_progress", status=None, thread_key=None)
    assert t1_run.ask is None
    assert t1_run.status is None
    assert t1_run.thread_key is None
    assert _last(events).notify is False


def test_done_hidden_from_default_list_and_delete_is_quiet(tmp_path: Path) -> None:
    events: list[TaskEvent] = []
    store = TaskStore(tmp_path, on_event=events.append)
    store.create(overview="Overview.", title="Build parser")

    store.update("t-1", state="done", body="shipped")
    assert _last(events).notify is False
    assert store.list() == []
    assert [t.id for t in store.list(include_done=True)] == ["t-1"]
    assert [t.id for t in store.list(state="done")] == ["t-1"]

    deleted = store.delete("t-1")
    assert deleted is not None and deleted.id == "t-1"
    assert _last(events).old == deleted
    assert _last(events).new is None
    assert _last(events).notify is False
    assert not (tmp_path / "t-1.md").exists()

    with pytest.raises(TaskNotFoundError):
        store.delete("t-1")


def test_create_directly_blocked_notifies(tmp_path: Path) -> None:
    events: list[TaskEvent] = []
    store = TaskStore(tmp_path, on_event=events.append)
    task = store.create(
        overview="Overview.", title="Approve deploy", state="blocked", ask="Deploy now?"
    )
    assert events[-1].notify is True
    assert should_notify(None, task) is True


def test_list_filters_and_exact_timestamp_sorting(tmp_path: Path) -> None:
    # t-1 omits fractional seconds; t-2 is 0.5s later with fractional seconds.
    (tmp_path / "t-1.md").write_text(
        "---\n"
        "id: t-1\n"
        "title: Earlier without micros\n"
        "state: todo\n"
        "projects:\n"
        "  - web\n"
        "thread_key: th-1\n"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00Z\n"
        "---\n",
        encoding="utf-8",
    )
    (tmp_path / "t-2.md").write_text(
        "---\n"
        "id: t-2\n"
        "title: Later with micros\n"
        "state: in_progress\n"
        "projects:\n"
        "  - web\n"
        "  - api\n"
        "thread_key: th-2\n"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00.500000Z\n"
        "---\n",
        encoding="utf-8",
    )
    (tmp_path / "notes.md").write_text("ignored non-task file\n", encoding="utf-8")

    store = TaskStore(tmp_path)
    assert [t.id for t in store.list()] == ["t-2", "t-1"]
    assert [t.id for t in store.list(project="api")] == ["t-2"]
    assert [t.id for t in store.list(project="web")] == ["t-2", "t-1"]
    assert [t.id for t in store.list(thread_key="th-1")] == ["t-1"]
    assert [t.id for t in store.list(state="todo")] == ["t-1"]


def test_concurrent_create_allocates_unique_ids(tmp_path: Path) -> None:
    store = TaskStore(tmp_path)

    def _make(i: int) -> str:
        return store.create(overview="Overview.", title=f"Task {i}").id

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(_make, range(24)))

    assert len(set(ids)) == 24
    assert len(store.list()) == 24
    leftovers = [
        p.name for p in tmp_path.iterdir() if p.name.startswith(".agentkit-task-tmp-")
    ]
    assert leftovers == []


def test_rejects_symlinks_and_path_traversal(tmp_path: Path) -> None:
    store_dir = tmp_path / "tasks"
    store_dir.mkdir()
    outside = tmp_path / "secret.md"
    outside.write_text(
        "---\n"
        "id: t-1\n"
        "title: Escape\n"
        "state: todo\n"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00Z\n"
        "---\n",
        encoding="utf-8",
    )
    (store_dir / "t-1.md").symlink_to(outside)

    store = TaskStore(store_dir)
    with pytest.raises(ValidationError, match="symlink"):
        store.get("t-1")
    with pytest.raises(ValidationError, match="symlink"):
        store.list()
    with pytest.raises(ValidationError, match="symlink"):
        store.delete("t-1")
    with pytest.raises(ValidationError, match="invalid task id"):
        store.get("../secret")
    with pytest.raises(ValidationError, match="invalid task id"):
        store.get("t-01")


def test_rejects_file_as_root(tmp_path: Path) -> None:
    not_dir = tmp_path / "file"
    not_dir.write_text("x", encoding="utf-8")
    store = TaskStore(not_dir)
    with pytest.raises(ValidationError, match="not a directory"):
        store.list()
    with pytest.raises(ValidationError, match="not a directory"):
        store.create(overview="Overview.", title="Fail")


def test_create_accepts_single_pass_projects_iterable(tmp_path: Path) -> None:
    store = TaskStore(tmp_path)
    gen: Any = (name for name in ("alpha", "beta", "alpha"))
    task = store.create(overview="Overview.", title="Generator projects", projects=gen)
    assert task.projects == ("alpha", "beta")
    assert store.get(task.id).projects == ("alpha", "beta")


def test_dangling_symlink_root_raises_validation_error(tmp_path: Path) -> None:
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "nowhere")
    store = TaskStore(dangling)
    with pytest.raises(ValidationError, match="dangling symlink"):
        store.list()
    with pytest.raises(ValidationError, match="dangling symlink"):
        store.get("t-1")
    with pytest.raises(ValidationError, match="dangling symlink"):
        store.create(overview="Overview.", title="Fail")
    with pytest.raises(ValidationError, match="dangling symlink"):
        store.update("t-1", title="Fail")
    with pytest.raises(ValidationError, match="dangling symlink"):
        store.delete("t-1")


def test_rejects_fifo_entry(tmp_path: Path) -> None:
    if hasattr(os, "mkfifo"):
        os.mkfifo(tmp_path / "t-1.md")
        store = TaskStore(tmp_path)
        with pytest.raises(ValidationError, match="regular file"):
            store.get("t-1")
        with pytest.raises(ValidationError, match="regular file"):
            store.list()


def test_read_regular_text_closes_fd_when_replaced_by_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "t-1.md"
    target.write_text("hello\n", encoding="utf-8")
    opened_fds: list[int] = []
    real_open = os.open

    def _track_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = real_open(path, flags, *args, **kwargs)
        if str(path) == "t-1.md":
            opened_fds.append(fd)
        return fd

    with _fs.open_root_dir(tmp_path, create=False) as pinned:
        assert pinned is not None
        orig_ensure = pinned.ensure_regular_entry

        def _swap_to_dir(name: str) -> os.stat_result:
            st = orig_ensure(name)
            target.unlink()
            target.mkdir()
            return st

        monkeypatch.setattr(pinned, "ensure_regular_entry", _swap_to_dir)
        monkeypatch.setattr(os, "open", _track_open)
        try:
            with pytest.raises(
                ValidationError, match="task path must be a regular file: t-1.md"
            ):
                pinned.read_regular_text("t-1.md")
        finally:
            monkeypatch.setattr(os, "open", real_open)

    assert len(opened_fds) == 1
    with pytest.raises(OSError) as exc_info:
        os.fstat(opened_fds[0])
    assert exc_info.value.errno == errno.EBADF


def test_write_temp_unlinks_when_os_close_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_close = os.close
    with _fs.open_root_dir(tmp_path, create=False) as pinned:
        assert pinned is not None

        def _failing_close(fd: int) -> None:
            real_close(fd)
            raise OSError(errno.EIO, "close failed")

        monkeypatch.setattr(os, "close", _failing_close)
        with pytest.raises(OSError, match="close failed"):
            pinned.write_atomic("t-1.md", b"payload")
        monkeypatch.setattr(os, "close", real_close)

    leftovers = [
        p.name for p in tmp_path.iterdir() if p.name.startswith(".agentkit-task-tmp-")
    ]
    assert leftovers == []


def test_lone_surrogate_create_does_not_create_root(tmp_path: Path) -> None:
    root = tmp_path / "absent"
    store = TaskStore(root)
    with pytest.raises(ValidationError, match="surrogate"):
        store.create(overview="Overview.", title="a\ud800b")
    with pytest.raises(ValidationError, match="surrogate"):
        store.create(overview="Overview.", title="ok", body="a\ud800b")
    assert not root.exists()


def test_write_atomic_rejects_zero_byte_write_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os, "write", lambda _fd, _buf: 0)
    with _fs.open_root_dir(tmp_path, create=False) as pinned:
        assert pinned is not None
        with pytest.raises(OSError, match="zero-byte write"):
            pinned.write_atomic("t-1.md", b"abc")
    leftovers = [
        p.name for p in tmp_path.iterdir() if p.name.startswith(".agentkit-task-tmp-")
    ]
    assert leftovers == []


def test_symlink_loop_root_and_ancestor_raise_validation_error(tmp_path: Path) -> None:
    loop_a = tmp_path / "a"
    loop_b = tmp_path / "b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)

    for candidate in (loop_a, loop_a / "child"):
        store = TaskStore(candidate)
        with pytest.raises(ValidationError, match="symlink loop"):
            store.create(overview="Overview.", title="Loop")
        with pytest.raises(ValidationError, match="symlink loop"):
            store.list()


def test_update_cas_revision_checks(tmp_path: Path) -> None:
    events: list[TaskEvent] = []
    store = TaskStore(tmp_path, on_event=events.append)
    created = store.create(overview="Overview.", title="Initial", thread_key="th-1")
    assert created.revision == 1
    events.clear()

    updated = store.update(
        created.id,
        status="step 1",
        expected_revision=created.revision,
    )
    assert updated.status == "step 1"
    assert updated.revision == 2
    assert updated.updated_at != created.updated_at
    assert len(events) == 1

    before_bytes = (tmp_path / f"{created.id}.md").read_bytes()
    with pytest.raises(ConflictError) as stale_exc:
        store.update(
            created.id,
            status="stale",
            expected_revision=created.revision,
        )
    assert "1" in str(stale_exc.value)
    assert "2" in str(stale_exc.value)
    assert (tmp_path / f"{created.id}.md").read_bytes() == before_bytes
    assert len(events) == 1


def test_lock_and_counter_files_ignored_by_store_list_and_watcher(
    tmp_path: Path,
) -> None:
    store = TaskStore(tmp_path)
    created = store.create(overview="Overview.", title="Tracked", thread_key="th-1")
    watcher = TaskWatcher(tmp_path)
    assert watcher.poll() == []

    updated = store.update(created.id, status="active")
    assert (tmp_path / ".agentkit.task.lock").is_file()
    assert (tmp_path / ".next-id").is_file()
    (tmp_path / ".t-99.lock").write_bytes(b"")

    assert [t.id for t in store.list()] == [created.id]
    poll_events = watcher.poll()
    assert len(poll_events) == 1
    assert poll_events[0].new == updated
    assert watcher.poll() == []

    rollup_watcher = TaskWatcher(tmp_path, emit_initial=True, require_root=True)
    assert rollup_watcher.poll_thread_rollup() == {"th-1": "todo"}


def test_malformed_card_names_file_and_delete_removes_it(tmp_path: Path) -> None:
    store = TaskStore(tmp_path)
    store.create(overview="Overview.", title="Good")
    bad = tmp_path / "t-2.md"
    bad.write_text("---\nid: t-2\n\ntitle: Bad\n---\n", encoding="utf-8")

    with pytest.raises(ValidationError, match="t-2.md"):
        store.list()
    with pytest.raises(ValidationError, match="t-2.md"):
        store.get("t-2")
    with pytest.raises(ValidationError, match="t-2.md"):
        store.update("t-2", status="x")

    assert store.delete("t-2") is None
    assert not bad.exists()
    assert [t.id for t in store.list()] == ["t-1"]


def test_max_safe_id_card_blocks_create_without_corrupting_counter(
    tmp_path: Path,
) -> None:
    max_id = (1 << 63) - 1
    card = tmp_path / f"t-{max_id}.md"
    card.write_text("corrupt", encoding="utf-8")
    store = TaskStore(tmp_path)
    with pytest.raises(ValidationError, match=r"\.next-id"):
        store.create(overview="Overview.", title="Overflow")
    assert not (tmp_path / f"t-{max_id + 1}.md").exists()
    assert not (tmp_path / ".next-id").exists()
    assert store.delete(f"t-{max_id}") is None
    assert not card.exists()
    recovered = store.create(overview="Overview.", title="Recovered")
    assert recovered.id == "t-1"
