from __future__ import annotations

import threading
from pathlib import Path

import pytest

from agentkit.task import (
    STATUS_PRIORITY,
    AgentKitTaskError,
    Task,
    TaskEvent,
    TaskStore,
    TaskWatcher,
    ValidationError,
    rollup_thread_statuses,
    watch_tasks,
    watch_thread_rollup,
)


def test_watcher_silent_seed_and_lifecycle_events(tmp_path: Path) -> None:
    store = TaskStore(tmp_path)
    store.create(
        overview="Overview.",
        title="Pre-existing",
        state="blocked",
        ask="Already waiting?",
    )

    watcher = TaskWatcher(tmp_path)
    assert watcher.poll() == []

    # Same-state blocked body edit is quiet.
    store.update("t-1", body="more info")
    events = watcher.poll()
    assert len(events) == 1
    assert events[0].task_id == "t-1"
    assert events[0].notify is False

    # Changing ask while blocked triggers notify.
    store.update("t-1", ask="New question?")
    events = watcher.poll()
    assert len(events) == 1
    assert events[0].notify is True

    # Creating a new blocked task notifies; todo stays quiet.
    store.create(overview="Overview.", title="Second", state="todo")
    store.create(overview="Overview.", title="Third", state="blocked", ask="Confirm?")
    events = watcher.poll()
    assert [(e.task_id, e.notify) for e in events] == [("t-2", False), ("t-3", True)]

    # Deleting emits quiet delete.
    store.delete("t-2")
    events = watcher.poll()
    assert len(events) == 1
    assert events[0].task_id == "t-2"
    assert events[0].new is None
    assert events[0].notify is False


def test_watcher_emit_initial_and_missing_root(tmp_path: Path) -> None:
    missing = tmp_path / "later"
    watcher = TaskWatcher(missing)
    assert watcher.poll() == []

    store = TaskStore(missing)
    store.create(overview="Overview.", title="Arrived")
    events = watcher.poll()
    assert [e.task_id for e in events] == ["t-1"]

    initial = TaskWatcher(missing, emit_initial=True)
    events = initial.poll()
    assert [e.task_id for e in events] == ["t-1"]
    assert events[0].old is None


def test_watcher_preserves_snapshot_on_malformed_file(tmp_path: Path) -> None:
    store = TaskStore(tmp_path)
    original = store.create(overview="Overview.", title="Good task")
    errors: list[tuple[Path, Exception]] = []
    watcher = TaskWatcher(tmp_path, on_error=lambda p, e: errors.append((p, e)))

    path = tmp_path / "t-1.md"
    path.write_text("corrupt", encoding="utf-8")
    assert watcher.poll() == []
    assert len(errors) == 1
    assert errors[0][0] == path

    # Fixing with a new state reports transition from previous valid snapshot.
    path.write_text(
        "---\n"
        "id: t-1\n"
        "title: Good task\n"
        "state: blocked\n"
        "ask: Fixed?\n"
        f"created_at: {original.created_at}\n"
        "updated_at: 2026-11-28T23:00:00Z\n"
        "---\n",
        encoding="utf-8",
    )
    events = watcher.poll()
    assert len(events) == 1
    assert events[0].old == original
    assert events[0].notify is True


def test_watcher_detects_same_size_in_place_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "t-1.md"
    base = (
        "---\n"
        "id: t-1\n"
        "title: Same len\n"
        "state: blocked\n"
        "ask: Option {opt}?\n"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00Z\n"
        "---\n"
    )
    path.write_text(base.format(opt="A"), encoding="utf-8")
    watcher = TaskWatcher(tmp_path)
    path.write_text(base.format(opt="B"), encoding="utf-8")
    events = watcher.poll()
    assert len(events) == 1
    assert events[0].notify is True


def test_watch_tasks_stops_and_validates_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "t-1.md").write_text("corrupt", encoding="utf-8")
    errors: list[tuple[Path, Exception]] = []
    for bad in (
        0,
        -1.0,
        float("nan"),
        float("inf"),
        threading.TIMEOUT_MAX + 1.0,
        10**400,
        -(10**400),
        True,
    ):
        with pytest.raises(ValidationError):
            watch_tasks(
                tmp_path,
                lambda _e: None,
                interval=bad,
                on_error=lambda p, e: errors.append((p, e)),
            )
    assert errors == []
    (tmp_path / "t-1.md").unlink()

    seen: list[TaskEvent] = []
    seeded = threading.Event()
    ready = threading.Event()
    stop = threading.Event()
    orig_poll = TaskWatcher.poll

    def _sync_poll(self: TaskWatcher) -> list[TaskEvent]:
        result = orig_poll(self)
        seeded.set()
        return result

    monkeypatch.setattr(TaskWatcher, "poll", _sync_poll)

    def _on_event(ev: TaskEvent) -> None:
        seen.append(ev)
        ready.set()

    thread = threading.Thread(
        target=watch_tasks,
        args=(tmp_path, _on_event),
        kwargs={"interval": 0.02, "stop_event": stop},
    )
    thread.start()
    try:
        assert seeded.wait(timeout=2.0)
        TaskStore(tmp_path).create(overview="Overview.", title="Live")
        assert ready.wait(timeout=2.0)
    finally:
        stop.set()
        thread.join(timeout=2.0)

    assert not thread.is_alive()
    assert [e.task_id for e in seen] == ["t-1"]


def test_watcher_handles_huge_id_and_dangling_root_symlink(tmp_path: Path) -> None:
    root = tmp_path / "store"
    store = TaskStore(root)
    store.create(overview="Overview.", title="Ok")
    errors: list[tuple[Path, Exception]] = []
    watcher = TaskWatcher(root, on_error=lambda p, e: errors.append((p, e)))

    (root / "t-1.md").write_text(
        "---\n"
        f"id: t-{'9' * 5000}\n"
        "title: Huge\n"
        "state: todo\n"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00Z\n"
        "---\n",
        encoding="utf-8",
    )
    assert watcher.poll() == []
    assert len(errors) == 1
    assert isinstance(errors[0][1], ValidationError)

    for child in root.iterdir():
        child.unlink()
    root.rmdir()
    root.symlink_to(tmp_path / "missing-target")
    with pytest.raises(ValidationError, match="dangling symlink"):
        watcher.poll()


def test_watch_tasks_no_double_poll_and_respects_preset_stop(tmp_path: Path) -> None:
    (tmp_path / "t-1.md").write_text("corrupt", encoding="utf-8")
    errors: list[tuple[Path, Exception]] = []

    preset_stop = threading.Event()
    preset_stop.set()
    watch_tasks(
        tmp_path,
        lambda _e: None,
        interval=0.5,
        stop_event=preset_stop,
        on_error=lambda p, e: errors.append((p, e)),
    )
    assert errors == []

    class _StopOnFirstWait(threading.Event):
        def __init__(self) -> None:
            super().__init__()
            self.waits: list[float | None] = []

        def wait(self, timeout: float | None = None) -> bool:
            self.waits.append(timeout)
            self.set()
            return True

    stopper = _StopOnFirstWait()
    watch_tasks(
        tmp_path,
        lambda _e: None,
        interval=60.0,
        stop_event=stopper,
        on_error=lambda p, e: errors.append((p, e)),
    )
    assert stopper.waits == [60.0]
    assert len(errors) == 1


def test_rollup_thread_statuses_priority_and_unlinked() -> None:
    assert STATUS_PRIORITY == ("blocked", "in_progress", "todo", "done")
    ts = "2026-11-28T22:00:00Z"
    tasks = [
        Task("t-1", "Done", "done", ts, ts, thread_key="th-done"),
        Task("t-2", "Done 2", "done", ts, ts, thread_key="th-todo"),
        Task("t-3", "Todo", "todo", ts, ts, thread_key="th-todo"),
        Task("t-4", "Todo 2", "todo", ts, ts, thread_key="th-prog"),
        Task("t-5", "Prog", "in_progress", ts, ts, thread_key="th-prog"),
        Task("t-6", "Prog 2", "in_progress", ts, ts, thread_key="th-blk"),
        Task("t-7", "Blk", "blocked", ts, ts, ask="Need ok?", thread_key="th-blk"),
        Task("t-8", "Done after blk", "done", ts, ts, thread_key="th-blk"),
        Task("t-9", "No thread", "blocked", ts, ts, ask="Ignored?", thread_key=None),
        Task("t-10", "Empty thread", "in_progress", ts, ts, thread_key=""),
    ]
    rolled = rollup_thread_statuses(tasks)
    assert rolled == {
        "th-blk": "blocked",
        "th-done": "done",
        "th-prog": "in_progress",
        "th-todo": "todo",
    }
    assert list(rolled.keys()) == sorted(rolled.keys())


def test_poll_thread_rollup_batch_boundary_updates_and_deletions(
    tmp_path: Path,
) -> None:
    store = TaskStore(tmp_path)
    store.create(overview="O.", title="B todo", state="todo", thread_key="b")
    store.create(overview="O.", title="B prog", state="in_progress", thread_key="b")
    store.create(
        overview="O.",
        title="A blk",
        state="blocked",
        ask="Check?",
        thread_key="a",
    )
    store.create(overview="O.", title="Unlinked", state="in_progress")

    watcher = TaskWatcher(tmp_path, emit_initial=True, require_root=True)
    first = watcher.poll_thread_rollup()
    assert first == {"a": "blocked", "b": "in_progress"}
    assert list(first.keys()) == ["a", "b"]
    # Mutating caller copy does not corrupt internal state.
    first["mutated"] = "done"

    # Non-status edits produce no new rollup emission.
    store.update("t-2", status="still working", body="extra notes")
    assert watcher.poll_thread_rollup() is None

    # Deleting t-3 removes thread "a".
    store.delete("t-3")
    assert watcher.poll_thread_rollup() == {"b": "in_progress"}

    # Deleting t-2 downgrades thread "b" to "todo".
    store.delete("t-2")
    assert watcher.poll_thread_rollup() == {"b": "todo"}

    # Deleting t-1 leaves only the unlinked task -> empty rollup map.
    store.delete("t-1")
    assert watcher.poll_thread_rollup() == {}
    assert watcher.poll_thread_rollup() is None


def test_poll_thread_rollup_errors_and_require_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "missing"
    with pytest.raises(AgentKitTaskError, match="does not exist"):
        TaskWatcher(missing, require_root=True)
    with pytest.raises(AgentKitTaskError, match="does not exist"):
        TaskWatcher(missing, emit_initial=True, require_root=True).poll_thread_rollup()

    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("hi", encoding="utf-8")
    with pytest.raises(ValidationError, match="not a directory"):
        TaskWatcher(
            not_a_dir, emit_initial=True, require_root=True
        ).poll_thread_rollup()

    store_dir = tmp_path / "store"
    store = TaskStore(store_dir)
    store.create(overview="O.", title="Good", state="in_progress", thread_key="th-1")

    # Unreadable/unscannable root fails loudly with AgentKitTaskError.
    def _deny_open(*_args: object, **_kwargs: object) -> object:
        raise PermissionError("permission denied")

    monkeypatch.setattr("agentkit.task._watch.open_root_dir", _deny_open)
    with pytest.raises(AgentKitTaskError, match="cannot read task root"):
        TaskWatcher(
            store_dir, emit_initial=True, require_root=True
        ).poll_thread_rollup()
    monkeypatch.undo()

    # Malformed task on initial scan under require_root fails loudly without on_error.
    (store_dir / "t-2.md").write_text("corrupt", encoding="utf-8")
    errors: list[tuple[Path, Exception]] = []
    initial = TaskWatcher(
        store_dir,
        emit_initial=True,
        require_root=True,
        on_error=lambda p, e: errors.append((p, e)),
    )
    with pytest.raises(AgentKitTaskError, match="t-2.md"):
        initial.poll_thread_rollup()
    assert errors == []

    # Clean initial scan succeeds after corrupt file is removed.
    (store_dir / "t-2.md").unlink()
    watcher = TaskWatcher(
        store_dir,
        emit_initial=True,
        require_root=True,
        on_error=lambda p, e: errors.append((p, e)),
    )
    assert watcher.poll_thread_rollup() == {"th-1": "in_progress"}

    # Later malformed file reports via on_error and does NOT emit partial/empty map.
    (store_dir / "t-2.md").write_text("corrupt", encoding="utf-8")
    assert watcher.poll_thread_rollup() is None
    assert len(errors) == 1
    assert errors[0][0] == store_dir / "t-2.md"

    # Fixing the file resumes clean full-snapshot emission.
    (store_dir / "t-2.md").unlink()
    store.create(overview="O.", title="Fixed", state="todo", thread_key="th-2")
    assert watcher.poll_thread_rollup() == {"th-1": "in_progress", "th-2": "todo"}

    # Root disappearing on a later poll fails loudly under require_root.
    for child in store_dir.iterdir():
        child.unlink()
    store_dir.rmdir()
    with pytest.raises(AgentKitTaskError, match="does not exist"):
        watcher.poll_thread_rollup()


def test_watch_thread_rollup_emits_initial_and_live_changes(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        watch_thread_rollup(tmp_path, lambda _r: None, interval=0)

    preset_stop = threading.Event()
    preset_stop.set()
    watch_thread_rollup(
        tmp_path / "does-not-exist",
        lambda _r: None,
        require_root=True,
        stop_event=preset_stop,
    )

    store = TaskStore(tmp_path)
    store.create(overview="O.", title="One", state="todo", thread_key="th-1")
    store.create(overview="O.", title="Two", state="in_progress", thread_key="th-2")

    seen: list[dict[str, str]] = []
    got_initial = threading.Event()
    got_update = threading.Event()
    stop = threading.Event()

    def _on_rollup(rollup: dict[str, str]) -> None:
        seen.append(rollup)
        if len(seen) == 1:
            got_initial.set()
        elif len(seen) >= 2:
            got_update.set()

    thread = threading.Thread(
        target=watch_thread_rollup,
        args=(tmp_path, _on_rollup),
        kwargs={"interval": 0.02, "require_root": True, "stop_event": stop},
    )
    thread.start()
    try:
        assert got_initial.wait(timeout=2.0)
        assert seen == [{"th-1": "todo", "th-2": "in_progress"}]
        store.update("t-1", state="blocked", ask="Need review?")
        assert got_update.wait(timeout=2.0)
    finally:
        stop.set()
        thread.join(timeout=2.0)

    assert not thread.is_alive()
    assert seen == [
        {"th-1": "todo", "th-2": "in_progress"},
        {"th-1": "blocked", "th-2": "in_progress"},
    ]


def test_watcher_poll_and_rollup_keep_separate_baselines(tmp_path: Path) -> None:
    store = TaskStore(tmp_path)
    store.create(overview="O.", title="One", state="todo", thread_key="th-1")

    watcher = TaskWatcher(tmp_path, require_root=True)
    assert watcher.poll_thread_rollup() == {"th-1": "todo"}
    assert watcher.poll() == []

    store.update("t-1", state="in_progress")
    assert watcher.poll_thread_rollup() == {"th-1": "in_progress"}
    events = watcher.poll()
    assert len(events) == 1
    assert events[0].task_id == "t-1"
    assert events[0].new is not None and events[0].new.state == "in_progress"


def test_watcher_require_root_detects_mid_scan_removal_and_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentkit.task import _fs

    # Case 1: root removed mid-scan.
    root_rm = tmp_path / "rm_root"
    store_rm = TaskStore(root_rm)
    store_rm.create(overview="O.", title="Vanish", state="todo", thread_key="th-1")
    watcher_rm = TaskWatcher(root_rm, emit_initial=True, require_root=True)
    real_list = _fs.PinnedDir.list_task_names
    triggered = False

    def _remove_during_list(self: _fs.PinnedDir) -> list[str]:
        nonlocal triggered
        names = real_list(self)
        if not triggered and self._root == root_rm:
            triggered = True
            for child in root_rm.iterdir():
                child.unlink()
            root_rm.rmdir()
        return names

    monkeypatch.setattr(_fs.PinnedDir, "list_task_names", _remove_during_list)
    with pytest.raises(AgentKitTaskError):
        watcher_rm.poll_thread_rollup()
    monkeypatch.setattr(_fs.PinnedDir, "list_task_names", real_list)

    # Case 2: root renamed and replaced with an empty directory mid-scan.
    root_swap = tmp_path / "swap_root"
    store_swap = TaskStore(root_swap)
    store_swap.create(overview="O.", title="Swap", state="todo", thread_key="th-1")
    watcher_swap = TaskWatcher(root_swap, emit_initial=True, require_root=True)
    swapped = False

    def _swap_during_list(self: _fs.PinnedDir) -> list[str]:
        nonlocal swapped
        names = real_list(self)
        if not swapped and self._root == root_swap:
            swapped = True
            root_swap.rename(tmp_path / "swap_old")
            root_swap.mkdir()
        return names

    monkeypatch.setattr(_fs.PinnedDir, "list_task_names", _swap_during_list)
    with pytest.raises(AgentKitTaskError, match="replaced"):
        watcher_swap.poll_thread_rollup()


def test_cli_watch_emits_ascii_json_for_unicode(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentkit.task._cli import main

    store = TaskStore(tmp_path)
    store.create(overview="概述。", title="中文任务", thread_key="频道:1")

    orig_poll = TaskWatcher.poll
    calls = 0

    def _once(self: TaskWatcher) -> list[TaskEvent]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return orig_poll(self)
        raise KeyboardInterrupt

    monkeypatch.setattr(TaskWatcher, "poll", _once)
    assert main(["watch", "--root", str(tmp_path), "--emit-initial"]) == 0
    out_ev = capsys.readouterr().out.strip()
    assert out_ev.isascii()
    assert "\\u4e2d\\u6587" in out_ev

    orig_rollup = TaskWatcher.poll_thread_rollup
    rcalls = 0

    def _once_rollup(self: TaskWatcher) -> dict[str, str] | None:
        nonlocal rcalls
        rcalls += 1
        if rcalls == 1:
            return orig_rollup(self)
        raise KeyboardInterrupt

    monkeypatch.setattr(TaskWatcher, "poll_thread_rollup", _once_rollup)
    assert main(["watch", "--root", str(tmp_path), "--rollup", "thread"]) == 0
    out_roll = capsys.readouterr().out.strip()
    assert out_roll.isascii()
    assert "\\u9891\\u9053:1" in out_roll


def test_watch_deduplicates_errors_and_rollup_continues_other_threads(
    tmp_path: Path,
) -> None:
    store = TaskStore(tmp_path)
    t1 = store.create(
        overview="O.", title="One", state="in_progress", thread_key="th-1"
    )
    errors: list[tuple[Path, Exception]] = []
    watcher = TaskWatcher(
        tmp_path, emit_initial=True, on_error=lambda p, e: errors.append((p, e))
    )
    assert watcher.poll_thread_rollup() == {"th-1": "in_progress"}

    bad = tmp_path / "t-9.md"
    bad.write_text("corrupt", encoding="utf-8")
    assert watcher.poll_thread_rollup() is None
    assert watcher.poll_thread_rollup() is None
    assert len(errors) == 1

    store.update(t1.id, state="blocked", ask="Need choice?")
    assert watcher.poll_thread_rollup() == {"th-1": "blocked"}
    assert len(errors) == 1

    bad.unlink()
    assert watcher.poll_thread_rollup() is None
    bad.write_text("corrupt", encoding="utf-8")
    assert watcher.poll_thread_rollup() is None
    assert len(errors) == 2

    poll_errors: list[tuple[Path, Exception]] = []
    poll_watcher = TaskWatcher(
        tmp_path, on_error=lambda p, e: poll_errors.append((p, e))
    )
    assert len(poll_errors) == 1
    assert poll_watcher.poll() == []
    assert len(poll_errors) == 1
