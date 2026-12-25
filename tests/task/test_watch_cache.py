from __future__ import annotations

import os
import stat
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentkit.task import (
    AgentKitTaskError,
    TaskStore,
    TaskWatcher,
    ValidationError,
)
from agentkit.task._fs import PinnedDir
from agentkit.task._types import _has_surrogate, validate_body, validate_inline


def _task_doc(task_id: str, ask: str = "Option A?", body: str = "body") -> str:
    return (
        "---\n"
        f"id: {task_id}\n"
        "title: Cached task\n"
        "state: blocked\n"
        f"ask: {ask}\n"
        "thread_key: th-1\n"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00Z\n"
        "---\n"
        f"{body}"
    )


def _fake_stat(
    *,
    dev: int = 1,
    ino: int = 100,
    size: int = 150,
    mtime_ns: int,
    ctime_ns: int,
) -> SimpleNamespace:
    return SimpleNamespace(
        st_mode=stat.S_IFREG | 0o644,
        st_dev=dev,
        st_ino=ino,
        st_size=size,
        st_mtime_ns=mtime_ns,
        st_ctime_ns=ctime_ns,
    )


def test_watcher_stat_cache_skips_reads_and_shares_cache_with_rollup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = TaskStore(tmp_path)
    for idx in range(5):
        store.create(
            title=f"Task {idx}",
            overview="Overview.",
            state="todo",
            thread_key=f"th-{idx}",
            body="x" * 1024,
        )

    base_ns = time.time_ns() + 10_000_000_000
    monkeypatch.setattr("agentkit.task._watch.time.time_ns", lambda: base_ns)
    watcher = TaskWatcher(tmp_path)

    reads: list[str] = []
    orig_read = PinnedDir.read_regular_text_with_stat

    def _spy_read(
        self: PinnedDir, name: str, *, ensure_entry: bool = True
    ) -> tuple[str, os.stat_result]:
        reads.append(name)
        return orig_read(self, name, ensure_entry=ensure_entry)

    monkeypatch.setattr(PinnedDir, "read_regular_text_with_stat", _spy_read)

    assert watcher.poll() == []
    assert reads == []

    rollup = watcher.poll_thread_rollup()
    assert rollup == {f"th-{idx}": "todo" for idx in range(5)}
    assert reads == []
    assert watcher.poll_thread_rollup() is None
    assert reads == []

    store.update("t-3", state="in_progress")
    reads.clear()
    events = watcher.poll()
    assert [e.task_id for e in events] == ["t-3"]
    assert reads == ["t-3.md"]
    assert watcher.poll_thread_rollup() == {
        "th-0": "todo",
        "th-1": "todo",
        "th-2": "in_progress",
        "th-3": "todo",
        "th-4": "todo",
    }
    assert reads == ["t-3.md"]

    for task_id, cached in watcher._stat_cache.items():
        assert watcher._event_snapshot[task_id] is cached.task


def test_watcher_racy_subsecond_stat_catches_identical_stat_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t-1.md"
    doc_a = _task_doc("t-1", ask="Option A?")
    doc_b = _task_doc("t-1", ask="Option B?")
    assert len(doc_a.encode("utf-8")) == len(doc_b.encode("utf-8"))
    path.write_text(doc_a, encoding="utf-8")

    file_ns = 1_800_000_000_123_456_789
    frozen = _fake_stat(
        size=len(doc_a.encode("utf-8")),
        mtime_ns=file_ns,
        ctime_ns=file_ns,
    )
    now_ns = file_ns + 50_000_000

    monkeypatch.setattr("agentkit.task._watch.time.time_ns", lambda: now_ns)
    monkeypatch.setattr(PinnedDir, "ensure_regular_entry", lambda self, name: frozen)
    monkeypatch.setattr(
        PinnedDir,
        "read_regular_text_with_stat",
        lambda self, name, *, ensure_entry=True: (
            (tmp_path / name).read_text(encoding="utf-8"),
            frozen,
        ),
    )

    watcher = TaskWatcher(tmp_path)
    assert watcher._stat_cache["t-1"].racy

    path.write_text(doc_b, encoding="utf-8")
    now_ns = file_ns + 10_000_000_000
    events = watcher.poll()
    assert len(events) == 1
    assert events[0].task_id == "t-1"
    assert events[0].notify is True
    assert events[0].new is not None and events[0].new.ask == "Option B?"
    assert not watcher._stat_cache["t-1"].racy


def test_watcher_racy_coarse_second_stat_uses_two_second_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t-1.md"
    doc_a = _task_doc("t-1", ask="Option A?")
    doc_b = _task_doc("t-1", ask="Option B?")
    path.write_text(doc_a, encoding="utf-8")

    file_ns = 1_800_000_000_000_000_000
    frozen = _fake_stat(
        size=len(doc_a.encode("utf-8")),
        mtime_ns=file_ns,
        ctime_ns=file_ns,
    )
    now_ns = file_ns + 1_500_000_000
    read_count = 0

    def _read(
        self: PinnedDir, name: str, *, ensure_entry: bool = True
    ) -> tuple[str, SimpleNamespace]:
        nonlocal read_count
        read_count += 1
        return (tmp_path / name).read_text(encoding="utf-8"), frozen

    monkeypatch.setattr("agentkit.task._watch.time.time_ns", lambda: now_ns)
    monkeypatch.setattr(PinnedDir, "ensure_regular_entry", lambda self, name: frozen)
    monkeypatch.setattr(PinnedDir, "read_regular_text_with_stat", _read)

    watcher = TaskWatcher(tmp_path)
    assert read_count == 1
    assert watcher._stat_cache["t-1"].racy

    path.write_text(doc_b, encoding="utf-8")
    now_ns = file_ns + 2_500_000_000
    events = watcher.poll()
    assert read_count == 2
    assert len(events) == 1
    assert events[0].new is not None and events[0].new.ask == "Option B?"
    assert not watcher._stat_cache["t-1"].racy

    assert watcher.poll() == []
    assert read_count == 2


def test_watcher_racy_future_timestamp_does_not_trust_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t-1.md"
    path.write_text(_task_doc("t-1", ask="Option A?"), encoding="utf-8")

    file_ns = 1_900_000_000_123_456_789
    frozen = _fake_stat(mtime_ns=file_ns, ctime_ns=file_ns)
    now_ns = file_ns - 5_000_000_000
    read_count = 0

    def _read(
        self: PinnedDir, name: str, *, ensure_entry: bool = True
    ) -> tuple[str, SimpleNamespace]:
        nonlocal read_count
        read_count += 1
        return (tmp_path / name).read_text(encoding="utf-8"), frozen

    monkeypatch.setattr("agentkit.task._watch.time.time_ns", lambda: now_ns)
    monkeypatch.setattr(PinnedDir, "ensure_regular_entry", lambda self, name: frozen)
    monkeypatch.setattr(PinnedDir, "read_regular_text_with_stat", _read)

    watcher = TaskWatcher(tmp_path)
    assert watcher._stat_cache["t-1"].racy is True
    path.write_text(_task_doc("t-1", ask="Option B?"), encoding="utf-8")
    events = watcher.poll()
    assert read_count == 2
    assert len(events) == 1
    assert events[0].new is not None and events[0].new.ask == "Option B?"


def test_watcher_cached_entry_rejects_symlink_corruption_and_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = TaskStore(tmp_path)
    store.create(title="One", overview="Ov.", state="todo")
    store.create(title="Two", overview="Ov.", state="todo")

    now_ns = time.time_ns() + 10_000_000_000
    monkeypatch.setattr("agentkit.task._watch.time.time_ns", lambda: now_ns)
    errors: list[tuple[Path, Exception]] = []
    watcher = TaskWatcher(tmp_path, on_error=lambda p, e: errors.append((p, e)))

    assert watcher.poll() == []
    assert watcher._stat_cache["t-1"].racy is False
    assert watcher._stat_cache["t-2"].racy is False

    target = tmp_path / "outside.md"
    target.write_text(_task_doc("t-1"), encoding="utf-8")
    (tmp_path / "t-1.md").unlink()
    (tmp_path / "t-1.md").symlink_to(target)
    assert watcher.poll() == []
    assert len(errors) == 1
    assert isinstance(errors[0][1], ValidationError)
    assert "t-1" not in watcher._stat_cache
    assert "t-1" in watcher._event_snapshot

    (tmp_path / "t-1.md").unlink()
    events = watcher.poll()
    assert [(e.task_id, e.new) for e in events] == [("t-1", None)]
    assert "t-1" not in watcher._stat_cache

    (tmp_path / "t-2.md").write_text("bad", encoding="utf-8")
    assert watcher.poll() == []
    assert len(errors) == 2
    assert "t-2" not in watcher._stat_cache

    (tmp_path / "t-2.md").write_text(
        _task_doc("t-2", ask="Recovered?"), encoding="utf-8"
    )
    events = watcher.poll()
    assert len(events) == 1
    assert events[0].task_id == "t-2"
    assert events[0].notify is True


def test_watcher_clears_cache_when_root_removed_and_keeps_on_mid_scan_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "board"
    store = TaskStore(root)
    store.create(title="One", overview="Ov.", state="todo")
    watcher = TaskWatcher(root)
    assert "t-1" in watcher._stat_cache

    orig_verify = PinnedDir.verify_root_identity

    def _fail_verify(self: PinnedDir) -> None:
        raise AgentKitTaskError("replaced")

    watcher_req = TaskWatcher(root, require_root=True)
    cached_before = dict(watcher_req._stat_cache)
    monkeypatch.setattr(PinnedDir, "verify_root_identity", _fail_verify)
    with pytest.raises(AgentKitTaskError, match="replaced"):
        watcher_req.poll()
    assert watcher_req._stat_cache == cached_before
    monkeypatch.setattr(PinnedDir, "verify_root_identity", orig_verify)

    for child in root.iterdir():
        child.unlink()
    root.rmdir()
    events = watcher.poll()
    assert [(e.task_id, e.new) for e in events] == [("t-1", None)]
    assert watcher._stat_cache == {}


def test_validation_fast_paths_preserve_exact_unicode_boundaries() -> None:
    assert _has_surrogate("") is False
    assert _has_surrogate("plain ascii 123") is False
    assert _has_surrogate("中文和表情 😀\ud7ff\ue000") is False
    for code in (0xD800, 0xDBFF, 0xDC00, 0xDFFF):
        assert _has_surrogate(f"prefix {chr(code)} suffix") is True
        with pytest.raises(ValidationError, match="surrogate"):
            validate_body(f"ok {chr(code)} bad")
        with pytest.raises(ValidationError):
            validate_inline(f"ok {chr(code)} bad", "title")

    assert validate_inline("  \x20hello ~\u200d\u00ad中文😀  ", "title") == (
        "hello ~\u200d\u00ad中文😀"
    )
    for bad in ("\x00", "\x1f", "\x7f", "\x80", "\x9f", "\u2028", "\u2029"):
        with pytest.raises(ValidationError):
            validate_inline(f"a{bad}b", "title")
        with pytest.raises(ValidationError):
            validate_inline(f"中文{bad}字", "title")

    with pytest.raises(ValidationError, match="NUL"):
        validate_body("hello\x00world")
    assert validate_body("hello\n\t中文😀") == "hello\n\t中文😀"
