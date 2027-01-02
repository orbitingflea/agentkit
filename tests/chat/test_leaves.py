"""Unit tests for shared leaves: _validate, _bounded, _lifecycle, and _fsio."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, cast

import pytest

from agentkit.chat._bounded import BoundedDict, KeyedLocks
from agentkit.chat._fsio import append_line, atomic_write_text, fsync_dir, read_lines
from agentkit.chat._lifecycle import Lifecycle, gated


def test_bounded_dict_lru_and_insertion_modes() -> None:
    lru: BoundedDict[str, int] = BoundedDict(3)
    assert lru.max_size == 3
    lru["a"] = 1
    lru["b"] = 2
    lru["c"] = 3
    assert lru["a"] == 1  # refreshes "a"
    assert lru.peek("b") == 2  # does not refresh "b"
    lru["d"] = 4  # evicts "b"
    assert list(lru) == ["c", "a", "d"]
    assert "b" not in lru
    assert lru.pop("a") == 1
    assert len(lru) == 2

    fifo: BoundedDict[str, int] = BoundedDict(2, lru=False)
    fifo["x"] = 10
    fifo["y"] = 20
    assert fifo["x"] == 10  # read does NOT refresh recency
    fifo["z"] = 30  # evicts "x"
    assert list(fifo) == ["y", "z"]

    with pytest.raises(ValueError):
        BoundedDict(0)
    with pytest.raises(TypeError):
        BoundedDict(True)


def test_keyed_locks_mutual_exclusion_and_eviction() -> None:
    locks: KeyedLocks[str] = KeyedLocks()
    assert len(locks) == 0

    with locks.acquire("k1"):
        assert len(locks) == 1
        with locks.acquire("k1"):
            assert len(locks) == 1
    assert len(locks) == 0

    active = 0
    max_active = 0
    guard = threading.Lock()
    entered = threading.Event()
    release = threading.Event()
    errors: list[Exception] = []

    def holder() -> None:
        nonlocal active, max_active
        try:
            with locks.acquire("shared"):
                with guard:
                    active += 1
                    max_active = max(max_active, active)
                entered.set()
                assert release.wait(timeout=2.0)
                with guard:
                    active -= 1
        except (AssertionError, RuntimeError) as exc:
            errors.append(exc)

    def waiter() -> None:
        nonlocal active, max_active
        try:
            assert entered.wait(timeout=2.0)
            with locks.acquire("shared"):
                with guard:
                    active += 1
                    max_active = max(max_active, active)
                time.sleep(0.01)
                with guard:
                    active -= 1
        except (AssertionError, RuntimeError) as exc:
            errors.append(exc)

    t1 = threading.Thread(target=holder)
    t2 = threading.Thread(target=waiter)
    t1.start()
    t2.start()
    assert entered.wait(timeout=2.0)
    time.sleep(0.02)
    assert len(locks) == 1
    release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert not errors
    assert max_active == 1
    assert len(locks) == 0


def test_lifecycle_reentrant_close_barrier_and_gated() -> None:
    entered_outer = threading.Event()
    allow_inner = threading.Event()
    inner_ran = threading.Event()
    order: list[str] = []

    class Service:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self._cond = threading.Condition(self._lock)
            self._busy = False
            self._life = Lifecycle(self._cond, "Service", idle=lambda: not self._busy)

        @gated
        def outer(self) -> str:
            entered_outer.set()
            assert allow_inner.wait(timeout=2.0)
            return self.inner()

        @gated
        def inner(self) -> str:
            inner_ran.set()
            return "ok"

        def set_busy(self, flag: bool) -> None:
            with self._cond:
                self._busy = flag
                if not flag:
                    self._life.wake_if_idle()

        def close(self) -> None:
            self._life.close(
                on_mark=lambda: order.append("on_mark"),
                after_mark=lambda: order.append("after_mark"),
            )

    assert getattr(Service.outer, "__gated__", False) is True
    assert getattr(Service.inner, "__gated__", False) is True

    svc = Service()
    result: list[str] = []
    worker = threading.Thread(target=lambda: result.append(svc.outer()))
    worker.start()
    assert entered_outer.wait(timeout=2.0)

    closer_done = threading.Event()

    def run_close() -> None:
        svc.close()
        closer_done.set()

    closer = threading.Thread(target=run_close)
    closer.start()
    time.sleep(0.03)
    assert not closer_done.is_set()

    # A different thread is rejected immediately once close() began.
    with pytest.raises(RuntimeError, match="Service is closed"):
        svc.inner()

    # Nested @gated call on the already-inside thread still succeeds.
    allow_inner.set()
    worker.join(timeout=2.0)
    closer.join(timeout=2.0)
    assert inner_ran.is_set()
    assert result == ["ok"]
    assert closer_done.is_set()
    assert order == ["on_mark", "after_mark"]
    # Second close is idempotent.
    svc.close()


def test_lifecycle_waits_for_idle_predicate_and_concurrent_close() -> None:
    lock = threading.Lock()
    cond = threading.Condition(lock)
    busy = True
    life = Lifecycle(cond, "Router", idle=lambda: not busy)
    done1 = threading.Event()
    done2 = threading.Event()

    def close_and_mark(ev: threading.Event) -> None:
        life.close()
        ev.set()

    t1 = threading.Thread(target=close_and_mark, args=(done1,))
    t2 = threading.Thread(target=close_and_mark, args=(done2,))
    t1.start()
    t2.start()
    time.sleep(0.03)
    assert not done1.is_set()
    assert not done2.is_set()

    with cond:
        busy = False
        life.wake_if_idle()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert done1.is_set() and done2.is_set()
    assert life.closed is True


def test_fsio_atomic_write_and_dir_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced_fds: list[int] = []
    real_fsync = os.fsync

    def spy_fsync(fd: int) -> None:
        synced_fds.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    target = tmp_path / "nested" / "state.json"
    atomic_write_text(target, '{"ok": true}\n')
    assert target.read_text(encoding="utf-8") == '{"ok": true}\n'
    # File fsync + parent directory fsync.
    assert len(synced_fds) >= 2
    assert [p.name for p in target.parent.iterdir()] == ["state.json"]

    synced_fds.clear()
    fsync_dir(target.parent)
    assert len(synced_fds) == 1


def test_fsio_read_lines_and_append_line_torn_tail_recovery(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "t1.jsonl"
    assert read_lines(log_path) == []

    append_line(log_path, '{"id": "m1"}')
    append_line(log_path, '{"id": "m2"}')
    assert read_lines(log_path) == ['{"id": "m1"}', '{"id": "m2"}']

    # Simulate a crashed write leaving an unterminated fragment with truncated UTF-8.
    with log_path.open("ab") as fh:
        fh.write(b'{"id": "m3", "text": "\xe4\xb8')
    assert read_lines(log_path) == ['{"id": "m1"}', '{"id": "m2"}']

    # Next append truncates the torn tail cleanly before writing.
    append_line(log_path, '{"id": "m4"}')
    assert read_lines(log_path) == ['{"id": "m1"}', '{"id": "m2"}', '{"id": "m4"}']

    # Large torn tail (> 4 KB) with no newline at all recovers to empty then appends.
    torn_only = tmp_path / "torn_only.jsonl"
    torn_only.write_bytes(b"x" * 10_000)
    assert read_lines(torn_only) == []
    append_line(torn_only, '{"fresh": true}')
    assert read_lines(torn_only) == ['{"fresh": true}']

    with pytest.raises(ValueError, match="newline"):
        append_line(log_path, "a\nb")
    with pytest.raises(TypeError, match="string"):
        append_line(log_path, cast(Any, 123))


def test_bounded_dict_views_equality_and_lru_safe_iteration() -> None:
    cache: BoundedDict[str, int] = BoundedDict(3, lru=True)
    cache["a"] = 1
    cache["b"] = 2
    cache["c"] = 3
    assert list(cache.items()) == [("a", 1), ("b", 2), ("c", 3)]
    assert list(cache.values()) == [1, 2, 3]
    assert cache == {"a": 1, "b": 2, "c": 3}
    other: BoundedDict[str, int] = BoundedDict(3, lru=True)
    other["c"] = 3
    other["b"] = 2
    other["a"] = 1
    assert cache == other
    # Equality through Mapping.__eq__ uses items() and preserves LRU order on both sides.
    assert list(cache.keys()) == ["a", "b", "c"]
    assert list(other.keys()) == ["c", "b", "a"]

    # Iterating keys while indexing values must not mutate OrderedDict mid-iteration.
    copied: BoundedDict[str, int] = BoundedDict(3, lru=True)
    copied.update(cache)
    assert dict(cache) == {"a": 1, "b": 2, "c": 3}
    assert copied == cache
    keys_view = cache.keys()
    assert [cache[k] for k in keys_view] == [1, 2, 3]
    assert [cache[k] for k in cache] == [1, 2, 3]


def test_lifecycle_close_releases_waiters_if_on_mark_raises() -> None:
    cond = threading.Condition()
    life = Lifecycle(cond, "Thing")
    with pytest.raises(RuntimeError, match="boom"):
        life.close(on_mark=lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    # A subsequent close() must return immediately instead of deadlocking.
    life.close()


def test_lifecycle_close_drains_active_work_if_after_mark_raises() -> None:
    cond = threading.Condition()
    life = Lifecycle(cond, "Thing")
    entered, release, finished = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )

    def work() -> None:
        with life.enter():
            entered.set()
            assert release.wait(timeout=2.0)

    worker = threading.Thread(target=work)
    worker.start()
    assert entered.wait(timeout=2.0)
    errors: list[BaseException] = []

    def run_close() -> None:
        try:
            life.close(after_mark=lambda: (_ for _ in ()).throw(OSError("unlink")))
        except OSError as exc:
            errors.append(exc)
        finally:
            finished.set()

    closer = threading.Thread(target=run_close)
    closer.start()
    assert not finished.wait(timeout=0.05)
    release.set()
    worker.join(timeout=2.0)
    closer.join(timeout=2.0)
    assert finished.is_set()
    assert len(errors) == 1
    life.close()
