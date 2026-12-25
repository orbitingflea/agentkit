from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from agentkit.task._format import parse_task
from agentkit.task._fs import open_root_dir
from agentkit.task._types import (
    AgentKitTaskError,
    Task,
    TaskEvent,
    ValidationError,
    should_notify,
    task_number,
)

STATUS_PRIORITY: tuple[str, ...] = ("blocked", "in_progress", "todo", "done")
_STATUS_RANK: dict[str, int] = {
    state: rank for rank, state in enumerate(STATUS_PRIORITY)
}

ErrorCallback = Callable[[Path, Exception], None]
EventCallback = Callable[[TaskEvent], None]
RollupCallback = Callable[[dict[str, str]], None]

_StatSig = tuple[int, int, int, int, int]
_NS_PER_SECOND = 1_000_000_000
_RACY_SUBSEC_WINDOW_NS = 100_000_000
_RACY_COARSE_WINDOW_NS = 2_000_000_000


def _stat_sig(st: os.stat_result) -> _StatSig:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _is_racy_stat(st: os.stat_result, scan_start_ns: int) -> bool:
    latest_ns = max(st.st_mtime_ns, st.st_ctime_ns)
    window_ns = (
        _RACY_COARSE_WINDOW_NS
        if (
            st.st_mtime_ns % _NS_PER_SECOND == 0 or st.st_ctime_ns % _NS_PER_SECOND == 0
        )
        else _RACY_SUBSEC_WINDOW_NS
    )
    return scan_start_ns - latest_ns <= window_ns


@dataclass(frozen=True, slots=True)
class _CachedTask:
    sig: _StatSig
    racy: bool
    task: Task


def rollup_thread_statuses(tasks: Iterable[Task]) -> dict[str, str]:
    rolled: dict[str, str] = {}
    for task in tasks:
        key = task.thread_key
        if not key:
            continue
        rank = _STATUS_RANK[task.state]
        current = rolled.get(key)
        if current is None or rank < _STATUS_RANK[current]:
            rolled[key] = task.state
    return dict(sorted(rolled.items()))


def validate_interval(interval: float) -> float:
    if (
        isinstance(interval, bool)
        or not isinstance(interval, (int, float))
        or (isinstance(interval, float) and not math.isfinite(interval))
        or interval <= 0
        or interval > threading.TIMEOUT_MAX
    ):
        raise ValidationError(
            f"interval must be finite, > 0, and <= {threading.TIMEOUT_MAX}: {interval!r}"
        )
    return float(interval)


class TaskWatcher:
    def __init__(
        self,
        root: str | Path,
        *,
        emit_initial: bool = False,
        require_root: bool = False,
        on_error: ErrorCallback | None = None,
    ) -> None:
        self._root = Path(root).expanduser()
        self._require_root = require_root
        self._on_error = on_error
        self._stat_cache: dict[str, _CachedTask] = {}
        self._event_snapshot: dict[str, Task] = {}
        self._last_rollup: dict[str, str] | None = None
        if not emit_initial:
            self.poll()

    @property
    def root(self) -> Path:
        return self._root

    def _scan(
        self,
    ) -> tuple[dict[str, Task], list[tuple[str, Path, Exception]]]:
        current: dict[str, Task] = {}
        next_cache: dict[str, _CachedTask] = {}
        errors: list[tuple[str, Path, Exception]] = []
        scan_start_ns = time.time_ns()
        cache = self._stat_cache
        try:
            with open_root_dir(self._root, create=False) as pinned:
                if pinned is None:
                    if self._require_root:
                        raise AgentKitTaskError(
                            f"task root does not exist: {self._root}"
                        )
                    self._stat_cache = {}
                    return {}, []
                if self._require_root:
                    try:
                        names = pinned.list_task_names()
                    except FileNotFoundError as exc:
                        raise AgentKitTaskError(
                            f"task root does not exist: {self._root}"
                        ) from exc
                    except NotADirectoryError as exc:
                        raise ValidationError(
                            f"task root is not a directory: {self._root}"
                        ) from exc
                else:
                    names = pinned.scan_task_names()
                for name in names:
                    task_id = name[:-3]
                    try:
                        st = pinned.ensure_regular_entry(name)
                        sig = _stat_sig(st)
                        previous = cache.get(task_id)
                        if (
                            previous is not None
                            and not previous.racy
                            and previous.sig == sig
                        ):
                            next_cache[task_id] = previous
                            current[task_id] = previous.task
                            continue
                        raw, fst = pinned.read_regular_text_with_stat(
                            name, ensure_entry=False
                        )
                        parsed = parse_task(raw, expected_id=task_id)
                        task = (
                            previous.task
                            if previous is not None and parsed == previous.task
                            else parsed
                        )
                        next_cache[task_id] = _CachedTask(
                            sig=_stat_sig(fst),
                            racy=_is_racy_stat(fst, scan_start_ns),
                            task=task,
                        )
                        current[task_id] = task
                    except FileNotFoundError:
                        continue
                    except (AgentKitTaskError, OSError) as exc:
                        errors.append((task_id, self._root / name, exc))
                if self._require_root:
                    pinned.verify_root_identity()
        except OSError as exc:
            if self._require_root:
                raise AgentKitTaskError(
                    f"cannot read task root {self._root}: {exc}"
                ) from exc
            raise
        self._stat_cache = next_cache
        errors.sort(key=lambda item: task_number(item[0]))
        return current, errors

    def poll(self) -> list[TaskEvent]:
        current, errors = self._scan()
        failed: set[str] = set()
        for task_id, path, exc in errors:
            failed.add(task_id)
            if self._on_error is not None:
                self._on_error(path, exc)
        events: list[TaskEvent] = []
        next_snapshot: dict[str, Task] = dict(current)

        for task_id, old_task in self._event_snapshot.items():
            if task_id in failed:
                next_snapshot[task_id] = old_task
            elif task_id not in current:
                events.append(
                    TaskEvent(
                        task_id=task_id,
                        old=old_task,
                        new=None,
                        notify=False,
                    )
                )

        for task_id, new_task in current.items():
            previous = self._event_snapshot.get(task_id)
            if previous is None:
                events.append(
                    TaskEvent(
                        task_id=task_id,
                        old=None,
                        new=new_task,
                        notify=should_notify(None, new_task),
                    )
                )
            elif previous is not new_task and previous != new_task:
                events.append(
                    TaskEvent(
                        task_id=task_id,
                        old=previous,
                        new=new_task,
                        notify=should_notify(previous, new_task),
                    )
                )

        self._event_snapshot = next_snapshot
        events.sort(key=lambda e: task_number(e.task_id))
        return events

    def poll_thread_rollup(self) -> dict[str, str] | None:
        current, errors = self._scan()
        if errors:
            if self._last_rollup is None and self._require_root:
                _, path, exc = errors[0]
                raise AgentKitTaskError(f"{path.name}: {exc}") from exc
            for _, path, exc in errors:
                if self._on_error is not None:
                    self._on_error(path, exc)
            return None
        rollup = rollup_thread_statuses(current.values())
        if self._last_rollup is None or rollup != self._last_rollup:
            self._last_rollup = rollup
            return dict(rollup)
        return None

    def watch(
        self,
        callback: EventCallback,
        *,
        interval: float = 0.5,
        stop_event: threading.Event | None = None,
    ) -> None:
        checked = validate_interval(interval)
        stopper = stop_event if stop_event is not None else threading.Event()
        while not stopper.is_set():
            for event in self.poll():
                callback(event)
            if stopper.wait(checked):
                return


def watch_tasks(
    root: str | Path,
    callback: EventCallback,
    *,
    interval: float = 0.5,
    emit_initial: bool = False,
    require_root: bool = False,
    stop_event: threading.Event | None = None,
    on_error: ErrorCallback | None = None,
) -> None:
    checked = validate_interval(interval)
    stopper = stop_event if stop_event is not None else threading.Event()
    if stopper.is_set():
        return
    watcher = TaskWatcher(
        root,
        emit_initial=emit_initial,
        require_root=require_root,
        on_error=on_error,
    )
    if not emit_initial and stopper.wait(checked):
        return
    watcher.watch(callback, interval=checked, stop_event=stopper)


def watch_thread_rollup(
    root: str | Path,
    callback: RollupCallback,
    *,
    interval: float = 0.5,
    require_root: bool = False,
    stop_event: threading.Event | None = None,
    on_error: ErrorCallback | None = None,
) -> None:
    checked = validate_interval(interval)
    stopper = stop_event if stop_event is not None else threading.Event()
    if stopper.is_set():
        return
    watcher = TaskWatcher(
        root,
        emit_initial=True,
        require_root=require_root,
        on_error=on_error,
    )
    while not stopper.is_set():
        rollup = watcher.poll_thread_rollup()
        if rollup is not None:
            callback(rollup)
        if stopper.wait(checked):
            return
