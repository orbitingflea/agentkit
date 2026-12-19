"""Optional watcher that auto-generates short thread titles at reply milestones."""

from __future__ import annotations

import inspect
import logging
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Self

from agentkit.chat._autotitle_cmd import (
    CommandTitleGenerator,
    KeepTitle,
    NoResult,
    SetTitle,
    TitleOutcome,
    build_title_prompt,
    parse_generated_title,
)
from agentkit.chat._core import Core
from agentkit.chat._types import Message, Thread
from agentkit.chat._validate import positive_int, seconds

logger = logging.getLogger(__name__)

ErrorCallback = Callable[[str, Exception], None]
TitleGenerator = Callable[[str, Sequence[Message], bool], TitleOutcome]

_BACKOFF_SECONDS = 30.0
_MAX_BACKOFF_SECONDS = 1800.0


def count_agent_blocks(messages: Sequence[Message]) -> int:
    """Count contiguous agent reply blocks occurring after at least one user message."""
    blocks = 0
    seen_user = False
    prev: str | None = None
    for msg in messages:
        if msg.role == "user":
            seen_user = True
        elif msg.role == "agent" and prev != "agent" and seen_user:
            blocks += 1
        prev = msg.role
    return blocks


_Key = tuple[str, str]
_Sig = tuple[int, int] | None
# (project, thread_id, expected_title, stage, was_initial)
_Generate = tuple[str, str, str, int, bool]
_Row = tuple[str, str, Thread | None]


def _accepts_stop_event(generate: Callable[..., object]) -> bool:
    try:
        params = inspect.signature(generate).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.kind is p.VAR_KEYWORD
        or (
            p.name == "stop_event"
            and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        )
        for p in params
    )


class AutoTitleWatcher:
    """Poll thread logs and apply short titles at quiet agent-reply milestones."""

    def __init__(
        self,
        core: Core,
        data_dir: str | Path | None = None,
        *,
        generate: TitleGenerator,
        milestones: Sequence[int] = (1, 5),
        quiet_seconds: float = 25.0,
        interval: float = 2.0,
        project_filter: Callable[[str], bool] | None = None,
        on_error: ErrorCallback | None = None,
        clock: Callable[[], float] = time.monotonic,
        start: bool = True,
    ) -> None:
        _ = data_dir
        if isinstance(milestones, (str, bytes)) or not isinstance(milestones, Sequence):
            raise TypeError("milestones must be a sequence of positive ints")
        if not milestones:
            raise ValueError("milestones must be non-empty")
        self._milestones = tuple(
            sorted({positive_int(m, "milestone") for m in milestones})
        )
        self._quiet_seconds = seconds(quiet_seconds, "quiet_seconds", allow_zero=True)
        self._interval = seconds(interval, "interval", allow_zero=False)
        if project_filter is not None and not callable(project_filter):
            raise TypeError("project_filter must be callable or None")
        if not callable(generate):
            raise TypeError("generate must be callable")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._core = core
        self._generate: Callable[..., object] = generate
        self._pass_stop = _accepts_stop_event(generate)
        self._project_filter = project_filter
        self._on_error = on_error
        self._clock = clock
        self._stop = threading.Event()
        self._lock = threading.Lock()
        # Ownership and progress live in `Thread.title_auto`; everything below is
        # a disposable cache guarded by `self._lock` and safe to lose on restart.
        self._activity: dict[_Key, tuple[_Sig, int, float]] = {}
        self._backoff: dict[_Key, tuple[int, int, float]] = {}
        self._in_flight: set[_Key] = set()
        self._bad_files: set[str] = set()
        self._bad_logs: dict[str, _Sig] = {}
        self._thread: threading.Thread | None = None
        if start:
            self._thread = threading.Thread(
                target=self._run, name="agentkit-chat-autotitle-watcher", daemon=True
            )
            self._thread.start()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join()

    def poll_once(self) -> int:
        if self._stop.is_set():
            return 0
        generates: list[_Generate] = []
        updated = 0
        try:
            with self._lock:
                now = self._clock()
                seen: set[_Key] = set()
                for project, thread_id, thread in self._scan():
                    key = (project, thread_id)
                    seen.add(key)
                    if thread is None or key in self._in_flight:
                        continue
                    self._observe(project, thread, now, generates)
                self._prune(seen)
            for gen in generates:
                if self._stop.is_set():
                    break
                updated += self._apply(*gen)
        finally:
            with self._lock:
                for item in generates:
                    self._in_flight.discard((item[0], item[1]))
        return updated

    def _observe(
        self,
        project: str,
        thread: Thread,
        now: float,
        generates: list[_Generate],
    ) -> None:
        # Caller holds self._lock; scheduled threads join `self._in_flight`.
        key = (project, thread.id)
        auto = thread.title_auto
        if thread.status != "open" or auto is None:
            self._forget(key)
            return
        blocks, last_activity = self._observe_blocks(project, thread.id, now)
        reached = [m for m in self._milestones if m <= blocks]
        if not reached or reached[-1] <= auto:
            self._backoff.pop(key, None)
            return
        stage = reached[-1]
        backoff = self._backoff.get(key)
        due = now - last_activity >= self._quiet_seconds and (
            backoff is None or backoff[0] < stage or now >= backoff[2]
        )
        if due:
            self._in_flight.add(key)
            generates.append((project, thread.id, thread.title, stage, auto == 0))

    def _observe_blocks(
        self, project: str, thread_id: str, now: float
    ) -> tuple[int, float]:
        key = (project, thread_id)
        sig = self._core.log_signature(project, thread_id)
        entry = self._activity.get(key)
        if entry is None or sig != entry[0]:
            blocks = self._read_blocks(project, thread_id, sig)
            if blocks is not None:
                entry = (sig, blocks, now)
            elif entry is None:
                entry = (None, 0, now)
            else:
                entry = (entry[0], entry[1], now)
            self._activity[key] = entry
        return entry[1], entry[2]

    def _apply(
        self,
        project: str,
        thread_id: str,
        expected: str,
        stage: int,
        was_initial: bool,
    ) -> bool:
        key = (project, thread_id)
        context = f"{project}/{thread_id}"
        try:
            messages = self._core.thread_log(project, thread_id).live
            if self._pass_stop:
                outcome = self._generate(
                    expected, messages, was_initial, stop_event=self._stop
                )
            else:
                outcome = self._generate(expected, messages, was_initial)
        except Exception as exc:
            if self._stop.is_set():
                return False
            if not self._dispatch_error(f"{context} milestone {stage}", exc):
                logger.warning(
                    "autotitle error (%s milestone %s): %s",
                    context,
                    stage,
                    exc,
                    exc_info=True,
                )
            with self._lock:
                self._fail(key, stage)
            return False
        if self._stop.is_set():
            return False
        if isinstance(outcome, NoResult):
            with self._lock:
                self._fail(key, stage)
            return False
        if isinstance(outcome, KeepTitle):
            self._commit(key, context, thread_id, None, expected, stage, keep=True)
            return False
        if not isinstance(outcome, SetTitle):
            self._report_error(
                f"{context} milestone {stage}",
                TypeError(
                    f"title generator returned unsupported outcome: {type(outcome).__name__}"
                ),
            )
            with self._lock:
                self._fail(key, stage)
            return False
        new_title = " ".join(outcome.title.split())
        if not new_title:
            with self._lock:
                self._fail(key, stage)
            return False
        if new_title == expected:
            self._commit(key, context, thread_id, None, expected, stage, keep=True)
            return False
        return self._commit(
            key, context, thread_id, new_title, expected, stage, keep=False
        )

    def _commit(
        self,
        key: _Key,
        context: str,
        thread_id: str,
        title: str | None,
        expected: str,
        stage: int,
        *,
        keep: bool,
    ) -> bool:
        try:
            applied = self._core.set_title(
                thread_id,
                title,
                expected_title=expected,
                auto_stage=stage,
                keep=keep,
            )
        except Exception as exc:
            if not self._dispatch_error(context, exc):
                logger.warning("autotitle error (%s): %s", context, exc, exc_info=True)
            with self._lock:
                self._fail(key, stage)
            return False
        with self._lock:
            self._backoff.pop(key, None)
        return applied

    def _fail(self, key: _Key, stage: int) -> None:
        # Caller holds self._lock. Back off without consuming the milestone.
        prev = self._backoff.get(key)
        failures = prev[1] + 1 if prev is not None and prev[0] == stage else 1
        delay = min(_BACKOFF_SECONDS * 2 ** min(failures - 1, 6), _MAX_BACKOFF_SECONDS)
        self._backoff[key] = (stage, failures, self._clock() + delay)

    def _forget(self, key: _Key) -> None:
        # Caller holds self._lock.
        self._backoff.pop(key, None)
        self._activity.pop(key, None)
        self._bad_logs.pop(f"{key[0]}/{key[1]}", None)

    def _prune(self, seen: set[_Key]) -> None:
        # Caller holds self._lock.
        keep = seen | self._in_flight
        caches: tuple[dict[_Key, Any], ...] = (
            self._activity,
            self._backoff,
        )
        for cache in caches:
            for key in cache.keys() - keep:
                del cache[key]
        contexts = {f"{p}/{t}" for p, t in keep}
        for context in self._bad_logs.keys() - contexts:
            del self._bad_logs[context]
        self._bad_files.intersection_update(contexts)

    def _scan(self) -> list[_Row]:
        try:
            scanned = self._core.scan_threads(project_filter=self._project_filter)
        except OSError as exc:
            self._report_error("scan", exc)
            return []
        rows: list[_Row] = []
        for project, thread_id, item in scanned:
            if not thread_id and isinstance(item, Exception):
                self._report_error(project, item)
                continue
            context = f"{project}/{thread_id}"
            if isinstance(item, Exception):
                if context not in self._bad_files:
                    self._bad_files.add(context)
                    self._report_error(context, item)
                rows.append((project, thread_id, None))
                continue
            self._bad_files.discard(context)
            rows.append((project, thread_id, item))
        return rows

    def _read_blocks(self, project: str, thread_id: str, sig: _Sig) -> int | None:
        if sig is None:
            return 0
        context = f"{project}/{thread_id}"
        try:
            blocks = count_agent_blocks(self._core.thread_log(project, thread_id).live)
        except RuntimeError as exc:
            if "Thread missing from store" not in str(exc):
                raise
            return None
        except (OSError, ValueError, TypeError) as exc:
            # Report a corrupt log once per file version, not on every poll.
            if context not in self._bad_logs or self._bad_logs[context] != sig:
                self._bad_logs[context] = sig
                self._report_error(context, exc)
            return None
        self._bad_logs.pop(context, None)
        return blocks

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll_once()
            except Exception as exc:
                if not self._dispatch_error("poll", exc):
                    logger.warning("autotitle error (poll): %s", exc, exc_info=True)
            if self._stop.wait(self._interval):
                return

    def _dispatch_error(self, context: str, exc: Exception) -> bool:
        if self._on_error is None:
            return False
        try:
            self._on_error(context, exc)
            return True
        except Exception:
            logger.warning("autotitle on_error failed", exc_info=True)
            return False

    def _report_error(self, context: str, exc: Exception) -> None:
        if not self._dispatch_error(context, exc):
            logger.warning("autotitle error (%s): %s", context, exc)


__all__ = [
    "AutoTitleWatcher",
    "CommandTitleGenerator",
    "ErrorCallback",
    "KeepTitle",
    "NoResult",
    "SetTitle",
    "TitleGenerator",
    "TitleOutcome",
    "build_title_prompt",
    "count_agent_blocks",
    "parse_generated_title",
]
