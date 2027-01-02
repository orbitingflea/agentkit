"""Optional watcher that auto-generates short thread titles at reply milestones."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from typing import Self, cast, get_args

from agentkit.chat._adapter_port import accepts_kwarg
from agentkit.chat._autotitle_cmd import (
    CommandTitleGenerator,
    KeepTitle,
    NoResult,
    SetTitle,
    TitleOutcome,
    build_title_prompt,
    parse_generated_title,
)
from agentkit.chat._core import _CORE_LOG_SIG, _CORE_SCAN, Core
from agentkit.chat._store_meta import TitleState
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
_Generate = tuple[str, str, str, int, bool]
_Eligible = tuple[str, str, str, int]


def _is_default_core_method(core: Core, name: str, default: object) -> bool:
    return (
        name not in getattr(core, "__dict__", ())
        and getattr(type(core), name, None) is default
    )


class AutoTitleWatcher:
    """Poll thread logs and apply short titles at quiet agent-reply milestones."""

    def __init__(
        self,
        core: Core,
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
        self._pass_stop = accepts_kwarg(generate, "stop_event")
        self._project_filter = project_filter
        self._on_error = on_error
        self._clock = clock
        self._stop = threading.Event()
        self._lock = threading.RLock()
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

    @property
    def tracked_threads(self) -> frozenset[tuple[str, str]]:
        """Project/thread keys currently cached for milestone activity tracking."""
        with self._lock:
            return frozenset(self._activity)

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
                seen, eligible = self._collect_eligible()
                if eligible:
                    sigs = self._log_signatures(eligible)
                    for (project, tid, title, auto), sig in zip(
                        eligible, sigs, strict=True
                    ):
                        self._observe(project, tid, title, auto, sig, now, generates)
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

    def _log_signatures(self, eligible: list[_Eligible]) -> list[_Sig]:
        if _is_default_core_method(self._core, "log_signature", _CORE_LOG_SIG):
            return self._core.log_signatures([(p, tid) for p, tid, _, _ in eligible])
        log_sig = self._core.log_signature
        return [log_sig(p, tid) for p, tid, _, _ in eligible]

    def _observe(
        self,
        project: str,
        thread_id: str,
        title: str,
        auto: int,
        sig: _Sig,
        now: float,
        generates: list[_Generate],
    ) -> None:
        key = (project, thread_id)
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
        blocks, last_activity = entry[1], entry[2]
        stage = 0
        for m in self._milestones:
            if m <= blocks:
                stage = m
            else:
                break
        if stage <= auto:
            if self._backoff:
                self._backoff.pop(key, None)
            return
        backoff = self._backoff.get(key)
        due = now - last_activity >= self._quiet_seconds and (
            backoff is None or backoff[0] < stage or now >= backoff[2]
        )
        if due:
            self._in_flight.add(key)
            generates.append((project, thread_id, title, stage, auto == 0))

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
            if not isinstance(outcome, get_args(TitleOutcome)):
                raise TypeError(f"title generator returned {outcome!r}")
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
            self._fail(key, stage)
            return False
        if self._stop.is_set():
            return False
        new_title = ""
        if isinstance(outcome, SetTitle):
            new_title = " ".join(outcome.title.split())
        if not new_title and not isinstance(outcome, KeepTitle):
            self._fail(key, stage)
            return False
        if new_title in ("", expected):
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
            self._fail(key, stage)
            return False
        with self._lock:
            self._backoff.pop(key, None)
        return applied

    def _fail(self, key: _Key, stage: int) -> None:
        """Back off without consuming the milestone."""
        with self._lock:
            prev = self._backoff.get(key)
            failures = prev[1] + 1 if prev is not None and prev[0] == stage else 1
            delay = min(
                _BACKOFF_SECONDS * 2 ** min(failures - 1, 6), _MAX_BACKOFF_SECONDS
            )
            self._backoff[key] = (stage, failures, self._clock() + delay)

    def _forget(self, key: _Key) -> None:
        if self._backoff:
            self._backoff.pop(key, None)
        if self._activity:
            self._activity.pop(key, None)
        if self._bad_logs:
            self._bad_logs.pop(f"{key[0]}/{key[1]}", None)

    def _prune(self, seen: set[_Key]) -> None:
        keep = seen | self._in_flight if self._in_flight else seen
        for cache in (self._activity, self._backoff):
            if cache:
                for key in cache.keys() - keep:
                    del cache[key]
        if self._bad_logs or self._bad_files:
            contexts = {f"{p}/{t}" for p, t in keep}
            for context in self._bad_logs.keys() - contexts:
                del self._bad_logs[context]
            self._bad_files.intersection_update(contexts)

    def _collect_eligible(self) -> tuple[set[_Key], list[_Eligible]]:
        use_fast = _is_default_core_method(self._core, "scan_threads", _CORE_SCAN)
        try:
            if use_fast:
                scanned: Sequence[tuple[str, str, object]] = (
                    self._core.scan_title_states(project_filter=self._project_filter)
                )
            else:
                scanned = self._core.scan_threads(project_filter=self._project_filter)
        except OSError as exc:
            self._report_error("scan", exc)
            return set(), []
        seen: set[_Key] = set()
        eligible: list[_Eligible] = []
        add_seen = seen.add
        add_elig = eligible.append
        bad_files = self._bad_files
        in_flight = self._in_flight
        max_m = self._milestones[-1]
        for project, thread_id, item in scanned:
            if not thread_id and isinstance(item, Exception):
                self._report_error(project, item)
                continue
            key = (project, thread_id)
            add_seen(key)
            if isinstance(item, Exception):
                context = f"{project}/{thread_id}"
                if context not in bad_files:
                    bad_files.add(context)
                    self._report_error(context, item)
                continue
            if bad_files:
                bad_files.discard(f"{project}/{thread_id}")
            if key in in_flight:
                continue
            if use_fast:
                status, auto, title = cast(TitleState, item)
                tid, okey = thread_id, key
            else:
                t = cast(Thread, item)
                tid, status, auto, title = t.id, t.status, t.title_auto, t.title
                okey = key if tid == thread_id else (project, tid)
            if status != "open" or auto is None or auto >= max_m:
                self._forget(okey)
                continue
            add_elig((project, tid, title, auto))
        return seen, eligible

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
