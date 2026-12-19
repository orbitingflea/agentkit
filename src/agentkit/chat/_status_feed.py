"""Supervised JSONL status-feed watcher forwarding display status to `Core`."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import selectors
import signal
import subprocess
import threading
import time
from collections.abc import Sequence
from typing import Self

from agentkit.chat._core import Core
from agentkit.chat._subprocess import (
    READ_CHUNK_BYTES,
    LineFramer,
    ProcessExitProbe,
    StderrTail,
    clip_text,
    drain_nonblocking,
    kill_group,
    read_nonblocking,
    teardown_process_group,
)
from agentkit.chat._validate import command as validate_command
from agentkit.chat._validate import seconds as validate_seconds

logger = logging.getLogger(__name__)

DEFAULT_STARTUP_TIMEOUT = 10.0
DEFAULT_RESTART_DELAY = 1.0
DEFAULT_MAX_RESTART_DELAY = 30.0

_TERM_GRACE_SECONDS = 2.0
_POLL_INTERVAL = 0.05
_MAX_LINE_BYTES = 1024 * 1024
_MAX_DRAIN_BYTES = 64 * 1024
_MAX_LOG_LINE_CHARS = 200


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _parse_snapshot(raw: bytes) -> dict[str, str] | None:
    try:
        line = raw.decode("utf-8")
        parsed = json.loads(line, object_pairs_hook=_no_duplicate_keys)
    except (ValueError, RecursionError):
        return None
    if not isinstance(parsed, dict):
        return None
    snapshot: dict[str, str] = {}
    for key, value in parsed.items():
        if not isinstance(key, str) or not key:
            return None
        if not isinstance(value, str) or not value:
            return None
        snapshot[key] = value
    return snapshot


class StatusFeedWatcher:
    """Supervise a JSONL status-feed command and push thread statuses to `Core`.

    Each stdout line must be a JSON object mapping non-empty `thread_id` strings
    to non-empty `status` strings representing a complete authoritative snapshot.
    """

    def __init__(
        self,
        core: Core,
        command: Sequence[str],
        *,
        startup_timeout: float = DEFAULT_STARTUP_TIMEOUT,
        restart_delay: float = DEFAULT_RESTART_DELAY,
        max_restart_delay: float = DEFAULT_MAX_RESTART_DELAY,
    ) -> None:
        self._core = core
        self._command = validate_command(command, "command")
        self._startup_timeout = validate_seconds(startup_timeout, "startup_timeout")
        self._restart_delay = validate_seconds(restart_delay, "restart_delay")
        self._max_restart_delay = validate_seconds(
            max_restart_delay, "max_restart_delay"
        )
        if self._max_restart_delay < self._restart_delay:
            raise ValueError("max_restart_delay must be >= restart_delay")
        self._state_lock = threading.Lock()
        self._proc_lock = threading.Lock()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._started_ok = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._pgid: int | None = None
        self._thread: threading.Thread | None = None
        self._startup_error: RuntimeError | None = None
        self._last_stderr = ""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def start(self) -> None:
        """Start the supervisor thread and wait for the first valid snapshot."""
        with self._state_lock:
            if self._stop.is_set():
                raise RuntimeError("StatusFeedWatcher is closed")
            if self._thread is not None:
                raise RuntimeError("StatusFeedWatcher already started")
            thread = threading.Thread(
                target=self._run,
                name="agentkit-chat-status-feed-watcher",
                daemon=True,
            )
            self._thread = thread
            thread.start()

        if not self._ready.wait(timeout=self._startup_timeout):
            self.close()
            if self._startup_error is not None:
                raise self._startup_error
            detail = f": {self._last_stderr}" if self._last_stderr else ""
            raise RuntimeError(
                f"status feed did not emit a valid snapshot within "
                f"{self._startup_timeout:g}s{detail}"
            )
        if not self._started_ok:
            err = self._startup_error
            self.close()
            if err is not None:
                raise err
            raise RuntimeError("StatusFeedWatcher closed before first valid snapshot")

    def _signal_active_group(self, sig: int) -> None:
        with self._proc_lock:
            proc = self._proc
            pgid = self._pgid
            if proc is not None and pgid is not None and proc.returncode is None:
                kill_group(pgid, sig)

    def _poll_proc_locked(self, proc: subprocess.Popen[bytes]) -> bool:
        with self._proc_lock:
            if proc.poll() is None:
                return False
            if self._proc is proc:
                self._proc = None
                self._pgid = None
            return True

    def close(self) -> None:
        """Stop supervising, terminate the active process group, and join thread."""
        self._stop.set()
        self._ready.set()
        self._signal_active_group(signal.SIGTERM)
        with self._state_lock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=_TERM_GRACE_SECONDS + 0.5)
            if thread.is_alive():
                self._signal_active_group(signal.SIGKILL)
                thread.join()

    def _run(self) -> None:
        try:
            self._supervise()
        finally:
            self._ready.set()

    def _supervise(self) -> None:
        initialized = False
        delay = self._restart_delay

        while not self._stop.is_set():
            proc = self._spawn(initialized)
            if proc is None:
                if not initialized:
                    return
                if self._stop.wait(delay):
                    return
                delay = min(delay * 2, self._max_restart_delay)
                continue

            rc, initialized, healthy_uptime, startup_failed, stderr_tail = (
                self._consume(proc, initialized)
            )

            if startup_failed or self._stop.is_set():
                return

            if not initialized:
                detail = f": {stderr_tail}" if stderr_tail else ""
                self._startup_error = RuntimeError(
                    f"status feed exited with code {rc} before emitting "
                    f"a valid snapshot{detail}"
                )
                self._ready.set()
                return

            if healthy_uptime >= self._max_restart_delay:
                delay = self._restart_delay

            if stderr_tail:
                logger.warning(
                    "Status feed exited unexpectedly (code %s); restarting in %.1fs; stderr:\n%s",
                    rc,
                    delay,
                    stderr_tail,
                )
            else:
                logger.warning(
                    "Status feed exited unexpectedly (code %s); restarting in %.1fs",
                    rc,
                    delay,
                )
            if self._stop.wait(delay):
                return
            delay = min(delay * 2, self._max_restart_delay)

    def _consume(
        self, proc: subprocess.Popen[bytes], initialized: bool
    ) -> tuple[int, bool, float, bool, str]:
        assert proc.stdout is not None and proc.stderr is not None
        pgid = proc.pid
        stdout_fd = proc.stdout.fileno()
        stderr_fd = proc.stderr.fileno()
        os.set_blocking(stdout_fd, False)
        os.set_blocking(stderr_fd, False)

        framer = LineFramer(
            _MAX_LINE_BYTES,
            on_overflow=lambda: logger.warning(
                "Ignoring oversized status feed line (>%d bytes)", _MAX_LINE_BYTES
            ),
        )
        stderr_tail = StderrTail()
        healthy_since: float | None = None
        last_alive: float | None = None
        startup_failed = False
        stdout_eof = False
        stderr_eof = False
        probe = ProcessExitProbe(proc, reap_poll=self._poll_proc_locked)

        def handle_line(raw: bytes) -> None:
            nonlocal initialized, healthy_since, last_alive, startup_failed
            snapshot = _parse_snapshot(raw)
            if snapshot is None:
                logger.warning(
                    "Ignoring malformed status feed line: %r",
                    clip_text(
                        raw.decode("utf-8", errors="replace").strip(),
                        _MAX_LOG_LINE_CHARS,
                    ),
                )
                return
            if not self._apply_snapshot(snapshot, initialized=initialized):
                if not initialized:
                    startup_failed = True
                return
            if healthy_since is None:
                healthy_since = time.monotonic()
                if not self._stop.is_set() and not probe.exited():
                    last_alive = healthy_since
            if not initialized:
                initialized = True
                self._started_ok = True
                self._ready.set()

        try:
            with selectors.DefaultSelector() as sel:
                sel.register(stdout_fd, selectors.EVENT_READ, "stdout")
                sel.register(stderr_fd, selectors.EVENT_READ, "stderr")
                while not self._stop.is_set() and not startup_failed:
                    events = sel.select(timeout=_POLL_INTERVAL)
                    for key, _ in events:
                        if key.data == "stdout":
                            chunk = read_nonblocking(stdout_fd, READ_CHUNK_BYTES)
                            if chunk == b"":
                                sel.unregister(stdout_fd)
                                stdout_eof = True
                            elif chunk is not None:
                                for line in framer.feed(chunk):
                                    handle_line(line)
                                    if self._stop.is_set() or startup_failed:
                                        break
                        else:
                            chunk = read_nonblocking(stderr_fd, READ_CHUNK_BYTES)
                            if chunk == b"":
                                sel.unregister(stderr_fd)
                                stderr_eof = True
                            elif chunk is not None:
                                stderr_tail.feed(chunk)
                    if (
                        self._stop.is_set()
                        or startup_failed
                        or stdout_eof
                        or probe.exited()
                    ):
                        break
                    if healthy_since is not None:
                        last_alive = time.monotonic()

            if not self._stop.is_set() and not startup_failed:
                if not stdout_eof:
                    drained = drain_nonblocking(stdout_fd, _MAX_DRAIN_BYTES)
                    if drained:
                        for line in framer.feed(drained):
                            handle_line(line)
                            if self._stop.is_set() or startup_failed:
                                break
                if not self._stop.is_set() and not startup_failed:
                    tail_line = framer.finish()
                    if tail_line is not None:
                        handle_line(tail_line)

            if not stderr_eof:
                drained_err = drain_nonblocking(stderr_fd, _MAX_DRAIN_BYTES)
                if drained_err:
                    stderr_tail.feed(drained_err)
        finally:
            healthy_uptime = (
                0.0
                if healthy_since is None or last_alive is None
                else max(0.0, last_alive - healthy_since)
            )
            with contextlib.suppress(OSError, ValueError):
                proc.stdout.close()
            with contextlib.suppress(OSError, ValueError):
                proc.stderr.close()
            try:
                rc = self._teardown_group(proc, pgid, probe)
            finally:
                probe.close()
            err_text = stderr_tail.finish()
            self._last_stderr = err_text

        return rc, initialized, healthy_uptime, startup_failed, err_text

    def _apply_snapshot(self, snapshot: dict[str, str], *, initialized: bool) -> bool:
        try:
            self._core.sync_display_statuses(snapshot, fail_fast=not initialized)
        except Exception as exc:
            if not initialized:
                self._startup_error = RuntimeError(
                    f"failed to apply initial status snapshot: {exc}"
                )
                self._ready.set()
                return False
            logger.exception("Failed to sync status feed snapshot")
            return False
        return True

    def _spawn(self, initialized: bool) -> subprocess.Popen[bytes] | None:
        with self._proc_lock:
            if self._stop.is_set():
                return None
            try:
                proc = subprocess.Popen(
                    list(self._command),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                    start_new_session=True,
                )
            except (OSError, ValueError) as exc:
                if not initialized:
                    self._startup_error = RuntimeError(
                        f"failed to start status feed: {exc}"
                    )
                    self._ready.set()
                else:
                    logger.warning("Failed to restart status feed: %s", exc)
                return None
            self._proc = proc
            self._pgid = proc.pid
            return proc

    def _teardown_group(
        self,
        proc: subprocess.Popen[bytes],
        pgid: int,
        probe: ProcessExitProbe,
    ) -> int:
        def clear_active() -> None:
            with self._proc_lock:
                if self._proc is proc:
                    self._proc = None
                    self._pgid = None

        return teardown_process_group(
            proc,
            pgid,
            probe,
            term_grace=_TERM_GRACE_SECONDS,
            before_wait=clear_active,
        )


__all__ = [
    "DEFAULT_MAX_RESTART_DELAY",
    "DEFAULT_RESTART_DELAY",
    "DEFAULT_STARTUP_TIMEOUT",
    "StatusFeedWatcher",
]
