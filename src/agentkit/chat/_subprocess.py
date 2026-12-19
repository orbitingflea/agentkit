"""Shared subprocess framing, stderr capture, pipe drain, and process-group teardown."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import os
import select
import signal
import subprocess
import time
from collections import deque
from collections.abc import Callable
from typing import Any, Self

from agentkit.chat._validate import positive_int

READ_CHUNK_BYTES = 16 * 1024
_DEFAULT_MAX_STDERR_LINE_BYTES = 4096
_DEFAULT_STDERR_TAIL_LINES = 20
_DEFAULT_MAX_LOG_LINE_CHARS = 200
_DEFAULT_MAX_STDERR_CHARS = 2000

__all__ = [
    "READ_CHUNK_BYTES",
    "LineFramer",
    "ProcessExitProbe",
    "StderrTail",
    "clip_text",
    "drain_nonblocking",
    "has_other_group_members",
    "kill_group",
    "kill_process_tree",
    "read_nonblocking",
    "teardown_process_group",
    "terminate_async_group",
]


def clip_text(text: str, limit: int) -> str:
    """Truncate `text` to at most `limit` characters with an ASCII ellipsis."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit] if limit <= 3 else text[: limit - 3].rstrip() + "..."


class LineFramer:
    """Bounded byte-stream line splitter discarding oversized lines through `\\n`."""

    def __init__(
        self, max_bytes: int, *, on_overflow: Callable[[], None] | None = None
    ) -> None:
        self._max_bytes = positive_int(max_bytes, "max_bytes")
        self._on_overflow = on_overflow
        self._buf = bytearray()
        self._discarding = False

    def feed(self, chunk: bytes) -> list[bytes]:
        lines: list[bytes] = []
        pos = 0
        end = len(chunk)
        while pos < end:
            nl = chunk.find(b"\n", pos)
            if self._discarding:
                if nl == -1:
                    pos = end
                else:
                    self._discarding = False
                    pos = nl + 1
                continue
            if nl == -1:
                if len(self._buf) + (end - pos) > self._max_bytes:
                    self._buf.clear()
                    self._discarding = True
                    if self._on_overflow is not None:
                        self._on_overflow()
                else:
                    self._buf.extend(chunk[pos:])
                pos = end
            else:
                if len(self._buf) + (nl - pos) > self._max_bytes:
                    self._buf.clear()
                    if self._on_overflow is not None:
                        self._on_overflow()
                else:
                    if self._buf:
                        self._buf.extend(chunk[pos:nl])
                        lines.append(bytes(self._buf))
                        self._buf.clear()
                    else:
                        lines.append(chunk[pos:nl])
                pos = nl + 1
        return lines

    def finish(self) -> bytes | None:
        if self._discarding or not self._buf:
            self._buf.clear()
            self._discarding = False
            return None
        raw = bytes(self._buf)
        self._buf.clear()
        return raw


class StderrTail:
    """Bounded stderr collector retaining the last clipped diagnostic lines."""

    def __init__(
        self,
        *,
        max_lines: int = _DEFAULT_STDERR_TAIL_LINES,
        max_line_bytes: int = _DEFAULT_MAX_STDERR_LINE_BYTES,
        max_line_chars: int = _DEFAULT_MAX_LOG_LINE_CHARS,
        max_chars: int = _DEFAULT_MAX_STDERR_CHARS,
    ) -> None:
        self._lines: deque[str] = deque(maxlen=positive_int(max_lines, "max_lines"))
        self._max_line_bytes = positive_int(max_line_bytes, "max_line_bytes")
        self._max_line_chars = positive_int(max_line_chars, "max_line_chars")
        self._max_chars = positive_int(max_chars, "max_chars")
        self._buf = bytearray()
        self._truncating = False

    def feed(self, chunk: bytes) -> None:
        pos = 0
        end = len(chunk)
        while pos < end:
            nl = chunk.find(b"\n", pos)
            seg_end = end if nl == -1 else nl
            if not self._truncating:
                room = self._max_line_bytes - len(self._buf)
                if seg_end - pos > room:
                    self._buf.extend(chunk[pos : pos + room])
                    self._truncating = True
                else:
                    self._buf.extend(chunk[pos:seg_end])
            if nl != -1:
                self._emit_line()
                pos = nl + 1
            else:
                pos = end

    def finish(self) -> str:
        if self._buf:
            self._emit_line()
        return clip_text("\n".join(self._lines).strip(), self._max_chars)

    def _emit_line(self) -> None:
        text = self._buf.decode("utf-8", errors="replace").rstrip("\r\n")
        self._lines.append(clip_text(text, self._max_line_chars))
        self._buf.clear()
        self._truncating = False


def read_nonblocking(fd: int, size: int = READ_CHUNK_BYTES) -> bytes | None:
    """Read up to `size` bytes from non-blocking `fd`; `None` on EAGAIN, `b''` on EOF."""
    try:
        return os.read(fd, size)
    except BlockingIOError:
        return None
    except OSError:
        return b""


def drain_nonblocking(
    fd: int, limit: int, *, chunk_size: int = READ_CHUNK_BYTES
) -> bytes:
    """Drain up to `limit` immediately available bytes from non-blocking `fd`."""
    chunks: list[bytes] = []
    remaining = limit
    while remaining > 0:
        chunk = read_nonblocking(fd, min(chunk_size, remaining))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def kill_group(pgid: int, sig: int) -> bool:
    """Send `sig` to process group `pgid`; return whether delivery succeeded."""
    try:
        os.killpg(pgid, sig)
        return True
    except (AttributeError, ProcessLookupError, OSError):
        return False


def kill_process_tree(proc: subprocess.Popen[Any], sig: int = signal.SIGKILL) -> bool:
    """Signal `proc`'s process group, falling back to signaling `proc` directly."""
    if proc.returncode is not None:
        return False
    if kill_group(proc.pid, sig):
        return True
    try:
        if sig == signal.SIGKILL:
            proc.kill()
        else:
            proc.send_signal(sig)
        return True
    except OSError:
        return False


async def terminate_async_group(
    proc: asyncio.subprocess.Process, *, grace: float = 1.0
) -> None:
    """SIGTERM `proc`'s process group, escalating to SIGKILL after `grace` seconds."""

    def send(sig: signal.Signals) -> None:
        if proc.returncode is not None:
            return
        if not kill_group(proc.pid, sig):
            with contextlib.suppress(ProcessLookupError, OSError):
                (proc.kill if sig == signal.SIGKILL else proc.terminate)()

    send(signal.SIGTERM)
    cancelled: asyncio.CancelledError | None = None
    try:
        await asyncio.wait_for(proc.wait(), timeout=grace)
        return
    except asyncio.CancelledError as exc:
        cancelled = exc
    except TimeoutError:
        pass
    send(signal.SIGKILL)
    try:
        await asyncio.wait_for(proc.wait(), timeout=grace)
    except TimeoutError:
        pass
    except asyncio.CancelledError as exc:
        if cancelled is None:
            cancelled = exc
    if cancelled is not None:
        raise cancelled


def _has_waitid_wnowait() -> bool:
    return (
        getattr(os, "waitid", None) is not None
        and getattr(os, "P_PID", None) is not None
        and getattr(os, "WEXITED", None) is not None
        and getattr(os, "WNOHANG", None) is not None
        and getattr(os, "WNOWAIT", None) is not None
    )


def _proc_exited_via_waitid(pid: int) -> bool | None:
    waitid: Any = getattr(os, "waitid", None)
    p_pid: Any = getattr(os, "P_PID", None)
    wexited: Any = getattr(os, "WEXITED", None)
    wnohang: Any = getattr(os, "WNOHANG", None)
    wnowait: Any = getattr(os, "WNOWAIT", None)
    if None in (waitid, p_pid, wexited, wnohang, wnowait):
        return None
    try:
        return waitid(p_pid, pid, wexited | wnohang | wnowait) is not None
    except ChildProcessError:
        return True
    except InterruptedError:
        return False
    except OSError as exc:
        if exc.errno in (errno.ENOSYS, errno.EPERM, errno.EINVAL):
            return None
        return False


def _proc_exited_via_procfs(pid: int) -> bool | None:
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as fh:
            stat = fh.read()
    except FileNotFoundError:
        return True if os.path.exists("/proc/self/stat") else None
    except OSError:
        return None
    _, sep, rest = stat.rpartition(")")
    if not sep:
        return None
    fields = rest.lstrip()
    if not fields:
        return None
    return fields[0] in ("Z", "X", "x")


def has_other_group_members(pgid: int, leader_pid: int) -> bool:
    """Return whether any non-leader process may still belong to `pgid`.

    When `/proc` is unavailable (non-Linux POSIX hosts), falls back to probing
    whether `pgid` still exists so teardown waits for grace and escalates to
    `SIGKILL` instead of assuming descendants are gone.
    """
    try:
        entries = os.scandir("/proc")
    except OSError:
        return kill_group(pgid, 0)
    with entries:
        for entry in entries:
            name = entry.name
            if not name.isdigit():
                continue
            pid = int(name)
            if pid == leader_pid:
                continue
            try:
                if os.getpgid(pid) == pgid:
                    return True
            except OSError:
                continue
    return False


class ProcessExitProbe:
    """Detect leader exit without reaping whenever the OS offers a non-reaping probe."""

    def __init__(
        self,
        proc: subprocess.Popen[Any],
        *,
        reap_poll: Callable[[subprocess.Popen[Any]], bool] | None = None,
    ) -> None:
        self._proc = proc
        self._reap_poll = reap_poll
        self._exited = proc.returncode is not None
        self._kq: Any = None
        self._kq_note_exit = 0
        self._kq_checked = False
        if not self._exited and not _has_waitid_wnowait():
            self._init_kqueue()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        kq = self._kq
        if kq is not None:
            self._kq = None
            with contextlib.suppress(OSError):
                kq.close()

    def _init_kqueue(self) -> None:
        self._kq_checked = True
        kqueue: Any = getattr(select, "kqueue", None)
        kevent: Any = getattr(select, "kevent", None)
        filter_proc: Any = getattr(select, "KQ_FILTER_PROC", None)
        ev_add: Any = getattr(select, "KQ_EV_ADD", None)
        ev_oneshot: Any = getattr(select, "KQ_EV_ONESHOT", None)
        note_exit: Any = getattr(select, "KQ_NOTE_EXIT", None)
        if None in (kqueue, kevent, filter_proc, ev_add, ev_oneshot, note_exit):
            return
        ev_error: Any = getattr(select, "KQ_EV_ERROR", 0)
        try:
            kq: Any = kqueue()
        except OSError:
            return
        try:
            event = kevent(
                self._proc.pid,
                filter=filter_proc,
                flags=ev_add | ev_oneshot,
                fflags=note_exit,
            )
            triggered = kq.control([event], 1, 0)
        except ProcessLookupError:
            with contextlib.suppress(OSError):
                kq.close()
            self._exited = True
            return
        except OSError:
            with contextlib.suppress(OSError):
                kq.close()
            return
        for item in triggered:
            if ev_error and (item.flags & ev_error):
                if item.data == 0:
                    continue
                with contextlib.suppress(OSError):
                    kq.close()
                if item.data == errno.ESRCH:
                    self._exited = True
                return
            if item.fflags & note_exit:
                with contextlib.suppress(OSError):
                    kq.close()
                self._exited = True
                return
        self._kq = kq
        self._kq_note_exit = note_exit

    def _check_nonreaping(self) -> bool | None:
        if self._exited or self._proc.returncode is not None:
            self._exited = True
            return True
        via_waitid = _proc_exited_via_waitid(self._proc.pid)
        if via_waitid is not None:
            if via_waitid:
                self._exited = True
            return via_waitid
        if not self._kq_checked:
            self._init_kqueue()
            if self._exited:
                return True
        if self._kq is not None:
            try:
                triggered = self._kq.control(None, 1, 0)
            except ProcessLookupError:
                self.close()
                self._exited = True
                return True
            except OSError:
                self.close()
            else:
                if any(item.fflags & self._kq_note_exit for item in triggered):
                    self.close()
                    self._exited = True
                    return True
                return False
        via_procfs = _proc_exited_via_procfs(self._proc.pid)
        if via_procfs is not None:
            if via_procfs:
                self._exited = True
            return via_procfs
        return None

    def exited(self) -> bool:
        """Return whether the process has exited, using `reap_poll` as last resort."""
        result = self._check_nonreaping()
        if result is not None:
            return result
        if self._reap_poll is not None and self._reap_poll(self._proc):
            self._exited = True
            return True
        return False

    def exited_nonreaping(self) -> bool:
        """Return True only if non-reaping probes confirm the leader has exited."""
        return self._check_nonreaping() is True


def teardown_process_group(
    proc: subprocess.Popen[Any],
    pgid: int,
    probe: ProcessExitProbe,
    *,
    term_grace: float = 2.0,
    kill_grace: float = 0.5,
    before_wait: Callable[[], None] | None = None,
) -> int:
    """SIGTERM then SIGKILL `pgid` without reaping until descendants clear, then wait."""
    try:
        if proc.returncode is None:
            kill_group(pgid, signal.SIGTERM)
            exited = probe.exited_nonreaping()
            if not exited and not kill_group(pgid, 0):
                with contextlib.suppress(OSError):
                    proc.terminate()
            deadline = time.monotonic() + term_grace
            group_clear = False
            while True:
                if not exited:
                    exited = probe.exited_nonreaping()
                if exited and not has_other_group_members(pgid, proc.pid):
                    group_clear = True
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(0.02, remaining))
            if not group_clear and proc.returncode is None:
                killed_group = kill_group(pgid, signal.SIGKILL)
                if not exited and not killed_group:
                    with contextlib.suppress(OSError):
                        proc.kill()
                kill_deadline = time.monotonic() + kill_grace
                while time.monotonic() < kill_deadline:
                    if not exited:
                        exited = probe.exited_nonreaping()
                    if exited and not has_other_group_members(pgid, proc.pid):
                        break
                    time.sleep(0.01)
    finally:
        if before_wait is not None:
            before_wait()
    return proc.wait()
