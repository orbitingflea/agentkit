"""Shared subprocess framing, stderr capture, pipe drain, and process-group teardown."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import subprocess
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from agentkit.chat._validate import positive_int

READ_CHUNK_BYTES = 16 * 1024
_DEFAULT_MAX_STDERR_LINE_BYTES = 4096
_DEFAULT_STDERR_TAIL_LINES = 20
_DEFAULT_MAX_LOG_LINE_CHARS = 200
_DEFAULT_MAX_STDERR_CHARS = 2000

__all__ = [
    "READ_CHUNK_BYTES",
    "LineFramer",
    "StderrTail",
    "clip_text",
    "drain_nonblocking",
    "has_other_group_members",
    "kill_group",
    "kill_process_tree",
    "leader_exited",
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


def leader_exited(proc: subprocess.Popen[Any]) -> bool:
    """Return whether `proc` has exited, without reaping it.

    An unreaped leader keeps its pid, so its group id stays safe to signal.
    """
    if proc.returncode is not None:
        return True
    flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
    try:
        return os.waitid(os.P_PID, proc.pid, flags) is not None
    except ChildProcessError:
        return True


def has_other_group_members(pgid: int, leader_pid: int) -> bool:
    """Return whether any non-leader process still belongs to `pgid`."""
    with os.scandir("/proc") as entries:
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


def teardown_process_group(
    proc: subprocess.Popen[Any],
    pgid: int,
    *,
    term_grace: float = 2.0,
    kill_grace: float = 0.5,
    before_wait: Callable[[], None] | None = None,
) -> int:
    """SIGTERM then SIGKILL `pgid` without reaping until descendants clear, then wait."""
    try:
        if proc.returncode is None:
            kill_group(pgid, signal.SIGTERM)
            exited = leader_exited(proc)
            if not exited and not kill_group(pgid, 0):
                with contextlib.suppress(OSError):
                    proc.terminate()
            deadline = time.monotonic() + term_grace
            group_clear = False
            while True:
                if not exited:
                    exited = leader_exited(proc)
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
                        exited = leader_exited(proc)
                    if exited and not has_other_group_members(pgid, proc.pid):
                        break
                    time.sleep(0.01)
    finally:
        if before_wait is not None:
            before_wait()
    return proc.wait()
