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
_MAX_STDERR_LINES = 20
_MAX_STDERR_LINE_BYTES = 4096
_MAX_STDERR_LINE_CHARS = 200
_MAX_STDERR_CHARS = 2000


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

    def __init__(self) -> None:
        self._lines: deque[str] = deque(maxlen=_MAX_STDERR_LINES)
        self._buf = bytearray()
        self._truncating = False

    def feed(self, chunk: bytes) -> None:
        pos = 0
        end = len(chunk)
        while pos < end:
            nl = chunk.find(b"\n", pos)
            seg_end = end if nl == -1 else nl
            if not self._truncating:
                room = _MAX_STDERR_LINE_BYTES - len(self._buf)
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
        return clip_text("\n".join(self._lines).strip(), _MAX_STDERR_CHARS)

    def _emit_line(self) -> None:
        text = self._buf.decode("utf-8", errors="replace").rstrip("\r\n")
        self._lines.append(clip_text(text, _MAX_STDERR_LINE_CHARS))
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


def drain_nonblocking(fd: int, limit: int) -> bytes:
    """Drain up to `limit` immediately available bytes from non-blocking `fd`."""
    chunks: list[bytes] = []
    remaining = limit
    while remaining > 0:
        chunk = read_nonblocking(fd, min(READ_CHUNK_BYTES, remaining))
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
    except OSError:
        return False


def kill_process_tree(proc: subprocess.Popen[Any]) -> bool:
    """Kill `proc`'s process group, falling back to killing `proc` directly."""
    if proc.returncode is not None:
        return False
    if kill_group(proc.pid, signal.SIGKILL):
        return True
    try:
        proc.kill()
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
            with contextlib.suppress(OSError):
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


def has_other_group_members(leader_pid: int) -> bool:
    """Return whether another process still belongs to the group of `leader_pid`."""
    with os.scandir("/proc") as entries:
        for entry in entries:
            name = entry.name
            if not name.isdigit():
                continue
            pid = int(name)
            if pid == leader_pid:
                continue
            try:
                if os.getpgid(pid) == leader_pid:
                    return True
            except OSError:
                continue
    return False


def teardown_process_group(
    proc: subprocess.Popen[Any],
    *,
    term_grace: float = 2.0,
    kill_grace: float = 0.5,
    before_wait: Callable[[], None] | None = None,
) -> int:
    """SIGTERM then SIGKILL `proc`'s group without reaping until it clears, then wait."""

    def clears(grace: float) -> bool:
        deadline = time.monotonic() + grace
        while not leader_exited(proc) or has_other_group_members(proc.pid):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.02, remaining))
        return True

    try:
        if proc.returncode is None:
            if not kill_group(proc.pid, signal.SIGTERM):
                with contextlib.suppress(OSError):
                    proc.terminate()
            if not clears(term_grace):
                if not kill_group(proc.pid, signal.SIGKILL):
                    with contextlib.suppress(OSError):
                        proc.kill()
                clears(kill_grace)
    finally:
        if before_wait is not None:
            before_wait()
    return proc.wait()
