"""Durable atomic file writes and torn-tail-safe line log I/O."""

from __future__ import annotations

import contextlib
import logging
import os
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

_SCAN_CHUNK_BYTES = 4096

__all__ = ["append_line", "atomic_write_text", "fsync_dir", "read_lines"]


def fsync_dir(path: str | Path) -> None:
    """Flush directory entries for `path` to durable storage."""
    dir_fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def atomic_write_text(
    path: str | Path,
    text: str,
    *,
    prefix: str | None = None,
    encoding: str = "utf-8",
) -> None:
    """Atomically write `text` to `path` with file and parent-directory `fsync`."""
    target = Path(path)
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp_prefix = f".{target.name}." if prefix is None else prefix
    fd, tmp_name = tempfile.mkstemp(dir=parent, prefix=tmp_prefix)
    try:
        try:
            with os.fdopen(fd, "w", encoding=encoding, closefd=False) as handle:
                handle.write(text)
                handle.flush()
                os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_name, target)
        fsync_dir(parent)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def read_lines(path: str | Path) -> list[str]:
    """Read newline-terminated UTF-8 lines, dropping at most one unterminated EOF tail."""
    target = Path(path)
    try:
        handle = target.open("rb")
    except FileNotFoundError:
        return []
    lines: list[str] = []
    with handle:
        for raw in handle:
            if not raw.endswith(b"\n"):
                logger.warning(
                    "Dropping unterminated trailing fragment in %s (%d bytes)",
                    target,
                    len(raw),
                )
                break
            lines.append(raw[:-1].decode("utf-8"))
    return lines


def _find_last_newline_end(fd: int, size: int) -> int:
    """Return byte offset right after the last `\\n` before `size`, or 0 if none."""
    pos = size
    while pos > 0:
        start = max(0, pos - _SCAN_CHUNK_BYTES)
        os.lseek(fd, start, os.SEEK_SET)
        chunk = os.read(fd, pos - start)
        if not chunk:
            break
        nl = chunk.rfind(b"\n")
        if nl != -1:
            return start + nl + 1
        pos = start
    return 0


def _write_all(fd: int, payload: bytes) -> None:
    view = memoryview(payload)
    written = 0
    while written < len(view):
        written += os.write(fd, view[written:])


def append_line(path: str | Path, line: str) -> None:
    """Append one `\\n`-terminated UTF-8 line, truncating any torn tail first + `fsync`."""
    if not isinstance(line, str):
        raise TypeError("line must be a string")
    if "\n" in line:
        raise ValueError("line must not contain newline characters")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    existed = target.exists()
    payload = (line + "\n").encode("utf-8")
    fd = os.open(target, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        size = os.lseek(fd, 0, os.SEEK_END)
        if size > 0:
            os.lseek(fd, size - 1, os.SEEK_SET)
            last = os.read(fd, 1)
            if last != b"\n":
                truncate_to = _find_last_newline_end(fd, size)
                logger.warning(
                    "Truncating %d-byte torn tail in %s before append",
                    size - truncate_to,
                    target,
                )
                os.ftruncate(fd, truncate_to)
                os.lseek(fd, truncate_to, os.SEEK_SET)
        _write_all(fd, payload)
        os.fsync(fd)
    finally:
        os.close(fd)
    if not existed:
        fsync_dir(target.parent)
