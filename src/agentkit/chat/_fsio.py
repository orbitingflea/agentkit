"""Durable atomic file writes and torn-tail-safe line log I/O."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from agentkit._slots import atomic_write_bytes, fsync_dir, last_line_end

logger = logging.getLogger(__name__)

__all__ = ["append_line", "atomic_write_text", "fsync_dir", "read_lines"]


def atomic_write_text(
    path: str | Path,
    text: str,
    *,
    prefix: str | None = None,
) -> None:
    """Atomically write UTF-8 `text` to `path` with file and parent-directory `fsync`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(target, text.encode("utf-8"), prefix=prefix, sync_dir=False)
    fsync_dir(target.parent)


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
        truncate_to = last_line_end(fd)
        if truncate_to < size:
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
