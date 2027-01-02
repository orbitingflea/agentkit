"""Locked slot files that limit concurrent work, and safe opens of private files."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import os
import random
import stat
import tempfile
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

_CHUNK_BYTES = 4096
_SAFE_FLAGS = os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


@dataclass
class SlotLease:
    """A held slot, or slot -1 when no slot is needed or usable."""

    slot: int
    cap: int
    wait_ms: int
    _fd: int | None = None
    error: str | None = None

    def release(self) -> None:
        """Unlock and close the slot file. A second call does nothing."""
        fd, self._fd = self._fd, None
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def clear_mtime(self) -> None:
        """Reset the locked slot file's modification time to the epoch."""
        if self._fd is not None:
            os.utime(self._fd, (0, 0))


def open_private_file(path: Path) -> int:
    """Open a regular file for reading and writing with mode 0600, or create it."""
    try:
        fd = os.open(path, os.O_CREAT | os.O_RDWR | _SAFE_FLAGS, 0o600)
    except PermissionError:
        ro_fd = os.open(path, os.O_RDONLY | _SAFE_FLAGS)
        try:
            if not stat.S_ISREG(os.fstat(ro_fd).st_mode):
                raise
            os.fchmod(ro_fd, 0o600)
        finally:
            os.close(ro_fd)
        fd = os.open(path, os.O_RDWR | _SAFE_FLAGS)
    try:
        mode = os.fstat(fd).st_mode
        if not stat.S_ISREG(mode):
            raise OSError(errno.EINVAL, "must be a regular file", str(path))
        if mode & 0o600 != 0o600:
            os.fchmod(fd, 0o600)
    except BaseException:
        os.close(fd)
        raise
    return fd


def fsync_dir(directory: str | Path) -> None:
    """Fsync a directory descriptor so renames, links, and unlinks survive power loss."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(directory, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(
    path: Path,
    data: bytes,
    *,
    tmp_dir: Path | None = None,
    prefix: str | None = None,
    mode: int | None = None,
    create_only: bool = False,
) -> None:
    """Write `data` to a temp file, fsync it, and replace (or link) into `path`."""
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}." if prefix is None else prefix,
        dir=path.parent if tmp_dir is None else tmp_dir,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(tmp_path, mode)
        if create_only:
            os.link(tmp_path, path)
            tmp_path.unlink(missing_ok=True)
        else:
            os.replace(tmp_path, path)
        fsync_dir(path.parent)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def last_line_end(fd: int) -> int:
    """Return the offset after the last newline of an open file, or 0."""
    pos = os.fstat(fd).st_size
    while pos > 0:
        start = max(0, pos - _CHUNK_BYTES)
        newline = os.pread(fd, pos - start, start).rfind(b"\n")
        if newline >= 0:
            return start + newline + 1
        pos = start
    return 0


def ensure_slots_dir(slots_dir: Path) -> None:
    """Create `slots_dir` (0700) if missing and verify it is a real directory."""
    with contextlib.suppress(FileExistsError):
        slots_dir.mkdir(mode=0o700, parents=True)
    if not stat.S_ISDIR(os.lstat(slots_dir).st_mode):
        raise NotADirectoryError(
            errno.ENOTDIR, "slots path is a symlink or not a directory", str(slots_dir)
        )
    os.chmod(slots_dir, 0o700)


def try_acquire_slot(
    slots_dir: Path, cap: int, *, order: Iterable[int] | None = None
) -> SlotLease | None:
    """Lock one free slot file. None means all slots are busy; no usable slot raises."""
    if cap <= 0:
        return SlotLease(slot=-1, cap=0, wait_ms=0)
    ensure_slots_dir(slots_dir)
    is_busy = False
    last_err: OSError | None = None
    for slot in range(cap) if order is None else order:
        try:
            fd = open_private_file(slots_dir / f"slot-{slot}.lock")
        except OSError as exc:
            last_err = exc
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if isinstance(exc, BlockingIOError):
                is_busy = True
            else:
                last_err = exc
            continue
        return SlotLease(slot=slot, cap=cap, wait_ms=0, _fd=fd)
    if last_err is not None and not is_busy:
        raise last_err
    return None


def acquire_slot_blocking(
    slots_dir: Path, cap: int, *, poll_interval: float = 0.25
) -> SlotLease:
    """Wait until one slot file is free. Raise OSError when no slot file is usable."""
    interval = max(0.01, float(poll_interval))
    t0 = time.monotonic()
    while (lease := try_acquire_slot(slots_dir, cap)) is None:
        time.sleep(interval * random.uniform(0.8, 1.2))
    if cap > 0:
        lease.wait_ms = int((time.monotonic() - t0) * 1000)
    return lease
