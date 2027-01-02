"""Filesystem path helpers, regular-file I/O, atomic JSON writes, and timestamp clamping."""

from __future__ import annotations

import errno
import fcntl
import json
import os
import stat
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from operator import methodcaller
from pathlib import Path
from typing import Any, TypeGuard

from agentkit._numbers import finite_number

_MIN_EPOCH_S = 946_684_800.0
_MAX_EPOCH_S = 4_102_444_800.0
_OPEN_SAFE_FLAGS = os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC
_CREATE_EXCL_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _OPEN_SAFE_FLAGS


def home(var: str, default: str) -> Path:
    """The helper folder in an XDG base folder. The XDG standard says to ignore a relative value."""
    base = Path(os.environ.get(var, ""))
    return (base if base.is_absolute() else Path.home() / default) / "agentkit-helper"


def safe_repr(raw: Any) -> str:
    try:
        return repr(raw)[:100]
    except ValueError:
        return f"<{type(raw).__name__}>"


def open_regular(
    path: Path | str, flags: int, mode: int = 0o600, *, dir_fd: int | None = None
) -> tuple[int, os.stat_result]:
    """Open path non-blockingly without following symlinks and verify S_ISREG."""
    fd = os.open(path, flags | _OPEN_SAFE_FLAGS, mode, dir_fd=dir_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "not a regular file", str(path))
        return fd, st
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def try_lock(
    path: Path | str, mode: int, *, dir_fd: int | None = None
) -> Generator[bool]:
    """Lock a regular file, made if missing. Yield whether path still names the locked file."""
    fd = -1
    try:
        try:
            fd, st_fd = open_regular(
                path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, dir_fd=dir_fd
            )
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
            st_path = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
            got = (
                stat.S_ISREG(st_path.st_mode)
                and st_path.st_ino == st_fd.st_ino
                and st_path.st_dev == st_fd.st_dev
            )
        except OSError:
            got = False
        yield got
    finally:
        if fd >= 0:
            os.close(fd)


def read_regular_text(path: Path) -> str:
    """Read a regular UTF-8 text file via open_regular without leaking FDs."""
    fd, _ = open_regular(path, os.O_RDONLY)
    with open(fd, "rb") as fh:
        return fh.read().decode("utf-8")


def json_text(payload: Any) -> str:
    """Return the JSON text that a state file holds for this value."""
    return json.dumps(payload, default=methodcaller("to_dict"))


def atomic_write_json(path: Path, payload: Any) -> None:
    data = json_text(payload).encode("utf-8")
    tmp = path.parent / f".{path.name}.{os.getpid()}.{os.urandom(6).hex()}.tmp"
    fd = os.open(tmp, _CREATE_EXCL_FLAGS, 0o600)
    try:
        with open(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def is_int(val: Any) -> TypeGuard[int]:
    return isinstance(val, int) and not isinstance(val, bool)


def is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def finite_nonneg(val: Any) -> float | None:
    ts = finite_number(val)
    return ts if ts is not None and ts >= 0.0 else None


def clamp_past_ts(val: Any, now: float) -> float:
    ts = finite_nonneg(val)
    if ts is None:
        return 0.0
    return min(ts, now)


def clamp_deadline_ts(val: Any, now: float, max_horizon: float) -> float:
    ts = finite_nonneg(val)
    if ts is None or ts > now + max_horizon:
        return 0.0
    return ts


def parse_timestamp(raw: object) -> float | None:
    """Parse an ISO-8601 date-time string or epoch number into UTC epoch seconds."""
    if isinstance(raw, str):
        text = raw.strip()
        if not text or not any(ch in text for ch in ("T", "t", " ")):
            return None
        import datetime

        try:
            dt = datetime.datetime.fromisoformat(text)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.UTC)
        ts = dt.timestamp()
        return ts if _MIN_EPOCH_S <= ts <= _MAX_EPOCH_S else None
    ts = finite_number(raw)
    if ts is None:
        return None
    for scale in (1.0, 1e3, 1e6, 1e9):
        if _MIN_EPOCH_S * scale <= ts <= _MAX_EPOCH_S * scale:
            return ts / scale
    return None


def queue_event_timestamp(path: Path, event: Mapping[str, Any]) -> float | None:
    """Return the UTC epoch timestamp of a queued hook event from its payload or filename."""
    for key in ("ts", "timestamp"):
        if (ts := parse_timestamp(event.get(key))) is not None:
            return ts
    head = path.name.split(".", 1)[0]
    if head.isdigit():
        ns = int(head)
        if 946_684_800_000_000_000 <= ns <= 4_102_444_800_000_000_000:
            return ns / 1_000_000_000.0
    return None
