"""Filesystem path helpers, regular-file I/O, atomic JSON writes, and timestamp clamping."""

from __future__ import annotations

import errno
import json
import math
import os
import stat
from operator import methodcaller
from pathlib import Path
from typing import Any, TypeGuard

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
    path: Path, flags: int, mode: int = 0o600
) -> tuple[int, os.stat_result]:
    """Open path non-blockingly without following symlinks and verify S_ISREG."""
    fd = os.open(path, flags | _OPEN_SAFE_FLAGS, mode)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "not a regular file", str(path))
        return fd, st
    except BaseException:
        os.close(fd)
        raise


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
    if not is_num(val):
        return None
    try:
        ts = float(val)
    except OverflowError:
        return None
    if not math.isfinite(ts) or ts < 0.0:
        return None
    return ts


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
