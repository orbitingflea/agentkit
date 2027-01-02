"""Pool/state locking, fsync-safe atomic I/O, and queue run-lock helpers."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
from collections.abc import Callable, Generator, Iterator, Mapping
from pathlib import Path
from typing import Any, BinaryIO, Literal

from agentkit._numbers import finite_number
from agentkit._slots import atomic_write_bytes as _atomic_write_bytes
from agentkit._slots import open_private_file
from agentkit._source_hash import open_regular as _open_regular
from agentkit._source_hash import read_regular_bytes
from agentkit.memory._types import AgentKitMemoryError, Pool

PoolLockMode = Literal["sh", "ex"]

_LOCKS_DIRNAME = "locks"
_QUEUE_DIRNAME = "queue"
_QUEUE_RUN_DIRNAME = "run"
_REVERSE_CHUNK_BYTES = 65536
HEX64_RE: re.Pattern[str] = re.compile(r"^[0-9a-f]{64}\Z")


def ensure_safe_dir(path: Path) -> None:
    """Create a directory safely, rejecting symlinked directories."""
    if path.is_symlink():
        raise AgentKitMemoryError(f"directory cannot be a symlink: {path}")
    path.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise AgentKitMemoryError(f"directory cannot be a symlink: {path}")


def ensure_real_state_dir(state_dir: Path) -> Path:
    """Ensure `state_dir` exists safely and return its realpath."""
    ensure_safe_dir(state_dir)
    return Path(os.path.realpath(state_dir))


def state_subdir(state_dir: Path, name: str) -> Path:
    """Ensure `<state_dir>/<name>` exists safely and return its realpath."""
    sub = ensure_real_state_dir(state_dir) / name
    ensure_safe_dir(sub)
    return sub


@contextlib.contextmanager
def file_lock(lock_path: Path, *, shared: bool = False) -> Generator[None]:
    """Acquire a blocking flock (`LOCK_SH` or `LOCK_EX`) on a regular lock file."""
    if lock_path.is_symlink():
        raise AgentKitMemoryError(f"lock file cannot be a symlink: {lock_path}")
    ensure_safe_dir(lock_path.parent)
    fd = open_private_file(lock_path)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def pool_lock_path(state_dir: Path, pool: Pool) -> Path:
    return state_subdir(state_dir, _LOCKS_DIRNAME) / f"apply-{pool.value}.lock"


def git_lock_path(state_dir: Path, real_repo_root: str) -> Path:
    digest = hashlib.sha256(real_repo_root.encode("utf-8")).hexdigest()
    return state_subdir(state_dir, _LOCKS_DIRNAME) / f"{digest}.git.lock"


@contextlib.contextmanager
def pool_lock(
    state_dir: Path, pool: Pool, mode: PoolLockMode = "ex"
) -> Generator[None]:
    """Acquire `LOCK_SH` or `LOCK_EX` on `apply-<pool>.lock`."""
    with file_lock(pool_lock_path(state_dir, pool), shared=(mode == "sh")):
        yield


@contextlib.contextmanager
def pools_lock(
    state_dir: Path,
    *,
    synced_mode: PoolLockMode | None = None,
    local_mode: PoolLockMode | None = None,
) -> Generator[None]:
    """Acquire pool locks strictly in canonical `synced -> local` order."""
    with contextlib.ExitStack() as stack:
        if synced_mode is not None:
            stack.enter_context(pool_lock(state_dir, Pool.SYNCED, synced_mode))
        if local_mode is not None:
            stack.enter_context(pool_lock(state_dir, Pool.LOCAL, local_mode))
        yield


def atomic_write_bytes(
    path: Path,
    data: bytes,
    *,
    tmp_dir: Path | None = None,
    mode: int = 0o600,
    create_only: bool = False,
) -> None:
    """Write `data` with file + parent-directory fsync using `os.replace` or `os.link`."""
    if path.is_symlink():
        raise AgentKitMemoryError(f"target file cannot be a symlink: {path}")
    ensure_safe_dir(path.parent)
    stage_dir = tmp_dir if tmp_dir is not None else path.parent
    ensure_safe_dir(stage_dir)
    _atomic_write_bytes(
        path, data, tmp_dir=stage_dir, mode=mode, create_only=create_only
    )


def encode_json(payload: Mapping[str, Any]) -> bytes:
    """Serialize `payload` as canonical UTF-8 JSON bytes with a trailing newline."""
    return (json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n").encode(
        "utf-8", "replace"
    )


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write JSON with file + directory fsync."""
    atomic_write_bytes(path, encode_json(payload))


def _parse_jsonl_line(raw: bytes) -> dict[str, Any] | None:
    try:
        obj = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def iter_jsonl(
    path: Path,
    *,
    reverse: bool = False,
    raw_filter: Callable[[bytes], bool] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield the JSON objects of a JSONL file, without its unreadable lines."""
    if path.is_symlink() or not path.exists():
        return
    with _open_regular(path) as handle:
        if handle is None:
            return
        lines = _reversed_lines(handle) if reverse else handle
        if raw_filter is None:
            for raw in lines:
                if (row := _parse_jsonl_line(raw)) is not None:
                    yield row
            return
        for raw in lines:
            if raw_filter(raw) and (row := _parse_jsonl_line(raw)) is not None:
                yield row


def _reversed_lines(handle: BinaryIO) -> Iterator[bytes]:
    pos, carry = handle.seek(0, os.SEEK_END), b""
    while pos > 0:
        read_start = max(0, pos - _REVERSE_CHUNK_BYTES)
        handle.seek(read_start)
        lines = (handle.read(pos - read_start) + carry).split(b"\n")
        pos, carry = read_start, lines[0]
        yield from reversed(lines[1:])
    yield carry


def sha256_bytes(data: bytes | None) -> str | None:
    """Return SHA-256 hex digest of `data`, or None when `data` is None."""
    return hashlib.sha256(data).hexdigest() if data is not None else None


def finite_nonneg_float(value: object) -> float:
    """Return `value` when it is a finite non-negative number, else `0.0`."""
    num = finite_number(value)
    return num if num is not None and num >= 0.0 else 0.0


def nonneg_int(value: object) -> int:
    """Return `value` when it is a non-negative non-bool `int`, else `0`."""
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        else 0
    )


def sha256_file_if_exists(path: Path) -> str | None:
    """Return SHA-256 hex digest of a regular file, or None if missing."""
    if path.is_symlink():
        raise AgentKitMemoryError(f"store file cannot be a symlink: {path}")
    try:
        data = read_regular_bytes(path)
    except FileNotFoundError:
        return None
    if data is None:
        raise AgentKitMemoryError(f"store path must be a regular file: {path}")
    return sha256_bytes(data)


def _release_lock(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _trylock_run(lock_path: Path, *, create: bool = True) -> int | None:
    """Take the lock file at `lock_path`, or return None while another process has it."""
    flags = os.O_RDWR | os.O_NOFOLLOW | (os.O_CREAT if create else 0)
    while True:
        if lock_path.is_symlink():
            raise AgentKitMemoryError(f"lock file cannot be a symlink: {lock_path}")
        fd = os.open(lock_path, flags, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return None
        except BaseException:
            os.close(fd)
            raise
        try:
            if os.path.samestat(os.fstat(fd), os.lstat(lock_path)):
                return fd
        except FileNotFoundError:
            pass
        except BaseException:
            _release_lock(fd)
            raise
        _release_lock(fd)


def _probe_run_lock(lock_path: Path) -> bool:
    """Return whether no process holds the lock file at `lock_path`."""
    try:
        fd = _trylock_run(lock_path, create=False)
    except FileNotFoundError:
        return True
    if fd is None:
        return False
    _release_lock(fd)
    return True


def _unlock_and_unlink(lock_path: Path, fd: int) -> None:
    try:
        try:
            fd_st = os.fstat(fd)
            path_st = os.lstat(lock_path)
            if (fd_st.st_dev, fd_st.st_ino) == (path_st.st_dev, path_st.st_ino):
                lock_path.unlink(missing_ok=True)
        except OSError:
            pass
    finally:
        _release_lock(fd)
