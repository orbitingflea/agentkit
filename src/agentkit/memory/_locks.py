"""Pool/state locking, fsync-safe atomic I/O, and queue run-lock helpers."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import stat
import tempfile
from collections.abc import Generator, Iterator, Mapping
from pathlib import Path
from typing import Any, BinaryIO, Literal

from agentkit.memory import AgentKitMemoryError, Pool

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


def fsync_dir(directory: Path) -> None:
    """Fsync a directory descriptor so renames/links/unlinks are power-loss durable."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(directory, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _open_rw_file(path: Path, flags: int) -> int:
    try:
        return os.open(path, flags, 0o600)
    except PermissionError:
        ro_flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        ro_fd = os.open(path, ro_flags)
        try:
            if not stat.S_ISREG(os.fstat(ro_fd).st_mode):
                raise
            os.fchmod(ro_fd, 0o600)
        finally:
            os.close(ro_fd)
        return os.open(path, flags, 0o600)


@contextlib.contextmanager
def file_lock(lock_path: Path, *, shared: bool = False) -> Generator[None]:
    """Acquire a blocking flock (`LOCK_SH` or `LOCK_EX`) on a regular lock file."""
    if lock_path.is_symlink():
        raise AgentKitMemoryError(f"lock file cannot be a symlink: {lock_path}")
    ensure_safe_dir(lock_path.parent)
    flags = (
        os.O_CREAT
        | os.O_RDWR
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd = _open_rw_file(lock_path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise AgentKitMemoryError(f"lock file must be a regular file: {lock_path}")
        if (st.st_mode & 0o600) != 0o600:
            os.fchmod(fd, 0o600)
        fcntl.flock(fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def pool_lock_path(state_dir: Path, pool: Pool) -> Path:
    real_state = ensure_real_state_dir(state_dir)
    locks_dir = real_state / _LOCKS_DIRNAME
    ensure_safe_dir(locks_dir)
    return locks_dir / f"apply-{pool.value}.lock"


def git_lock_path(state_dir: Path, real_repo_root: str) -> Path:
    real_state = ensure_real_state_dir(state_dir)
    locks_dir = real_state / _LOCKS_DIRNAME
    ensure_safe_dir(locks_dir)
    digest = hashlib.sha256(real_repo_root.encode("utf-8")).hexdigest()
    return locks_dir / f"{digest}.git.lock"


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
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=stage_dir)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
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


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write JSON with file + directory fsync."""
    encoded = (json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n").encode(
        "utf-8", "replace"
    )
    atomic_write_bytes(path, encoded)


@contextlib.contextmanager
def _open_regular(path: Path) -> Generator[BinaryIO | None]:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd = os.open(path, flags)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        yield None
        return
    with os.fdopen(fd, "rb") as handle:
        yield handle


def read_regular_bytes(path: Path) -> bytes | None:
    """Read a regular non-symlink file non-blockingly, returning None if not regular."""
    with _open_regular(path) as handle:
        return handle.read() if handle is not None else None


def _parse_jsonl_line(raw: bytes) -> dict[str, Any] | None:
    try:
        obj = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def iter_jsonl(path: Path, *, reverse: bool = False) -> Iterator[dict[str, Any]]:
    """Yield the JSON objects of a JSONL file, without its unreadable lines."""
    if path.is_symlink() or not path.exists():
        return
    with _open_regular(path) as handle:
        if handle is None:
            return
        lines = _reversed_lines(handle) if reverse else handle
        for raw in lines:
            if (row := _parse_jsonl_line(raw)) is not None:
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
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    num = float(value)
    return num if math.isfinite(num) and num >= 0.0 else 0.0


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


def _release_lock(fd: int | None) -> None:
    if fd is None:
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _trylock_run(lock_path: Path) -> int | None:
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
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
            fd_st = os.fstat(fd)
            path_st = os.lstat(lock_path)
        except FileNotFoundError:
            _release_lock(fd)
            continue
        except BaseException:
            _release_lock(fd)
            raise
        if (fd_st.st_dev, fd_st.st_ino) == (path_st.st_dev, path_st.st_ino):
            return fd
        _release_lock(fd)


def _probe_run_lock(lock_path: Path) -> bool:
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    while True:
        if lock_path.is_symlink():
            raise AgentKitMemoryError(f"lock file cannot be a symlink: {lock_path}")
        try:
            fd = os.open(lock_path, flags)
        except FileNotFoundError:
            return True
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return False
        except BaseException:
            os.close(fd)
            raise
        try:
            fd_st = os.fstat(fd)
            path_st = os.lstat(lock_path)
        except FileNotFoundError:
            _release_lock(fd)
            return True
        except BaseException:
            _release_lock(fd)
            raise
        _release_lock(fd)
        if (fd_st.st_dev, fd_st.st_ino) == (path_st.st_dev, path_st.st_ino):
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
