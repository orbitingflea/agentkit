# Per-session agy allowlist home locking, cross-process mapping, and stale cleanup.

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import os
import shutil
import stat
import tempfile
import time
import uuid
from collections.abc import Generator
from pathlib import Path

from agentkit.agent._parse import sanitize_session_id

_AGY_TOKEN_LEN = 24
_AGY_HEX_CHARS = frozenset("0123456789abcdef")
_AGY_STALE_SECONDS = 7 * 24 * 60 * 60
_AGY_PRUNE_INTERVAL_S = 3600
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


def agy_allowlist_base() -> Path:
    raw = os.environ.get("TMPDIR") or tempfile.gettempdir()
    return Path(os.path.realpath(raw)) / f"agentkit-allowlist-{os.getuid()}"


def is_valid_session_token(value: str) -> bool:
    return len(value) == _AGY_TOKEN_LEN and all(ch in _AGY_HEX_CHARS for ch in value)


def _session_map_key(orig_home: Path, session_id: str) -> str:
    canonical_home = os.path.realpath(orig_home)
    payload = f"{canonical_home}\0{session_id}".encode("utf-8", "surrogateescape")
    return hashlib.sha256(payload).hexdigest()[:32]


def _ensure_private_dir(path: Path) -> bool:
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    except OSError:
        return False
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | _O_CLOEXEC)
    except OSError:
        return False
    try:
        info = os.fstat(fd)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
            return False
        if stat.S_IMODE(info.st_mode) != 0o700:
            os.fchmod(fd, 0o700)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def _try_lock_file(lock_path: Path) -> int | None:
    for _ in range(2):
        try:
            fd = os.open(
                lock_path,
                os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | _O_CLOEXEC | _O_NONBLOCK,
                0o600,
            )
        except OSError:
            return None
        try:
            fd_stat = os.fstat(fd)
            if not stat.S_ISREG(fd_stat.st_mode):
                os.close(fd)
                return None
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                path_stat = os.lstat(lock_path)
            except FileNotFoundError:
                os.close(fd)
                continue
            if (fd_stat.st_dev, fd_stat.st_ino) == (
                path_stat.st_dev,
                path_stat.st_ino,
            ):
                return fd
        except (BlockingIOError, OSError):
            os.close(fd)
            return None
        os.close(fd)
    return None


def _remove_path(path: Path) -> None:
    if path.is_symlink():
        path.unlink(missing_ok=True)
    else:
        shutil.rmtree(path, ignore_errors=True)


def _read_session_map(map_path: Path) -> str | None:
    try:
        fd = os.open(map_path, os.O_RDONLY | os.O_NOFOLLOW | _O_CLOEXEC | _O_NONBLOCK)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        raw = os.read(fd, 64)
    except OSError:
        return None
    finally:
        os.close(fd)
    try:
        token = raw.decode("ascii").strip()
    except UnicodeDecodeError:
        return None
    if not is_valid_session_token(token):
        return None
    try:
        os.utime(map_path, None)
    except OSError:
        pass
    return token


def _prune_stale_agy_state(base: Path) -> None:
    now = time.time()
    stamp = base / ".pruned"
    try:
        if now - os.lstat(stamp).st_mtime < _AGY_PRUNE_INTERVAL_S:
            return
    except OSError:
        pass
    try:
        fd = os.open(
            stamp,
            os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | _O_CLOEXEC | _O_NONBLOCK,
            0o600,
        )
        try:
            os.utime(fd, (now, now))
        finally:
            os.close(fd)
    except OSError:
        return
    cutoff = now - _AGY_STALE_SECONDS
    map_dir = base / "map"
    if map_dir.is_dir():
        try:
            with os.scandir(map_dir) as entries:
                for entry in entries:
                    try:
                        st = entry.stat(follow_symlinks=False)
                        if not stat.S_ISREG(st.st_mode):
                            continue
                        limit = (
                            now - _AGY_PRUNE_INTERVAL_S
                            if entry.name.startswith(".")
                            else cutoff
                        )
                        if st.st_mtime < limit:
                            os.unlink(entry.path)
                    except OSError:
                        continue
        except OSError:
            pass
    locks_dir = base / "locks"
    if locks_dir.is_dir():
        try:
            with os.scandir(locks_dir) as entries:
                for entry in entries:
                    if not entry.name.startswith("s-") or not entry.name.endswith(
                        ".lock"
                    ):
                        continue
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if st.st_mtime >= cutoff:
                        continue
                    lock_path = Path(entry.path)
                    lock_fd = _try_lock_file(lock_path)
                    if lock_fd is None:
                        continue
                    try:
                        root = base / entry.name[:-5]
                        try:
                            if os.lstat(root).st_mtime < cutoff:
                                _remove_path(root)
                        except FileNotFoundError:
                            pass
                        lock_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    finally:
                        os.close(lock_fd)
        except OSError:
            pass


def resolve_agy_session_token(
    orig_home: Path,
    *,
    persist_session: bool,
    resume_id: str | None,
) -> str | None:
    """Resolve a stable per-session allowlist home token for persistent or resumed agy turns."""
    if resume_id is not None:
        clean = sanitize_session_id(resume_id)
        if clean is None:
            return None
        key = _session_map_key(orig_home, clean)
        base = agy_allowlist_base()
        if _ensure_private_dir(base):
            mapped = _read_session_map(base / "map" / key)
            if mapped is not None:
                return mapped
        return key[:_AGY_TOKEN_LEN]
    if persist_session:
        return uuid.uuid4().hex[:_AGY_TOKEN_LEN]
    return None


def record_agy_session_token(orig_home: Path, session_id: str, token: str) -> None:
    """Persist the ``(orig_home, session_id) -> token`` mapping for cross-process resume."""
    clean = sanitize_session_id(session_id)
    if clean is None or not is_valid_session_token(token):
        return
    base = agy_allowlist_base()
    map_dir = base / "map"
    if not _ensure_private_dir(base) or not _ensure_private_dir(map_dir):
        return
    key = _session_map_key(orig_home, clean)
    target = map_dir / key
    tmp = map_dir / f".{key}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        fd = os.open(
            tmp,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | _O_CLOEXEC,
            0o600,
        )
        try:
            os.fchmod(fd, 0o600)
            os.write(fd, token.encode("ascii"))
        finally:
            os.close(fd)
        os.replace(tmp, target)
    except OSError:
        tmp.unlink(missing_ok=True)
        return
    _prune_stale_agy_state(base)


@contextlib.contextmanager
def acquire_agy_session_dir(
    base: Path, token: str
) -> Generator[Path | None, None, None]:
    """Lock and create ``base/s-<token>`` for one turn, deleting it on exit."""
    if not _ensure_private_dir(base):
        yield None
        return
    locks_dir = base / "locks"
    if not _ensure_private_dir(locks_dir):
        yield None
        return
    lock_path = locks_dir / f"s-{token}.lock"
    fd = _try_lock_file(lock_path)
    if fd is None:
        yield None
        return
    root = base / f"s-{token}"
    try:
        _remove_path(root)
        os.mkdir(root, 0o700)
        os.chmod(root, 0o700)
    except OSError:
        _remove_path(root)
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass
        os.close(fd)
        yield None
        return
    try:
        yield root
    finally:
        _remove_path(root)
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass
        os.close(fd)
