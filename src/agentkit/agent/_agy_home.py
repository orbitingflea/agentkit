# Per-session agy allowlist home locking, cross-process mapping, and stale cleanup.

from __future__ import annotations

import contextlib
import hashlib
import os
import stat
import sys
import tempfile
import time
import uuid
from collections.abc import Generator
from pathlib import Path

from agentkit.agent._file_lock import (
    PRIVATE_OPEN_FLAGS,
    ensure_private_dir,
    remove_lock_file,
    remove_path,
    try_lock_file,
)
from agentkit.agent._parse import sanitize_session_id

_AGY_TOKEN_LEN = 24
_AGY_HEX_CHARS = frozenset("0123456789abcdef")
_AGY_STALE_SECONDS = 7 * 24 * 60 * 60
_AGY_PRUNE_INTERVAL_S = 3600


def agy_allowlist_base() -> Path:
    if sys.platform == "win32":
        # Windows keeps the user's profile private; TMPDIR may name a shared folder.
        profile = Path(os.path.realpath(Path.home()))
        return profile / "AppData" / "Local" / "agentkit-allowlist"
    else:
        raw = os.environ.get("TMPDIR") or tempfile.gettempdir()
        return Path(os.path.realpath(raw)) / f"agentkit-allowlist-{os.getuid()}"


def is_valid_session_token(value: str) -> bool:
    return len(value) == _AGY_TOKEN_LEN and all(ch in _AGY_HEX_CHARS for ch in value)


def _session_map_key(orig_home: Path, session_id: str) -> str:
    canonical_home = os.path.realpath(orig_home)
    payload = f"{canonical_home}\0{session_id}".encode("utf-8", "surrogateescape")
    return hashlib.sha256(payload).hexdigest()[:32]


def _read_session_map(map_path: Path) -> str | None:
    try:
        fd = os.open(map_path, os.O_RDONLY | PRIVATE_OPEN_FLAGS)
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
        os.close(os.open(stamp, os.O_WRONLY | os.O_CREAT | PRIVATE_OPEN_FLAGS, 0o600))
        os.utime(stamp, (now, now))
    except OSError:
        return
    cutoff = now - _AGY_STALE_SECONDS
    map_dir = base / "map"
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
    try:
        with os.scandir(locks_dir) as entries:
            for entry in entries:
                if not entry.name.startswith("s-") or not entry.name.endswith(".lock"):
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if st.st_mtime >= cutoff:
                    continue
                lock_path = Path(entry.path)
                lock_fd = try_lock_file(lock_path)
                if lock_fd is None:
                    continue
                try:
                    root = base / entry.name[:-5]
                    if os.lstat(root).st_mtime < cutoff:
                        remove_path(root)
                except OSError:
                    pass
                finally:
                    remove_lock_file(lock_fd, lock_path)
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
        if ensure_private_dir(base):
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
    if not ensure_private_dir(base) or not ensure_private_dir(map_dir):
        return
    key = _session_map_key(orig_home, clean)
    target = map_dir / key
    tmp = map_dir / f".{key}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        fd = os.open(
            tmp,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | PRIVATE_OPEN_FLAGS,
            0o600,
        )
        try:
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
    if not ensure_private_dir(base):
        yield None
        return
    locks_dir = base / "locks"
    if not ensure_private_dir(locks_dir):
        yield None
        return
    lock_path = locks_dir / f"s-{token}.lock"
    fd = try_lock_file(lock_path)
    if fd is None:
        yield None
        return
    root = base / f"s-{token}"
    try:
        try:
            remove_path(root)
            os.mkdir(root, 0o700)
            ready: Path | None = root
        except OSError:
            ready = None
        yield ready
    finally:
        remove_path(root)
        remove_lock_file(fd, lock_path)
