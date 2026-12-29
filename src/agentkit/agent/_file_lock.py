# Owner-only files, directories, and non-blocking lock files on POSIX and Windows.

from __future__ import annotations

import contextlib
import os
import shutil
import stat
import sys
from pathlib import Path

if sys.platform == "win32":
    import msvcrt

    PRIVATE_OPEN_FLAGS = os.O_BINARY | os.O_NOINHERIT

    def _own_private_dir(path: Path) -> bool:
        # Callers use folders in the user's profile, which carry its access list.
        return path.is_dir() and os.path.realpath(path) == os.path.abspath(path)

    def _lock_fd(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

else:
    import fcntl

    PRIVATE_OPEN_FLAGS = os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK

    def _own_private_dir(path: Path) -> bool:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | PRIVATE_OPEN_FLAGS)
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

    def _lock_fd(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def ensure_private_dir(path: Path) -> bool:
    """Create ``path`` for this user only, or accept an existing directory they own."""
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    except OSError:
        return False
    return _own_private_dir(path)


def try_lock_file(lock_path: Path) -> int | None:
    """Lock ``lock_path`` without waiting; return its descriptor, or None when held."""
    for _ in range(2):
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | PRIVATE_OPEN_FLAGS, 0o600)
        except OSError:
            return None
        try:
            fd_stat = os.fstat(fd)
            if not stat.S_ISREG(fd_stat.st_mode):
                os.close(fd)
                return None
            _lock_fd(fd)
            # The holder before us may have deleted the file between open and lock.
            path_stat = os.lstat(lock_path)
            if os.path.samestat(fd_stat, path_stat):
                return fd
        except FileNotFoundError:
            pass
        except OSError:
            os.close(fd)
            return None
        os.close(fd)
    return None


def remove_lock_file(fd: int, lock_path: Path) -> None:
    """Delete a lock file held through ``fd`` and release the lock."""
    if sys.platform == "win32":
        # Windows deletes only closed files; a new holder makes the delete fail.
        os.close(fd)
        with contextlib.suppress(OSError):
            lock_path.unlink(missing_ok=True)
        return
    try:
        with contextlib.suppress(OSError):
            lock_path.unlink(missing_ok=True)
    finally:
        os.close(fd)


def remove_path(path: Path) -> None:
    """Remove a directory tree, or only the link when ``path`` is one."""
    try:
        # Unlinking also removes a Windows junction, which is not a symlink to Python.
        path.unlink(missing_ok=True)
    except OSError:
        shutil.rmtree(path, ignore_errors=True)


def link_directory(target: Path, link: Path) -> None:
    """Link ``link`` to the directory ``target`` without any special user right."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(os.fspath(target), os.fspath(link))
    else:
        os.symlink(target, link)
