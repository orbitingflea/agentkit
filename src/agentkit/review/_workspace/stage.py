"""Flock-locked staging directory creation, stale stage reaping, and cleanup."""

from __future__ import annotations

import contextlib
import errno
import os
import shutil
import stat
import tempfile
from collections.abc import Generator, Iterable, Iterator
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

_SENTINEL = ".agentkit-review-stage-sentinel"
_STAGE_PREFIX = "agentkit-review-run-"
_LEGACY_STAGE_PREFIX = "agentkit-review-stage-"
_STAGE_ACQUIRE_ATTEMPTS = 5
_DIR_FLAGS = (
    getattr(os, "O_RDONLY", 0)
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)


class StageBusy(KeyboardInterrupt):
    """Seat threads may still read the stage; leave it locked for the reaper."""


def _listdir_fd(dir_fd: int) -> list[str]:
    """Rewind dir_fd before listing so Btrfs drops any stale readdir snapshot."""
    os.lseek(dir_fd, 0, os.SEEK_SET)
    return os.listdir(dir_fd)


def _empty_dir_fd(root_fd: int, *, unlink_last: str | None = None) -> bool:
    """Iteratively empty root_fd using dir_fd-relative syscalls and O(1) FDs.

    Returns True only when every child was removed; unlink_last is unlinked only then.
    """
    root_st = os.fstat(root_fd)
    root_dev = root_st.st_dev
    root_key = (root_st.st_dev, root_st.st_ino)
    owned_fds: list[int] = []
    deferred_last = False
    completed = True

    def _close_fd(fd: int) -> None:
        try:
            owned_fds.remove(fd)
        except ValueError:
            return
        with contextlib.suppress(OSError):
            os.close(fd)

    def _scan_dir(dir_fd: int) -> Iterator[str]:
        nonlocal deferred_last
        subdirs: list[str] = []
        for name in _listdir_fd(dir_fd):
            try:
                st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            if stat.S_ISDIR(st.st_mode):
                subdirs.append(name)
            elif dir_fd == root_fd and name == unlink_last:
                deferred_last = True
            else:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(name, dir_fd=dir_fd)
        return iter(subdirs)

    cur_fd = root_fd
    cur_key = root_key
    stack: list[tuple[tuple[int, int] | None, str | None, Iterator[str]]] = [
        (None, None, _scan_dir(cur_fd))
    ]
    skipped: list[bool] = [False]
    try:
        while stack:
            next_name = next(stack[-1][2], None)
            if next_name is not None:
                try:
                    sub_fd = os.open(next_name, _DIR_FLAGS, dir_fd=cur_fd)
                except FileNotFoundError:
                    continue
                except PermissionError:
                    try:
                        st = os.stat(next_name, dir_fd=cur_fd, follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    if not stat.S_ISDIR(st.st_mode) or st.st_dev != root_dev:
                        completed = False
                        skipped[-1] = True
                        continue
                    if st.st_uid != root_st.st_uid:
                        raise
                    os.chmod(next_name, 0o700, dir_fd=cur_fd)
                    try:
                        sub_fd = os.open(next_name, _DIR_FLAGS, dir_fd=cur_fd)
                    except FileNotFoundError:
                        continue
                owned_fds.append(sub_fd)
                sub_st = os.fstat(sub_fd)
                if sub_st.st_dev != root_dev:
                    _close_fd(sub_fd)
                    completed = False
                    skipped[-1] = True
                    continue
                os.fchmod(sub_fd, 0o700)
                if cur_fd != root_fd:
                    _close_fd(cur_fd)
                parent_key = cur_key
                cur_fd = sub_fd
                cur_key = (sub_st.st_dev, sub_st.st_ino)
                stack.append((parent_key, next_name, _scan_dir(cur_fd)))
                skipped.append(False)
                continue

            parent_key, dir_name, _ = stack.pop()
            had_skipped = skipped.pop()
            if parent_key is None or dir_name is None:
                break
            parent_fd = os.open("..", _DIR_FLAGS, dir_fd=cur_fd)
            owned_fds.append(parent_fd)
            pst = os.fstat(parent_fd)
            if (pst.st_dev, pst.st_ino) != parent_key:
                raise OSError(
                    errno.EXDEV, "parent directory changed during stage cleanup"
                )
            _close_fd(cur_fd)
            if len(stack) == 1:
                _close_fd(parent_fd)
                cur_fd = root_fd
                cur_key = root_key
            else:
                cur_fd = parent_fd
                cur_key = parent_key
            if had_skipped:
                skipped[-1] = True
            else:
                with contextlib.suppress(FileNotFoundError):
                    os.rmdir(dir_name, dir_fd=cur_fd)
        if completed:
            remaining = _listdir_fd(root_fd)
            if deferred_last and unlink_last is not None and remaining == [unlink_last]:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(unlink_last, dir_fd=root_fd)
            elif remaining:
                completed = False
    finally:
        while owned_fds:
            old = owned_fds.pop()
            with contextlib.suppress(OSError):
                os.close(old)
    return completed


def remove_stage(path: Path | str, dir_fd: int) -> bool:
    """Restore write bits on dir_fd, empty it, and rmdir path if every child cleared."""
    os.fchmod(dir_fd, 0o700)
    if not _empty_dir_fd(dir_fd, unlink_last=_SENTINEL):
        return False
    os.rmdir(path)
    return True


def _remove_empty_candidate(cand: Path, uid: int) -> None:
    """Remove an empty same-UID candidate directory without following symlinks."""
    with contextlib.suppress(OSError):
        lst = os.lstat(cand)
        if stat.S_ISDIR(lst.st_mode) and lst.st_uid == uid:
            os.rmdir(cand)


def _ancestor_dir_ids(paths: Iterable[Path]) -> frozenset[tuple[int, int]]:
    """Collect (st_dev, st_ino) for each input path and all ancestor directories."""
    ids: set[tuple[int, int]] = set()
    for raw in paths:
        candidates: list[Path] = []
        if raw.is_absolute():
            candidates.append(raw)
        else:
            with contextlib.suppress(OSError):
                candidates.append(Path.cwd() / raw)
        with contextlib.suppress(OSError):
            candidates.append(Path(os.path.realpath(raw)))
        for path in candidates:
            for cur in (path, *path.parents):
                try:
                    st = os.stat(cur)
                except OSError:
                    continue
                if stat.S_ISDIR(st.st_mode):
                    ids.add((st.st_dev, st.st_ino))
    return frozenset(ids)


def _reap_stale_stages(
    real_staging: Path,
    uid: int,
    protected_dirs: frozenset[tuple[int, int]] = frozenset(),
) -> None:
    """Reclaim unlocked same-UID agentkit-review-run-* stages holding _SENTINEL."""
    assert fcntl is not None
    with os.scandir(real_staging) as it:
        for entry in it:
            if not entry.name.startswith(_STAGE_PREFIX):
                continue
            path = entry.path
            dir_fd = -1
            try:
                dir_fd = os.open(path, _DIR_FLAGS)
                st = os.fstat(dir_fd)
                if st.st_uid != uid or (st.st_dev, st.st_ino) in protected_dirs:
                    continue
                fcntl.flock(dir_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                lst = os.lstat(path)
                if (lst.st_dev, lst.st_ino) != (st.st_dev, st.st_ino):
                    continue
                sentinel_st = os.stat(_SENTINEL, dir_fd=dir_fd, follow_symlinks=False)
                if not stat.S_ISREG(sentinel_st.st_mode) or sentinel_st.st_uid != uid:
                    continue
                remove_stage(path, dir_fd)
            except OSError:
                continue
            finally:
                if dir_fd != -1:
                    with contextlib.suppress(OSError):
                        os.close(dir_fd)


@contextlib.contextmanager
def _locked_stage(
    staging_dir: Path,
    *,
    protected_dirs: frozenset[tuple[int, int]] = frozenset(),
) -> Generator[Path | None, None, None]:
    """Acquire an flock-protected agentkit-review-run-* stage, or yield None to fallback."""
    if fcntl is None or not hasattr(os, "geteuid"):
        yield None
        return

    uid = os.geteuid()
    real_staging = Path(os.path.realpath(staging_dir))
    probe_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC

    probe_ok = False
    sfd = -1
    try:
        sfd = os.open(real_staging, probe_flags)
        with contextlib.suppress(BlockingIOError):
            fcntl.flock(sfd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        probe_ok = True
    except OSError:
        probe_ok = False
    finally:
        if sfd != -1:
            with contextlib.suppress(OSError):
                os.close(sfd)
    if not probe_ok:
        yield None
        return

    try:
        _reap_stale_stages(real_staging, uid, protected_dirs)
    except OSError:
        yield None
        return

    stage: Path | None = None
    fd = -1
    busy = False

    def _close_lock() -> None:
        nonlocal fd
        if fd != -1:
            old = fd
            fd = -1
            with contextlib.suppress(OSError):
                os.close(old)

    try:
        for _ in range(_STAGE_ACQUIRE_ATTEMPTS):
            cand = Path(tempfile.mkdtemp(prefix=_STAGE_PREFIX, dir=real_staging))
            try:
                fd = os.open(cand, _DIR_FLAGS)
                st = os.fstat(fd)
            except (FileNotFoundError, NotADirectoryError):
                _close_lock()
                continue
            except OSError as exc:
                _close_lock()
                if exc.errno == errno.ELOOP:
                    continue
                _remove_empty_candidate(cand, uid)
                break
            if st.st_uid != uid:
                _close_lock()
                continue
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                lst = os.lstat(cand)
                if (lst.st_dev, lst.st_ino) != (st.st_dev, st.st_ino) or _listdir_fd(
                    fd
                ):
                    _close_lock()
                    continue
            except (BlockingIOError, FileNotFoundError):
                _close_lock()
                continue
            except OSError:
                _close_lock()
                break
            try:
                os.fchmod(fd, 0o700)
                s_fd = os.open(
                    _SENTINEL,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                    0o600,
                    dir_fd=fd,
                )
                os.close(s_fd)
            except OSError:
                with contextlib.suppress(OSError):
                    os.unlink(_SENTINEL, dir_fd=fd)
                with contextlib.suppress(OSError):
                    os.rmdir(cand)
                _close_lock()
                break
            stage = cand
            break

        if stage is not None:
            try:
                yield stage
            except StageBusy:
                busy = True
                raise
            finally:
                if not busy:
                    with contextlib.suppress(OSError):
                        remove_stage(stage, fd)
    finally:
        if not busy:
            _close_lock()

    if stage is None:
        yield None


def _remove_unmanaged(root: Path) -> None:
    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "fchmod"):
        if (root / _SENTINEL).is_file():
            shutil.rmtree(root, ignore_errors=False)
        return
    try:
        dir_fd = os.open(root, _DIR_FLAGS)
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
            return
        raise
    try:
        st = os.stat(_SENTINEL, dir_fd=dir_fd, follow_symlinks=False)
        if stat.S_ISREG(st.st_mode):
            remove_stage(root, dir_fd)
    except FileNotFoundError:
        return
    finally:
        with contextlib.suppress(OSError):
            os.close(dir_fd)


@contextlib.contextmanager
def open_stage(
    staging_dir: Path,
    *,
    protected_dirs: frozenset[tuple[int, int]] = frozenset(),
) -> Generator[Path, None, None]:
    """Acquire a stage directory (flock-locked when supported, else unmanaged)."""
    with _locked_stage(staging_dir, protected_dirs=protected_dirs) as locked:
        if locked is not None:
            yield locked
            return
    stage = Path(
        os.path.realpath(tempfile.mkdtemp(prefix=_LEGACY_STAGE_PREFIX, dir=staging_dir))
    )
    try:
        os.chmod(stage, 0o700)
        (stage / _SENTINEL).write_text(f"{os.getpid()}\n", encoding="ascii")
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(stage / _SENTINEL)
        with contextlib.suppress(OSError):
            os.rmdir(stage)
        raise
    busy = False
    try:
        yield stage
    except StageBusy:
        busy = True
        raise
    finally:
        if not busy:
            _remove_unmanaged(stage)
