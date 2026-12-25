from __future__ import annotations

import errno
import fcntl
import os
import re
import secrets
import stat
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TypeVar

from agentkit.task._types import AgentKitTaskError, ValidationError

_T = TypeVar("_T")

_ROOT_LOCK_NAME = ".agentkit.task.lock"

_MAX_TMP_ATTEMPTS = 128
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
_ENTRY_FLAGS = os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
_NON_REGULAR_ERRNOS = frozenset({errno.EISDIR, errno.ENXIO, errno.EOPNOTSUPP})


_TASK_FILENAME_RE: re.Pattern[str] = re.compile(r"t-[1-9][0-9]*\.md")


def _is_symlink_path(path: Path) -> bool:
    try:
        return stat.S_ISLNK(os.lstat(path).st_mode)
    except OSError:
        return False


def _check_regular_stat(st: os.stat_result, name: str) -> None:
    if stat.S_ISREG(st.st_mode):
        return
    if stat.S_ISLNK(st.st_mode):
        raise ValidationError(f"task file cannot be a symlink: {name}")
    raise ValidationError(f"task path must be a regular file: {name}")


def _not_a_dir(root: Path) -> ValidationError:
    return ValidationError(f"task root is not a directory: {root}")


class PinnedDir:
    def __init__(
        self,
        *,
        dir_fd: int,
        root: Path,
        root_identity: tuple[int, int],
    ) -> None:
        self._dir_fd = dir_fd
        self._root = root
        self._root_identity = root_identity

    def close(self) -> None:
        os.close(self._dir_fd)

    def list_entries(self) -> list[str]:
        return os.listdir(self._dir_fd)

    def list_task_names(self) -> list[str]:
        match = _TASK_FILENAME_RE.fullmatch
        return [name for name in self.list_entries() if match(name) is not None]

    def verify_root_identity(self) -> None:
        if os.fstat(self._dir_fd).st_nlink == 0:
            raise AgentKitTaskError(f"task root was removed: {self._root}")
        try:
            current = os.stat(self._root)
        except FileNotFoundError as exc:
            raise AgentKitTaskError(f"task root does not exist: {self._root}") from exc
        except NotADirectoryError as exc:
            raise _not_a_dir(self._root) from exc
        if not stat.S_ISDIR(current.st_mode):
            raise _not_a_dir(self._root)
        if (current.st_dev, current.st_ino) != self._root_identity:
            raise AgentKitTaskError(f"task root was replaced during scan: {self._root}")

    def scan_task_names(self) -> list[str]:
        try:
            return self.list_task_names()
        except FileNotFoundError:
            return []

    def ensure_regular_entry(self, name: str) -> os.stat_result:
        st = os.stat(name, dir_fd=self._dir_fd, follow_symlinks=False)
        _check_regular_stat(st, name)
        return st

    def read_regular_text_with_stat(
        self, name: str, *, ensure_entry: bool = True
    ) -> tuple[str, os.stat_result]:
        if ensure_entry:
            self.ensure_regular_entry(name)
        try:
            fd = os.open(name, os.O_RDONLY | _ENTRY_FLAGS, dir_fd=self._dir_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValidationError(f"task file cannot be a symlink: {name}") from exc
            if exc.errno in _NON_REGULAR_ERRNOS:
                raise ValidationError(
                    f"task path must be a regular file: {name}"
                ) from exc
            raise
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode):
                raise ValidationError(f"task path must be a regular file: {name}")
            with open(fd, "rb", closefd=False) as file:
                raw = file.read()
        finally:
            os.close(fd)
        try:
            return raw.decode("utf-8"), fst
        except UnicodeDecodeError as exc:
            raise ValidationError(f"task file is not valid UTF-8: {name}") from exc

    def read_regular_text(self, name: str) -> str:
        return self.read_regular_text_with_stat(name)[0]

    def write_temp(self, payload: bytes) -> str:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
        fd: int | None = None
        tmp_name = ""
        for _ in range(_MAX_TMP_ATTEMPTS):
            tmp_name = f".agentkit-task-tmp-{os.getpid()}-{secrets.token_hex(8)}"
            try:
                fd = os.open(tmp_name, flags, 0o600, dir_fd=self._dir_fd)
                break
            except FileExistsError:
                continue
        if fd is None:
            raise AgentKitTaskError("failed to allocate temporary task file")

        close_attempted = False
        try:
            view = memoryview(payload)
            written = 0
            while written < len(view):
                chunk_written = os.write(fd, view[written:])
                if chunk_written <= 0:
                    raise OSError(
                        errno.EIO, "zero-byte write while saving temporary task file"
                    )
                written += chunk_written
            os.fsync(fd)
            close_attempted = True
            os.close(fd)
        except BaseException:
            if not close_attempted:
                try:
                    os.close(fd)
                except OSError:
                    pass
            self.unlink_quiet(tmp_name)
            raise
        return tmp_name

    def link(self, src: str, dst: str) -> None:
        self.ensure_regular_entry(src)
        os.link(
            src,
            dst,
            src_dir_fd=self._dir_fd,
            dst_dir_fd=self._dir_fd,
            follow_symlinks=False,
        )

    def replace(self, src: str, dst: str) -> None:
        os.replace(src, dst, src_dir_fd=self._dir_fd, dst_dir_fd=self._dir_fd)

    def unlink(self, name: str) -> None:
        os.unlink(name, dir_fd=self._dir_fd)

    def unlink_quiet(self, name: str) -> None:
        try:
            self.unlink(name)
        except OSError:
            pass

    def fsync(self, strict: bool = False) -> None:
        try:
            os.fsync(self._dir_fd)
        except OSError:
            if strict:
                raise

    @contextmanager
    def lock_root(self) -> Generator[None, None, None]:
        lock_name = _ROOT_LOCK_NAME
        flags = os.O_CREAT | os.O_RDWR | _ENTRY_FLAGS
        try:
            fd = os.open(lock_name, flags, 0o600, dir_fd=self._dir_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValidationError(
                    f"task lock file cannot be a symlink: {lock_name}"
                ) from exc
            if exc.errno in _NON_REGULAR_ERRNOS:
                raise ValidationError(
                    f"task lock path must be a regular file: {lock_name}"
                ) from exc
            raise

        locked = False
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode):
                raise ValidationError(
                    f"task lock path must be a regular file: {lock_name}"
                )
            fcntl.flock(fd, fcntl.LOCK_EX)
            locked = True
            yield
        finally:
            try:
                if locked:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


@contextmanager
def _root_errors(root: Path) -> Generator[None, None, None]:
    try:
        yield
    except (FileExistsError, NotADirectoryError) as exc:
        raise _not_a_dir(root) from exc
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValidationError(f"task root symlink loop: {root}") from exc
        raise


def _probe_root(root: Path, probe: Callable[[Path], _T]) -> _T | None:
    try:
        with _root_errors(root):
            return probe(root)
    except FileNotFoundError:
        if _is_symlink_path(root):
            raise ValidationError(f"task root is a dangling symlink: {root}") from None
        return None


def _stat_dir(root: Path) -> os.stat_result | None:
    st = _probe_root(root, os.stat)
    if st is not None and not stat.S_ISDIR(st.st_mode):
        raise _not_a_dir(root)
    return st


def _open_pinned(root: Path) -> PinnedDir | None:
    dir_fd = _probe_root(root, lambda path: os.open(path, _DIR_FLAGS))
    if dir_fd is None:
        return None
    try:
        st = os.fstat(dir_fd)
    except BaseException:
        os.close(dir_fd)
        raise
    return PinnedDir(dir_fd=dir_fd, root=root, root_identity=(st.st_dev, st.st_ino))


@contextmanager
def open_root_dir(
    root: Path, *, create: bool
) -> Generator[PinnedDir | None, None, None]:
    if create:
        _stat_dir(root)
        with _root_errors(root):
            try:
                root.mkdir(parents=True, exist_ok=True)
            except (FileExistsError, NotADirectoryError):
                _stat_dir(root)
                raise
    pinned = _open_pinned(root)
    if pinned is None:
        if create:
            raise ValidationError(f"task root disappeared during open: {root}")
        yield None
        return
    try:
        yield pinned
    finally:
        pinned.close()
