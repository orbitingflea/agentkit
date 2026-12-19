from __future__ import annotations

import errno
import os
import secrets
import stat
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar

from agentkit.task._types import TASK_ID_RE, AgentKitTaskError, ValidationError

_T = TypeVar("_T")

_ROOT_LOCK_NAME = ".agentkit.task.lock"

_MAX_TMP_ATTEMPTS = 128
_MAX_READ_RETRIES = 8
_DIR_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)

_SUPPORTS_DIR_FD: bool = (
    hasattr(os, "O_DIRECTORY")
    and os.listdir in os.supports_fd
    and os.open in os.supports_dir_fd
    and os.stat in os.supports_dir_fd
    and os.link in os.supports_dir_fd
    and os.rename in os.supports_dir_fd
    and os.unlink in os.supports_dir_fd
)
_NON_REGULAR_ERRNOS: frozenset[int] = frozenset(
    code
    for name in ("EISDIR", "ENXIO", "EOPNOTSUPP")
    if (code := getattr(errno, name, None)) is not None
)


def _is_task_filename(name: str) -> bool:
    return name.endswith(".md") and TASK_ID_RE.fullmatch(name[:-3]) is not None


def _is_symlink_path(path: Path) -> bool:
    try:
        return stat.S_ISLNK(os.lstat(path).st_mode)
    except OSError:
        return False


def _check_regular_stat(st: os.stat_result, name: str) -> None:
    if stat.S_ISLNK(st.st_mode):
        raise ValidationError(f"task file cannot be a symlink: {name}")
    if not stat.S_ISREG(st.st_mode):
        raise ValidationError(f"task path must be a regular file: {name}")


def _not_a_dir(root: Path) -> ValidationError:
    return ValidationError(f"task root is not a directory: {root}")


def _import_fcntl() -> Any:
    try:
        import fcntl
    except ImportError as exc:
        raise AgentKitTaskError(
            "exclusive file locking is unsupported on this platform"
        ) from exc
    return fcntl


class PinnedDir:
    def __init__(
        self,
        *,
        dir_fd: int | None,
        base_dir: Path,
        root: Path,
        root_identity: tuple[int, int],
    ) -> None:
        self._dir_fd = dir_fd
        self._base_dir = base_dir
        self._root = root
        self._root_identity = root_identity

    def _entry_path(self, name: str) -> Path:
        return self._base_dir / name

    def close(self) -> None:
        if self._dir_fd is not None:
            os.close(self._dir_fd)

    def list_entries(self) -> list[str]:
        if self._dir_fd is not None:
            return os.listdir(self._dir_fd)
        return os.listdir(self._base_dir)

    def list_task_names(self) -> list[str]:
        return [name for name in self.list_entries() if _is_task_filename(name)]

    def verify_root_identity(self) -> None:
        if self._dir_fd is not None:
            fst = os.fstat(self._dir_fd)
            if fst.st_nlink == 0:
                raise AgentKitTaskError(f"task root was removed: {self._root}")
        else:
            try:
                base_st = os.stat(self._base_dir)
            except OSError as exc:
                raise AgentKitTaskError(
                    f"task root is unavailable: {self._root}"
                ) from exc
            if (base_st.st_dev, base_st.st_ino) != self._root_identity:
                raise AgentKitTaskError(
                    f"task root was replaced during scan: {self._root}"
                )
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
        except NotADirectoryError as exc:
            raise _not_a_dir(self._root) from exc

    def ensure_regular_entry(self, name: str) -> os.stat_result:
        if self._dir_fd is not None:
            st = os.stat(name, dir_fd=self._dir_fd, follow_symlinks=False)
        else:
            st = os.lstat(self._entry_path(name))
        _check_regular_stat(st, name)
        return st

    def read_regular_text(self, name: str) -> str:
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        attempts = 1 if self._dir_fd is not None else _MAX_READ_RETRIES
        raw: bytes | None = None
        for _ in range(attempts):
            pre_st = self.ensure_regular_entry(name)
            try:
                if self._dir_fd is not None:
                    fd = os.open(name, flags, dir_fd=self._dir_fd)
                else:
                    fd = os.open(self._entry_path(name), flags)
            except FileNotFoundError:
                raise
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise ValidationError(
                        f"task file cannot be a symlink: {name}"
                    ) from exc
                if exc.errno in _NON_REGULAR_ERRNOS:
                    raise ValidationError(
                        f"task path must be a regular file: {name}"
                    ) from exc
                raise
            try:
                fst = os.fstat(fd)
                if not stat.S_ISREG(fst.st_mode):
                    raise ValidationError(f"task path must be a regular file: {name}")
                if self._dir_fd is None:
                    if not os.path.samestat(pre_st, fst):
                        continue
                    try:
                        post_st = self.ensure_regular_entry(name)
                        entry_path = self._entry_path(name)
                        resolved = Path(os.path.realpath(entry_path, strict=True))
                    except FileNotFoundError:
                        continue
                    except OSError as exc:
                        if exc.errno == errno.ELOOP:
                            raise ValidationError(
                                f"task file cannot be a symlink: {name}"
                            ) from exc
                        raise
                    if not os.path.samestat(fst, post_st):
                        continue
                    if resolved != entry_path:
                        raise ValidationError(
                            f"task file cannot be a symlink or escape root: {name}"
                        )
                chunks: list[bytes] = []
                while True:
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
                raw = b"".join(chunks)
                break
            finally:
                os.close(fd)
        if raw is None:
            raise AgentKitTaskError(
                f"task file changed concurrently during open: {name}"
            )
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValidationError(f"task file is not valid UTF-8: {name}") from exc

    def write_temp(self, payload: bytes) -> str:
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        fd: int | None = None
        tmp_name = ""
        for _ in range(_MAX_TMP_ATTEMPTS):
            tmp_name = f".agentkit-task-tmp-{os.getpid()}-{secrets.token_hex(8)}"
            try:
                if self._dir_fd is not None:
                    fd = os.open(tmp_name, flags, 0o600, dir_fd=self._dir_fd)
                else:
                    fd = os.open(self._entry_path(tmp_name), flags, 0o600)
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
        if os.link in os.supports_follow_symlinks:
            if self._dir_fd is not None:
                os.link(
                    src,
                    dst,
                    src_dir_fd=self._dir_fd,
                    dst_dir_fd=self._dir_fd,
                    follow_symlinks=False,
                )
            else:
                os.link(
                    self._entry_path(src),
                    self._entry_path(dst),
                    follow_symlinks=False,
                )
        elif self._dir_fd is not None:
            os.link(src, dst, src_dir_fd=self._dir_fd, dst_dir_fd=self._dir_fd)
        else:
            os.link(self._entry_path(src), self._entry_path(dst))

    def replace(self, src: str, dst: str) -> None:
        if self._dir_fd is not None:
            os.replace(src, dst, src_dir_fd=self._dir_fd, dst_dir_fd=self._dir_fd)
        else:
            os.replace(self._entry_path(src), self._entry_path(dst))

    def unlink(self, name: str) -> None:
        if self._dir_fd is not None:
            os.unlink(name, dir_fd=self._dir_fd)
        else:
            self._entry_path(name).unlink()

    def unlink_quiet(self, name: str) -> None:
        try:
            self.unlink(name)
        except OSError:
            pass

    def fsync(self, strict: bool = False) -> None:
        if self._dir_fd is not None:
            try:
                os.fsync(self._dir_fd)
            except OSError:
                if strict:
                    raise
            return
        flags = (
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
        )
        try:
            fd = os.open(self._base_dir, flags)
        except OSError:
            if strict:
                raise
            return
        try:
            os.fsync(fd)
        except OSError:
            if strict:
                raise
        finally:
            os.close(fd)

    @contextmanager
    def lock_root(self) -> Generator[None, None, None]:
        fcntl = _import_fcntl()
        lock_name = _ROOT_LOCK_NAME
        flags = (
            os.O_CREAT
            | os.O_RDWR
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        try:
            if self._dir_fd is not None:
                fd = os.open(lock_name, flags, 0o600, dir_fd=self._dir_fd)
            else:
                fd = os.open(self._entry_path(lock_name), flags, 0o600)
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
    if _SUPPORTS_DIR_FD:
        dir_fd = _probe_root(root, lambda path: os.open(path, _DIR_FLAGS))
        if dir_fd is None:
            return None
        try:
            st = os.fstat(dir_fd)
        except BaseException:
            os.close(dir_fd)
            raise
        return PinnedDir(
            dir_fd=dir_fd,
            base_dir=root,
            root=root,
            root_identity=(st.st_dev, st.st_ino),
        )
    st = _stat_dir(root)
    if st is None:
        return None
    base_dir = Path(os.path.realpath(root))
    base_st = _stat_dir(base_dir)
    if base_st is None or (base_st.st_dev, base_st.st_ino) != (st.st_dev, st.st_ino):
        raise AgentKitTaskError(f"task root was replaced during open: {root}")
    return PinnedDir(
        dir_fd=None,
        base_dir=base_dir,
        root=root,
        root_identity=(st.st_dev, st.st_ino),
    )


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
