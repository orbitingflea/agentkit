from __future__ import annotations

import fcntl
import os
import re
import stat
from collections.abc import Generator
from contextlib import ExitStack, contextmanager, suppress
from hashlib import sha256
from pathlib import Path

from agentkit.agent._view_archive_config import ArchiveConfig

_CAP = 100_000_000
_LIMIT = _CAP - 32 - 16 * ((_CAP + 65535) // 65536)
_OBJECT = re.compile(r"[0-9a-f]{64}\.(?:gz|batch)")
_READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK


def _checked_size(fd: int, name: str, total: int | None) -> int:
    info = os.fstat(fd)
    if (
        not stat.S_ISREG(info.st_mode)
        or not 0 < info.st_size <= _LIMIT
        or (total is not None and info.st_size != total)
    ):
        raise ValueError(name)
    return info.st_size


@contextmanager
def _source(
    root: Path, name: str, total: int | None
) -> Generator[tuple[int, int], None, None]:
    directory = os.open(root, _READ | os.O_DIRECTORY)
    try:
        fd = os.open(name, _READ, dir_fd=directory)
    finally:
        os.close(directory)
    try:
        yield fd, _checked_size(fd, name, total)
    finally:
        os.close(fd)


@contextmanager
def _cache_directory(cache: Path, config: ArchiveConfig) -> Generator[int, None, None]:
    roots = []
    try:
        local = cache.resolve()
        for root in (config.pack_dir, config.archive_dir):
            if root is not None:
                remote = root.resolve()
                if local.is_relative_to(remote) or remote.is_relative_to(local):
                    raise ValueError(cache)
                with suppress(FileNotFoundError):
                    roots.append(root.stat())
    except RuntimeError as exc:
        raise ValueError(cache) from exc
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    parent = os.open(cache, _READ | os.O_DIRECTORY)
    try:
        parent_info = os.fstat(parent)
        if any(os.path.samestat(parent_info, root) for root in roots):
            raise ValueError(cache)
        with suppress(FileExistsError):
            os.mkdir("pack1", 0o700, dir_fd=parent)
        directory = os.open("pack1", _READ | os.O_DIRECTORY, dir_fd=parent)
    finally:
        os.close(parent)
    try:
        info = os.fstat(directory)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError(cache)
        if any(os.path.samestat(info, root) for root in roots):
            raise ValueError(cache)
        yield directory
    finally:
        os.close(directory)


def _trim(directory: int, budget: int) -> None:
    entries = []
    with os.scandir(directory) as files:
        for entry in files:
            if not _OBJECT.fullmatch(entry.name):
                continue
            info = entry.stat(follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                continue
            entries.append((info.st_mtime_ns, entry.name, info.st_size))
            budget -= info.st_size
    if budget >= 0:
        return
    for _, name, size in sorted(entries):
        os.unlink(name, dir_fd=directory)
        budget += size
        if budget >= 0:
            break


def _copy(source: int, fd: int, name: str, size: int) -> None:
    digest = sha256()
    with os.fdopen(fd, "wb", closefd=False) as target:
        remaining = size
        while remaining:
            chunk = os.read(source, min(remaining, 1 << 20))
            if not chunk:
                raise ValueError(name)
            remaining -= len(chunk)
            digest.update(chunk)
            target.write(chunk)
    if os.read(source, 1) or digest.hexdigest() != name[:64]:
        raise ValueError(name)
    os.lseek(fd, 0, os.SEEK_SET)


@contextmanager
def _fill_lock(directory: int, name: str) -> Generator[None, None, None]:
    lock = f".{name}.lock"
    while True:
        fd = os.open(lock, _READ | os.O_CREAT, 0o600, dir_fd=directory)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            info = os.fstat(fd)
            if info.st_nlink == 0:
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError(name)
            try:
                yield
            finally:
                os.unlink(lock, dir_fd=directory)
            return
        finally:
            os.close(fd)


def _fill(
    directory: int,
    root: Path,
    name: str,
    total: int | None,
    limit: int,
    files: ExitStack,
) -> tuple[int, int]:
    source, size = files.enter_context(_source(root, name, total))
    if size > limit:
        return source, size
    partial = f".{name}.partial"
    with suppress(FileNotFoundError):
        os.unlink(partial, dir_fd=directory)
    flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW
    fd = os.open(partial, flags, 0o600, dir_fd=directory)
    files.callback(os.close, fd)
    try:
        _copy(source, fd, name, size)
        os.fsync(fd)
        fcntl.flock(directory, fcntl.LOCK_EX)
        _trim(directory, limit - size)
        os.replace(partial, name, src_dir_fd=directory, dst_dir_fd=directory)
        os.fsync(directory)
        return fd, size
    finally:
        with suppress(FileNotFoundError):
            os.unlink(partial, dir_fd=directory)


def _hit(
    directory: int, name: str, total: int | None, files: ExitStack
) -> tuple[int, int] | None:
    try:
        fd = os.open(name, _READ, dir_fd=directory)
    except FileNotFoundError:
        return None
    files.callback(os.close, fd)
    size = _checked_size(fd, name, total)
    if os.fstat(fd).st_nlink > 1:
        raise ValueError(name)
    os.utime(fd)
    return fd, size


@contextmanager
def open_object(
    root: Path | ArchiveConfig, name: str, total: int | None
) -> Generator[tuple[int, int], None, None]:
    if not _OBJECT.fullmatch(name):
        raise ValueError(name)
    remote = root.pack_dir if isinstance(root, ArchiveConfig) else root
    if remote is None:
        raise ValueError(name)
    if (
        not isinstance(root, ArchiveConfig)
        or root.cache_dir is None
        or (total is not None and total > root.cache_max_bytes)
    ):
        with _source(remote, name, total) as result:
            yield result
        return

    with ExitStack() as files:
        with _cache_directory(root.cache_dir, root) as directory:
            result = _hit(directory, name, total, files)
            if result is None:
                with _fill_lock(directory, name):
                    result = _hit(directory, name, total, files) or _fill(
                        directory, remote, name, total, root.cache_max_bytes, files
                    )
        yield result
