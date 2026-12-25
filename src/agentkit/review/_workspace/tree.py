"""Plain file and directory tree staging, hashing, and read-only locking."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import stat
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentkit.review import InputError
from agentkit.review._workspace import reflink

_GitPolicy = Literal["allow", "skip", "forbid"]
_EntryKind = Literal["dir", "file", "symlink", "other"]
_COPY_CHUNK_BYTES = 262_144
_SRC_OPEN_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
_DST_OPEN_FLAGS = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
_FICLONE_UNSUPPORTED = frozenset(
    {errno.EOPNOTSUPP, errno.EXDEV, errno.EINVAL, errno.ENOSYS, errno.ENOTTY}
)


@dataclass(frozen=True, slots=True)
class _TreeEntry:
    rel: Path
    path: Path
    kind: _EntryKind
    mode: int
    size: int = 0
    link_target: str = ""


def walk_tree(
    root: Path,
    *,
    git_policy: _GitPolicy = "allow",
    topdown: bool = True,
) -> Iterator[_TreeEntry]:
    """Yield every entry under root in sorted order without following symlinks."""
    stack: list[_TreeEntry | tuple[Path, Path]] = [(root, Path())]
    while stack:
        item = stack.pop()
        if isinstance(item, _TreeEntry):
            yield item
            continue
        cur, rel_dir = item
        try:
            with os.scandir(cur) as scan:
                raw_entries = sorted(scan, key=lambda e: e.name)
            children: list[_TreeEntry] = []
            for raw in raw_entries:
                path = cur / raw.name
                if raw.name.lower() == ".git":
                    if git_policy == "skip":
                        continue
                    if git_policy == "forbid":
                        raise InputError(f"folder contains nested .git entry: {path}")
                st = raw.stat(follow_symlinks=False)
                mode, rel = st.st_mode, rel_dir / raw.name
                if stat.S_ISLNK(mode):
                    entry = _TreeEntry(rel, path, "symlink", mode, 0, os.readlink(path))
                elif stat.S_ISDIR(mode):
                    entry = _TreeEntry(rel, path, "dir", mode)
                elif stat.S_ISREG(mode):
                    entry = _TreeEntry(rel, path, "file", mode, st.st_size)
                else:
                    entry = _TreeEntry(rel, path, "other", mode)
                children.append(entry)
        except OSError as exc:
            raise InputError(f"cannot scan {cur}: {exc}") from exc
        for entry in reversed(children):
            if not topdown:
                stack.append(entry)
            if entry.kind == "dir":
                stack.append((entry.path, entry.rel))
            if topdown:
                stack.append(entry)


def _file_header(rel: str | None, size: int) -> bytes:
    return (
        b"F\0"
        if rel is None
        else f"F\0{rel}\0{size}\0".encode("utf-8", "surrogateescape")
    )


class _CopyCtx:
    __slots__ = ("bufs", "dst_dev", "h", "limit_error", "mv", "no_reflink", "reflinked")

    def __init__(self, header: bytes, dst_dev: int, limit_error: str = "") -> None:
        buf = bytearray(_COPY_CHUNK_BYTES)
        self.bufs = (buf,)
        self.mv = memoryview(buf)
        self.h = hashlib.sha256(header)
        self.dst_dev = dst_dev
        self.limit_error = limit_error
        self.no_reflink: set[tuple[int, int]] = set()
        self.reflinked = False

    def _hash_fd(self, fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        while (n := os.readv(fd, self.bufs)) > 0:
            self.h.update(self.mv[:n])

    def _try_ficlone(self, dst_fd: int, src_fd: int, size: int, src_dev: int) -> bool:
        pair = (src_dev, self.dst_dev)
        if size <= 0 or src_dev != self.dst_dev or pair in self.no_reflink:
            return False
        try:
            reflink._ficlone(dst_fd, src_fd)
            return True
        except OSError as exc:
            if exc.errno in _FICLONE_UNSUPPORTED:
                self.no_reflink.add(pair)
            with contextlib.suppress(OSError):
                os.ftruncate(dst_fd, 0)
                os.lseek(dst_fd, 0, os.SEEK_SET)
            return False

    def copy_file(
        self, src: Path, dst: Path, rel: str | None = None, max_bytes: int | None = None
    ) -> int:
        src_fd = dst_fd = -1
        created_dst = False
        cap_msg = self.limit_error or f"file {src} exceeds max_bytes {max_bytes}"
        try:
            try:
                src_fd = os.open(src, _SRC_OPEN_FLAGS)
                fst = os.fstat(src_fd)
                if not stat.S_ISREG(fst.st_mode):
                    raise InputError(f"special file refused: {src}")
                expected = fst.st_size
                if max_bytes is not None and expected > max_bytes:
                    raise InputError(cap_msg)
                dst_fd = os.open(dst, _DST_OPEN_FLAGS, 0o600)
                created_dst = True
                if self._try_ficlone(dst_fd, src_fd, expected, fst.st_dev):
                    copied = os.fstat(dst_fd).st_size
                    if max_bytes is not None and copied > max_bytes:
                        raise InputError(cap_msg)
                    self.h.update(_file_header(rel, copied))
                    self._hash_fd(dst_fd)
                    self.reflinked = True
                else:
                    saved = self.h.copy() if rel is not None else None
                    self.h.update(_file_header(rel, expected))
                    copied = 0
                    while (n := os.readv(src_fd, self.bufs)) > 0:
                        copied += n
                        if max_bytes is not None and copied > max_bytes:
                            raise InputError(cap_msg)
                        chunk = self.mv[:n]
                        while chunk:
                            chunk = chunk[os.write(dst_fd, chunk) :]
                        self.h.update(self.mv[:n])
                    if saved is not None and copied != expected:
                        self.h = saved
                        self.h.update(_file_header(rel, copied))
                        self._hash_fd(dst_fd)
                os.utime(dst_fd, ns=(fst.st_atime_ns, fst.st_mtime_ns))
                os.fchmod(dst_fd, stat.S_IMODE(fst.st_mode))
                created_dst = False
                return copied
            except OSError as exc:
                raise InputError(f"cannot copy {src}: {exc}") from exc
        finally:
            for fd in (src_fd, dst_fd):
                if fd != -1:
                    with contextlib.suppress(OSError):
                        os.close(fd)
            if created_dst:
                with contextlib.suppress(OSError):
                    dst.unlink()


def _copy_file_reflink(
    src: Path, dst: Path, *, max_bytes: int | None = None, limit_error: str = ""
) -> str:
    """Copy one regular file in-process via FICLONE or buffered I/O and hash it."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(dst.parent, 0o700)
    ctx = _CopyCtx(b"", os.lstat(dst.parent).st_dev, limit_error)
    ctx.copy_file(src, dst, max_bytes=max_bytes)
    return ctx.h.hexdigest()


def _symlink_within(link: Path, root: Path) -> bool:
    """Verify a symlink stays inside root at every resolution step."""
    real_root = Path(os.path.realpath(root))
    cur = Path(os.path.realpath(link.parent))
    if cur != real_root and not cur.is_relative_to(real_root):
        return False
    pending, hops = [link.name], 0
    while pending:
        part = pending.pop(0)
        if not part or part == ".":
            continue
        if part == "..":
            if cur == real_root:
                return False
            cur = cur.parent
            continue
        cand = cur / part
        try:
            st = os.lstat(cand)
        except (FileNotFoundError, NotADirectoryError):
            cur = cand
            continue
        except OSError:
            return False
        if not stat.S_ISLNK(st.st_mode):
            cur = cand
            continue
        hops += 1
        try:
            target = os.readlink(cand)
        except OSError:
            return False
        if hops > 40 or not target or os.path.isabs(target):
            return False
        pending[:0] = target.split("/")
    return hops > 0


def _copy_plain_tree(
    src: Path, dst: Path, *, max_bytes: int, allow_git_skip: bool
) -> tuple[list[str], str, bool]:
    """Copy a plain file or directory into dst and compute its tree SHA-256 digest."""
    real_src = Path(os.path.realpath(src))
    try:
        st = os.lstat(real_src)
    except FileNotFoundError as exc:
        raise InputError(f"path does not exist: {src}") from exc
    except OSError as exc:
        raise InputError(f"cannot stat {src}: {exc}") from exc
    if stat.S_ISREG(st.st_mode):
        cap_msg = f"file {src} exceeds max_bytes {max_bytes}"
        if st.st_size > max_bytes:
            raise InputError(cap_msg)
        dst.mkdir(parents=True, exist_ok=True)
        os.chmod(dst, 0o700)
        ctx = _CopyCtx(b"D\0.\0", os.lstat(dst).st_dev, cap_msg)
        ctx.copy_file(real_src, dst / real_src.name, real_src.name, max_bytes)
        return [real_src.name], ctx.h.hexdigest(), ctx.reflinked
    if not stat.S_ISDIR(st.st_mode):
        raise InputError(f"unsupported file kind: {src}")

    total = 0
    files: list[str] = []
    dst.mkdir(parents=True, exist_ok=True)
    os.chmod(dst, 0o700)
    cap_msg = f"input {src} exceeds max_bytes {max_bytes}"
    ctx = _CopyCtx(b"D\0.\0", os.lstat(dst).st_dev, cap_msg)
    policy: _GitPolicy = "skip" if allow_git_skip else "forbid"
    for entry in walk_tree(real_src, git_policy=policy):
        target_p = dst / entry.rel
        rel = entry.rel.as_posix()
        if entry.kind == "dir":
            target_p.mkdir(parents=True, exist_ok=True)
            os.chmod(target_p, 0o700)
            ctx.h.update(f"D\0{rel}\0".encode("utf-8", "surrogateescape"))
        elif entry.kind == "symlink":
            if not _symlink_within(entry.path, real_src):
                raise InputError(f"escaping symlink refused: {entry.path}")
            os.symlink(entry.link_target, target_p)
            files.append(rel)
            ctx.h.update(
                f"L\0{rel}\0{entry.link_target}\0".encode("utf-8", "surrogateescape")
            )
        elif entry.kind == "file":
            remaining = max_bytes - total
            if entry.size > remaining:
                raise InputError(cap_msg)
            total += ctx.copy_file(entry.path, target_p, rel, remaining)
            files.append(rel)
        else:
            raise InputError(f"special file refused: {entry.path}")
    return sorted(files), ctx.h.hexdigest(), ctx.reflinked


def _hash_file(path: Path, update: Callable[[bytes], object]) -> None:
    try:
        with path.open("rb") as fh:
            while chunk := fh.read(65536):
                update(chunk)
    except OSError as exc:
        raise InputError(f"cannot read {path}: {exc}") from exc


def _digest_tree(path: Path) -> str:
    h = hashlib.sha256()
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise InputError(f"cannot stat {path}: {exc}") from exc
    if stat.S_ISREG(st.st_mode):
        h.update(b"F\0")
        _hash_file(path, h.update)
        return h.hexdigest()
    if not stat.S_ISDIR(st.st_mode):
        raise InputError(f"unsupported file kind: {path}")
    h.update(b"D\0.\0")
    for entry in walk_tree(path):
        rel = entry.rel.as_posix()
        if entry.kind == "dir":
            h.update(f"D\0{rel}\0".encode("utf-8", "surrogateescape"))
        elif entry.kind == "symlink":
            h.update(
                f"L\0{rel}\0{entry.link_target}\0".encode("utf-8", "surrogateescape")
            )
        elif entry.kind == "file":
            h.update(f"F\0{rel}\0{entry.size}\0".encode("utf-8", "surrogateescape"))
            _hash_file(entry.path, h.update)
    return h.hexdigest()


def _lock_readonly(root: Path) -> None:
    """Strip write bits on a staged directory tree (bottom-up)."""
    for entry in walk_tree(root, topdown=False):
        if entry.kind != "symlink":
            with contextlib.suppress(OSError):
                os.chmod(entry.path, stat.S_IMODE(entry.mode) & ~0o222)
    with contextlib.suppress(OSError):
        os.chmod(root, stat.S_IMODE(os.lstat(root).st_mode) & ~0o222)
