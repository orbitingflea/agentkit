"""Plain file and directory tree staging, hashing, and read-only locking."""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import stat
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentkit.review import InputError
from agentkit.review._workspace.reflink import _ficlone

_GitPolicy = Literal["allow", "skip", "forbid"]
_EntryKind = Literal["dir", "file", "symlink", "other"]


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


def _copy_file(src: Path, dst: Path) -> None:
    """Copy one regular file via ioctl(FICLONE) when supported, else copy bytes."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(dst.parent, 0o700)
    try:
        with src.open("rb") as sf, dst.open("wb") as df:
            try:
                _ficlone(df.fileno(), sf.fileno())
            except OSError:
                shutil.copyfileobj(sf, df, 1024 * 1024)
        shutil.copystat(src, dst, follow_symlinks=False)
    except OSError as exc:
        dst.unlink(missing_ok=True)
        raise InputError(f"cannot copy {src}: {exc}") from exc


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
) -> list[str]:
    """Copy a plain file or directory into dst without dereferencing escaping symlinks."""
    real_src = Path(os.path.realpath(src))
    try:
        st = os.lstat(real_src)
    except FileNotFoundError as exc:
        raise InputError(f"path does not exist: {src}") from exc
    except OSError as exc:
        raise InputError(f"cannot stat {src}: {exc}") from exc
    if stat.S_ISREG(st.st_mode):
        if st.st_size > max_bytes:
            raise InputError(f"file {src} exceeds max_bytes {max_bytes}")
        _copy_file(real_src, dst / real_src.name)
        return [real_src.name]
    if not stat.S_ISDIR(st.st_mode):
        raise InputError(f"unsupported file kind: {src}")

    total = 0
    files: list[str] = []
    dst.mkdir(parents=True, exist_ok=True)
    os.chmod(dst, 0o700)
    policy: _GitPolicy = "skip" if allow_git_skip else "forbid"
    for entry in walk_tree(real_src, git_policy=policy):
        target_p = dst / entry.rel
        if entry.kind == "dir":
            target_p.mkdir(parents=True, exist_ok=True)
            os.chmod(target_p, 0o700)
        elif entry.kind == "symlink":
            if not _symlink_within(entry.path, real_src):
                raise InputError(f"escaping symlink refused: {entry.path}")
            os.symlink(entry.link_target, target_p)
            files.append(entry.rel.as_posix())
        elif entry.kind == "file":
            total += entry.size
            if total > max_bytes:
                raise InputError(f"input {src} exceeds max_bytes {max_bytes}")
            _copy_file(entry.path, target_p)
            files.append(entry.rel.as_posix())
        else:
            raise InputError(f"special file refused: {entry.path}")
    return sorted(files)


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
