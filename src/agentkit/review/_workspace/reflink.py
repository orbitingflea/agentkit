"""Linux ioctl(FICLONE) copy-on-write git checkout seeding with OID verification."""

from __future__ import annotations

import contextlib
import hashlib
import os
import platform
import shutil
import stat
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from agentkit.review._git import RepoInfo, run_git

# Linux ioctl(FICLONE) = _IOW(0x94, 9, int) for generic asm-generic/ioctl.h arches.
_FICLONE = 0x40049409
_FICLONE_ARCHS: frozenset[str] = frozenset(
    {
        "x86_64",
        "amd64",
        "aarch64",
        "arm64",
        "i386",
        "i686",
        "armv7l",
        "riscv64",
        "s390x",
        "loongarch64",
    }
)
_HASH_CHUNK_BYTES = 1024 * 1024
_SMUDGE_ATTRS: tuple[str, ...] = ("eol", "ident", "working-tree-encoding")


@dataclass(frozen=True, slots=True)
class _BlobEntry:
    raw_rel: bytes
    parent_parts: tuple[bytes, ...]
    leaf: bytes
    is_exec: bool
    oid_bytes: bytes
    size: int


def _can_ficlone() -> bool:
    return (
        fcntl is not None
        and sys.platform == "linux"
        and platform.machine().lower() in _FICLONE_ARCHS
    )


def _ficlone(dst_fd: int, src_fd: int) -> None:
    """Clone src_fd data extents into dst_fd via Linux ioctl(FICLONE)."""
    assert fcntl is not None
    fcntl.ioctl(dst_fd, _FICLONE, src_fd)


def _is_safe_git_rel_bytes(raw_rel: bytes) -> bool:
    """Reject empty, absolute, NUL, dot/dot-dot, or .git paths from ls-tree."""
    if not raw_rel or raw_rel.startswith(b"/") or raw_rel.endswith(b"/"):
        return False
    if b"\0" in raw_rel:
        return False
    return all(
        part not in (b"", b".", b"..") and part.lower() != b".git"
        for part in raw_rel.split(b"/")
    )


def _smudged_paths(
    stage_code: Path, git_env: dict[str, str], entries: list[_BlobEntry]
) -> set[bytes] | None:
    """Return paths whose checkout bytes differ from raw git blob bytes."""
    if not entries:
        return set()
    proc = run_git(
        stage_code,
        "check-attr",
        "--cached",
        "-z",
        "--stdin",
        *_SMUDGE_ATTRS,
        stdin=b"\0".join(e.raw_rel for e in entries) + b"\0",
        extra_env=git_env,
        check=False,
    )
    if proc.returncode != 0:
        return None
    parts = proc.stdout.split(b"\0")
    if parts[-1] != b"" or len(parts) - 1 != 3 * len(_SMUDGE_ATTRS) * len(entries):
        return None
    flagged: set[bytes] = set()
    for i in range(0, len(parts) - 2, 3):
        rel_b, attr_b, val_b = parts[i], parts[i + 1], parts[i + 2]
        if attr_b == b"eol" and val_b in (b"unspecified", b"unset", b"lf"):
            continue
        if attr_b == b"ident" and val_b in (b"unspecified", b"unset"):
            continue
        if attr_b == b"working-tree-encoding" and val_b in (b"unspecified", b"unset"):
            continue
        flagged.add(rel_b)
    return flagged


def _verify_cloned_blob(
    dst_fd: int, size: int, oid_bytes: bytes, hash_ctor: Callable[[bytes], Any]
) -> bool:
    """Hash a private CoW-cloned fd against git's raw blob OID."""
    try:
        os.lseek(dst_fd, 0, os.SEEK_SET)
        h = hash_ctor(f"blob {size}\0".encode("ascii"))
        total = 0
        while True:
            want = min(_HASH_CHUNK_BYTES, size - total + 1)
            chunk = os.read(dst_fd, want)
            if not chunk:
                break
            total += len(chunk)
            if total > size:
                return False
            h.update(chunk)
        return total == size and h.digest() == oid_bytes
    except OSError:
        return False


class _DirStack:
    """O_NOFOLLOW directory descriptor stack pinned to a root fd."""

    def __init__(self, root_fd: int, *, create: bool = False) -> None:
        self._root_fd = root_fd
        self._create = create
        self._stack: list[tuple[bytes, int]] = []
        self._seen_created: set[bytes] = set()

    def enter(self, parts: tuple[bytes, ...]) -> tuple[int, tuple[bytes, ...] | None]:
        """Return fd for `parts`, or (-1, failing_prefix) if opening fails."""
        common = 0
        limit = min(len(self._stack), len(parts))
        while common < limit and self._stack[common][0] == parts[common]:
            common += 1
        while len(self._stack) > common:
            _, old_fd = self._stack.pop()
            with contextlib.suppress(OSError):
                os.close(old_fd)
        cur_fd = self._stack[-1][1] if self._stack else self._root_fd
        dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        for idx in range(common, len(parts)):
            part = parts[idx]
            rel_prefix = b"/".join(parts[: idx + 1])
            if self._create and rel_prefix not in self._seen_created:
                try:
                    os.mkdir(part, 0o777, dir_fd=cur_fd)
                except FileExistsError:
                    pass
                except OSError:
                    return -1, parts[: idx + 1]
                self._seen_created.add(rel_prefix)
            try:
                next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
            except OSError:
                return -1, parts[: idx + 1]
            self._stack.append((part, next_fd))
            cur_fd = next_fd
        return cur_fd, None

    def close(self) -> None:
        while self._stack:
            _, old_fd = self._stack.pop()
            with contextlib.suppress(OSError):
                os.close(old_fd)
        if self._root_fd != -1:
            with contextlib.suppress(OSError):
                os.close(self._root_fd)
            self._root_fd = -1


def _checkout_reflink(
    repo: RepoInfo, diff_base: str, stage_code: Path, dest_git: Path
) -> bool:
    """Seed stage_code via ioctl(FICLONE) and verify raw blob OIDs directly.

    Treats repo.work_tree strictly as untrusted bytes (runs zero git commands
    or subprocesses against it). Returns True only when stage_code is fully
    checked out at diff_base with at least one verified CoW-reflinked file.
    """
    wt = repo.work_tree
    if wt is None or not _can_ficlone():
        return False
    hash_map: dict[str, tuple[Callable[[bytes], Any], int]] = {
        "sha1": (hashlib.sha1, 20),
        "sha256": (hashlib.sha256, 32),
    }
    hash_spec = hash_map.get(repo.object_format)
    if hash_spec is None:
        return False
    hash_ctor, digest_len = hash_spec

    git_env = {"GIT_DIR": str(dest_git), "GIT_WORK_TREE": str(stage_code)}

    def _drop_index() -> bool:
        (dest_git / "index").unlink(missing_ok=True)
        return False

    def _reset_stage() -> bool:
        for child in list(stage_code.iterdir()):
            if child.name == ".git":
                continue
            if not child.is_symlink() and child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink(missing_ok=True)
        return _drop_index()

    read_res = run_git(
        stage_code, "read-tree", diff_base, extra_env=git_env, check=False
    )
    if read_res.returncode != 0:
        return _drop_index()

    tree_res = run_git(
        dest_git,
        "ls-tree",
        "-r",
        "-z",
        "-l",
        diff_base,
        extra_env={"GIT_DIR": str(dest_git)},
        check=False,
    )
    if tree_res.returncode != 0:
        return _drop_index()
    tree_out = tree_res.stdout
    candidates: list[_BlobEntry] = []
    attr_paths: list[bytes] = []
    fallback_paths: list[bytes] = []
    seen_folded: set[str] = set()
    dir_folded: dict[str, bytes] = {}
    has_gitattributes = False

    for raw in tree_out.split(b"\0"):
        if not raw:
            continue
        meta, sep, raw_rel = raw.partition(b"\t")
        parts = meta.split()
        if sep != b"\t" or len(parts) != 4 or not _is_safe_git_rel_bytes(raw_rel):
            return _drop_index()
        folded_rel = raw_rel.decode("utf-8", "surrogateescape").casefold()
        if folded_rel in seen_folded:
            return _drop_index()
        seen_folded.add(folded_rel)
        segs = raw_rel.split(b"/")
        for depth in range(1, len(segs)):
            prefix = b"/".join(segs[:depth])
            folded_prefix = prefix.decode("utf-8", "surrogateescape").casefold()
            prev = dir_folded.setdefault(folded_prefix, prefix)
            if prev != prefix:
                return _drop_index()

        mode, obj_type, oid_b, size_b = parts
        leaf = segs[-1]
        leaf_folded = leaf.decode("utf-8", "surrogateescape").casefold()
        is_regular = obj_type == b"blob" and mode in (b"100644", b"100755")
        is_special = (obj_type == b"blob" and mode == b"120000") or (
            obj_type == b"commit" and mode == b"160000"
        )
        if not is_regular and not is_special:
            return _drop_index()
        if leaf_folded == ".gitattributes":
            if leaf != b".gitattributes" or not is_regular:
                return _drop_index()
            has_gitattributes = True
            attr_paths.append(raw_rel)
            continue
        if is_special or leaf_folded == ".gitmodules":
            fallback_paths.append(raw_rel)
            continue
        try:
            blob_size = int(size_b)
            oid_bytes = bytes.fromhex(oid_b.decode("ascii"))
        except (UnicodeDecodeError, ValueError):
            return _drop_index()
        if blob_size < 0 or len(oid_bytes) != digest_len:
            return _drop_index()
        if blob_size == 0:
            fallback_paths.append(raw_rel)
        else:
            candidates.append(
                _BlobEntry(
                    raw_rel=raw_rel,
                    parent_parts=tuple(segs[:-1]),
                    leaf=leaf,
                    is_exec=mode == b"100755",
                    oid_bytes=oid_bytes,
                    size=blob_size,
                )
            )

    if any(p in dir_folded for p in seen_folded):
        return _drop_index()

    if has_gitattributes and candidates:
        smudged = _smudged_paths(stage_code, git_env, candidates)
        if smudged is None:
            return _drop_index()
        kept: list[_BlobEntry] = []
        for entry in candidates:
            if entry.raw_rel in smudged:
                fallback_paths.append(entry.raw_rel)
            else:
                kept.append(entry)
        candidates = kept

    if not candidates:
        return _drop_index()

    candidates.sort(key=lambda e: (e.parent_parts, e.leaf))
    try:
        wt_fd = os.open(wt, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return _drop_index()
    try:
        dst_root_fd = os.open(
            stage_code,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        )
    except OSError:
        with contextlib.suppress(OSError):
            os.close(wt_fd)
        return _drop_index()

    src_stack = _DirStack(wt_fd)
    dst_stack = _DirStack(dst_root_fd, create=True)
    probed = False
    cloned_count = 0
    dead_src_prefix: tuple[bytes, ...] | None = None
    leaf_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    dst_flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    aborted = False

    try:
        for entry in candidates:
            if (
                dead_src_prefix is not None
                and entry.parent_parts[: len(dead_src_prefix)] == dead_src_prefix
            ):
                fallback_paths.append(entry.raw_rel)
                continue
            dead_src_prefix = None
            src_dir_fd, bad_prefix = src_stack.enter(entry.parent_parts)
            if bad_prefix is not None:
                dead_src_prefix = bad_prefix
                fallback_paths.append(entry.raw_rel)
                continue
            try:
                st = os.stat(entry.leaf, dir_fd=src_dir_fd, follow_symlinks=False)
            except OSError:
                fallback_paths.append(entry.raw_rel)
                continue
            if not stat.S_ISREG(st.st_mode) or st.st_size != entry.size:
                fallback_paths.append(entry.raw_rel)
                continue

            src_fd = -1
            dst_fd = -1
            dst_dir_fd = -1
            created_dst = False
            try:
                src_fd = os.open(entry.leaf, leaf_flags, dir_fd=src_dir_fd)
                fst = os.fstat(src_fd)
                if not stat.S_ISREG(fst.st_mode) or fst.st_size != entry.size:
                    fallback_paths.append(entry.raw_rel)
                    continue
                dst_dir_fd, dst_err = dst_stack.enter(entry.parent_parts)
                if dst_err is not None:
                    aborted = True
                    break
                dst_mode = 0o777 if entry.is_exec else 0o666
                dst_fd = os.open(entry.leaf, dst_flags, dst_mode, dir_fd=dst_dir_fd)
                created_dst = True
                try:
                    _ficlone(dst_fd, src_fd)
                except OSError:
                    if not probed:
                        aborted = True
                        break
                    fallback_paths.append(entry.raw_rel)
                    continue
                probed = True
                close_src = src_fd
                src_fd = -1
                with contextlib.suppress(OSError):
                    os.close(close_src)
                if _verify_cloned_blob(dst_fd, entry.size, entry.oid_bytes, hash_ctor):
                    created_dst = False
                    cloned_count += 1
                else:
                    fallback_paths.append(entry.raw_rel)
            except OSError:
                fallback_paths.append(entry.raw_rel)
            finally:
                if src_fd != -1:
                    with contextlib.suppress(OSError):
                        os.close(src_fd)
                if dst_fd != -1:
                    with contextlib.suppress(OSError):
                        os.close(dst_fd)
                if created_dst and dst_dir_fd != -1:
                    with contextlib.suppress(OSError):
                        os.unlink(entry.leaf, dir_fd=dst_dir_fd)
    finally:
        src_stack.close()
        dst_stack.close()

    if aborted or cloned_count == 0:
        return _reset_stage()

    tail_paths = [
        *fallback_paths,
        *sorted(attr_paths, key=lambda p: p.count(b"/"), reverse=True),
    ]
    if tail_paths:
        co_res = run_git(
            stage_code,
            "checkout-index",
            "-f",
            "-q",
            "-z",
            "--stdin",
            stdin=b"\0".join(tail_paths) + b"\0",
            extra_env=git_env,
            check=False,
        )
        if co_res.returncode != 0:
            return _reset_stage()
    refresh_env = {**git_env, "GIT_ATTR_SOURCE": diff_base}
    refresh = run_git(
        stage_code,
        "update-index",
        "--refresh",
        extra_env=refresh_env,
        check=False,
    )
    if refresh.returncode != 0:
        return _reset_stage()
    return True
