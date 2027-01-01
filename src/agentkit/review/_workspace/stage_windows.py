"""Staging directories on Windows, locked through the sentinel file inside each one."""

from __future__ import annotations

import contextlib
import os
import shutil
import stat
import tempfile
from collections.abc import Generator
from pathlib import Path

from agentkit.agent import remove_lock_file, try_lock_file
from agentkit.review import ConfigError, InputError
from agentkit.review._workspace.stage import (
    _ACTIVE_PROTECTED_DIRS,
    _MANAGED_STAGE_PREFIXES,
    _SENTINEL,
    _STAGE_PREFIX,
    StageBusy,
)
from agentkit.review._workspace.tree import is_junction, walk_tree


def remove_stage(stage: Path, lock_fd: int) -> bool:
    """Empty ``stage``, release its lock, and delete it when nothing is left."""
    sentinel = stage / _SENTINEL
    try:
        emptied = _empty_stage(stage, sentinel)
    except BaseException:
        os.close(lock_fd)
        raise
    # A stage that still holds files keeps its sentinel, so a later run can retry.
    if not emptied:
        os.close(lock_fd)
        return False
    remove_lock_file(lock_fd, sentinel)
    with contextlib.suppress(OSError):
        stage.rmdir()
    return not stage.exists()


def _empty_stage(stage: Path, sentinel: Path) -> bool:
    """Delete all but ``sentinel`` and tell whether nothing else is left."""
    # Windows deletes only writable files and folders, and most of a stage is locked.
    for entry in walk_tree(stage):
        if entry.kind in {"dir", "file"}:
            os.chmod(entry.path, 0o700)
    for child in stage.iterdir():
        if child != sentinel:
            shutil.rmtree(child, ignore_errors=True)
            with contextlib.suppress(OSError):
                child.unlink(missing_ok=True)
    return all(child == sentinel for child in stage.iterdir())


def _reap_stale_stages(
    staging: Path, protected_dirs: frozenset[tuple[int, int]]
) -> None:
    for stage in staging.iterdir():
        if not stage.name.startswith(_MANAGED_STAGE_PREFIXES):
            continue
        with contextlib.suppress(OSError, InputError):
            st = stage.lstat()
            if not stat.S_ISDIR(st.st_mode) or is_junction(st):
                continue
            sentinel = stage / _SENTINEL
            if (st.st_dev, st.st_ino) in protected_dirs or not sentinel.is_file():
                continue
            fd = try_lock_file(sentinel)
            if fd is not None:
                remove_stage(stage, fd)


@contextlib.contextmanager
def open_stage(
    staging_dir: Path,
    *,
    prefix: str = _STAGE_PREFIX,
    protected_dirs: frozenset[tuple[int, int]] = frozenset(),
) -> Generator[Path, None, None]:
    """Create a locked managed stage directory, and delete it afterwards."""
    if prefix not in _MANAGED_STAGE_PREFIXES:
        raise ValueError(f"unsupported stage prefix: {prefix!r}")
    staging = Path(os.path.realpath(staging_dir))
    effective_protected = _ACTIVE_PROTECTED_DIRS.get() | protected_dirs
    with contextlib.suppress(OSError):
        _reap_stale_stages(staging, effective_protected)
    try:
        stage = Path(tempfile.mkdtemp(prefix=prefix, dir=staging))
    except OSError as exc:
        raise ConfigError(f"cannot create a stage in {staging}: {exc}") from exc
    fd = try_lock_file(stage / _SENTINEL)
    if fd is None:
        with contextlib.suppress(OSError):
            stage.rmdir()
        raise ConfigError(f"cannot lock a stage in staging_dir {staging}")
    token = _ACTIVE_PROTECTED_DIRS.set(effective_protected)
    try:
        yield stage
    except StageBusy:
        # Seat threads may still read the stage; this process keeps the lock until it
        # ends, and a later run deletes the stage.
        raise
    except BaseException:
        with contextlib.suppress(OSError, InputError):
            remove_stage(stage, fd)
        raise
    else:
        with contextlib.suppress(OSError, InputError):
            remove_stage(stage, fd)
    finally:
        _ACTIVE_PROTECTED_DIRS.reset(token)
