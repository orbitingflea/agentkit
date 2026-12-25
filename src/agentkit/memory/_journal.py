"""Committed transaction journal and read/write pool locking."""

from __future__ import annotations

import base64
import contextlib
import json
import os
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from typing import Any

from agentkit.memory import (
    TMP_DIRNAME,
    AgentKitMemoryError,
    ExternalMutationError,
    Pool,
    ValidationError,
)
from agentkit.memory._locks import (
    atomic_write_bytes,
    atomic_write_json,
    ensure_real_state_dir,
    ensure_safe_dir,
    fsync_dir,
    pool_lock,
    pools_lock,
    read_regular_bytes,
    sha256_bytes,
    sha256_file_if_exists,
)
from agentkit.memory._pool_core import (
    COPY_MARKER,
    decide_access,
    pool_disk_state,
)

_TX_DIRNAME = "tx"
_COPY_MARKER = COPY_MARKER


def tx_dir_path(state_dir: Path) -> Path:
    """Return `<state_dir>/tx` after creating it safely."""
    real_state = ensure_real_state_dir(state_dir)
    tx_dir = real_state / _TX_DIRNAME
    ensure_safe_dir(tx_dir)
    return tx_dir


def committed_tx_path(state_dir: Path, pool: Pool) -> Path:
    """Return `<state_dir>/tx/<pool>.committed.json`."""
    return tx_dir_path(state_dir) / f"{pool.value}.committed.json"


def build_journal_op(
    rel_path: str,
    *,
    old_sha256: str | None,
    content: bytes | None,
    create_only: bool = False,
) -> dict[str, Any]:
    """Build one serialized WAL op dict for `commit_and_apply_journal_locked`."""
    if content is None:
        return {
            "rel_path": rel_path,
            "old_sha256": old_sha256,
            "new_sha256": None,
            "content_b64": None,
            "delete": True,
            "create_only": False,
        }
    return {
        "rel_path": rel_path,
        "old_sha256": old_sha256,
        "new_sha256": sha256_bytes(content),
        "content_b64": base64.b64encode(content).decode("ascii"),
        "delete": False,
        "create_only": create_only,
    }


def _safe_pool_target(pool_root: Path, rel_path: str) -> Path:
    real_root = Path(os.path.realpath(pool_root))
    target = pool_root / rel_path
    if target.is_symlink():
        raise AgentKitMemoryError(f"target file cannot be a symlink: {target}")
    resolved = Path(os.path.realpath(target.parent)) / target.name
    if not resolved.is_relative_to(real_root):
        raise AgentKitMemoryError(f"operation escapes pool root: {rel_path}")
    return target


def apply_committed_journal_locked(
    committed_path: Path,
    *,
    on_before_op: Callable[[str], None] | None = None,
) -> bool:
    """Idempotently replay Steps 4–5 of a committed journal while holding `LOCK_EX`."""
    if not committed_path.exists():
        return False
    raw = read_regular_bytes(committed_path)
    if raw is None:
        raise AgentKitMemoryError(
            f"committed journal is not a regular file: {committed_path}"
        )
    journal = json.loads(raw.decode("utf-8"))
    if not isinstance(journal, dict):
        raise AgentKitMemoryError(f"corrupt committed journal: {committed_path}")
    Pool(str(journal["pool"]))
    pool_root = Path(journal["pool_root"])
    tmp_dir = pool_root / TMP_DIRNAME
    ensure_safe_dir(tmp_dir)

    for op in journal.get("ops", []):
        rel_path = str(op["rel_path"])
        if on_before_op is not None:
            on_before_op(rel_path)
        target = _safe_pool_target(pool_root, rel_path)
        old_sha: str | None = op["old_sha256"]
        new_sha: str | None = op["new_sha256"]
        current_sha = sha256_file_if_exists(target)
        if current_sha == new_sha:
            continue
        if current_sha != old_sha:
            raise ExternalMutationError(
                f"external mutation detected on {rel_path}: expected {old_sha!r} or "
                f"{new_sha!r}, found {current_sha!r}"
            )
        if op.get("delete"):
            target.unlink()
            fsync_dir(target.parent)
        else:
            content = base64.b64decode(op["content_b64"])
            atomic_write_bytes(
                target,
                content,
                tmp_dir=tmp_dir,
                mode=0o644,
                create_only=bool(op.get("create_only", False)),
            )

    committed_path.unlink(missing_ok=True)
    fsync_dir(committed_path.parent)
    return True


def is_pool_copy(pool_root: Path) -> bool:
    """Whether `pool_root` is a copy of a pool that another machine owns."""
    return pool_disk_state(pool_root) == "copy"


def mark_pool_copy(pool_root: Path) -> None:
    """Make `pool_root` a copy, unless it already holds a pool of its own."""
    decision = decide_access(pool_root, has_url=True, action="apply_owner_update")
    if decision == "deny_already_owned":
        raise ValidationError(
            f"{pool_root} already holds a pool of its own; "
            "use a new directory for the copy of the shared pool"
        )
    if decision != "allow_owner_update":
        raise ValidationError(f"{pool_root} cannot be marked as a copy: {decision}")
    if is_pool_copy(pool_root):
        return
    ensure_safe_dir(pool_root)
    atomic_write_bytes(
        pool_root / _COPY_MARKER, b"", tmp_dir=pool_root / TMP_DIRNAME, mode=0o644
    )


def check_pool_owned(pool_root: Path) -> None:
    """Refuse changes to a pool that another machine owns."""
    decision = decide_access(pool_root, has_url=False, action="mutate_owned")
    if decision == "deny_read_only_copy":
        raise ValidationError(
            f"{pool_root} is a read-only copy; change this pool on the machine that owns it"
        )
    if decision != "allow_owned":
        raise ValidationError(f"{pool_root} cannot be modified: {decision}")


def commit_and_apply_journal_locked(
    *,
    state_dir: Path,
    pool: Pool,
    pool_root: Path,
    ops: Sequence[Mapping[str, Any]],
    from_owner: bool = False,
    on_after_journal_commit: Callable[[Path], None] | None = None,
    on_before_apply_op: Callable[[str], None] | None = None,
) -> None:
    """Persist `committed.json` atomically and replay ops while holding `LOCK_EX`."""
    if not from_owner:
        check_pool_owned(pool_root)
    cpath = committed_tx_path(state_dir, pool)
    payload: dict[str, Any] = {
        "pool": pool.value,
        "pool_root": os.path.realpath(pool_root),
        "ops": list(ops),
    }
    atomic_write_json(cpath, payload)
    if on_after_journal_commit is not None:
        on_after_journal_commit(cpath)
    apply_committed_journal_locked(cpath, on_before_op=on_before_apply_op)


def recover_pending_tx(state_dir: Path, pool: Pool) -> bool:
    """Acquire `LOCK_EX(apply-<pool>.lock)` and replay `committed.json` if present."""
    cpath = committed_tx_path(state_dir, pool)
    if not cpath.exists():
        return False
    with pool_lock(state_dir, pool, "ex"):
        return apply_committed_journal_locked(cpath)


@contextlib.contextmanager
def read_locked_pools(
    state_dir: Path,
    *,
    synced: bool = False,
    local: bool = False,
) -> Generator[None]:
    """Acquire `LOCK_SH` in `synced -> local` order with read-before-serve tx recovery."""
    while True:
        needs_recovery: list[Pool] = []
        with pools_lock(
            state_dir,
            synced_mode="sh" if synced else None,
            local_mode="sh" if local else None,
        ):
            if synced and committed_tx_path(state_dir, Pool.SYNCED).exists():
                needs_recovery.append(Pool.SYNCED)
            if local and committed_tx_path(state_dir, Pool.LOCAL).exists():
                needs_recovery.append(Pool.LOCAL)
            if not needs_recovery:
                yield
                return
        for pool in needs_recovery:
            recover_pending_tx(state_dir, pool)


@contextlib.contextmanager
def write_locked_pool(
    state_dir: Path,
    pool: Pool,
    *,
    lock_synced_sh: bool = False,
) -> Generator[None]:
    """Acquire write locks in `synced -> local` order, replaying committed journals inside lock."""
    synced_mode = "ex" if pool is Pool.SYNCED else ("sh" if lock_synced_sh else None)
    local_mode = "ex" if pool is Pool.LOCAL else None
    while True:
        with pools_lock(
            state_dir,
            synced_mode=synced_mode,
            local_mode=local_mode,
        ):
            need_synced_recovery = (
                lock_synced_sh
                and pool is Pool.LOCAL
                and committed_tx_path(state_dir, Pool.SYNCED).exists()
            )
            if not need_synced_recovery:
                cpath = committed_tx_path(state_dir, pool)
                if cpath.exists():
                    apply_committed_journal_locked(cpath)
                yield
                return
        recover_pending_tx(state_dir, Pool.SYNCED)
