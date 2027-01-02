"""Scheduled Compactor dispatch for `drain --all`: detached spawner."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentkit.memory import AgentKitMemoryError, Pool
from agentkit.memory._config import load_host_config
from agentkit.memory._journal import is_pool_copy
from agentkit.memory._locks import _probe_run_lock, ensure_real_state_dir
from agentkit.memory._quota import load_profile_quota_not_before
from agentkit.memory._store import pool_store_toml_path

if TYPE_CHECKING:
    from agentkit.memory._compactor_context import PoolSnapshot


def load_pool_snapshot(
    pool_root: Path,
    pool: Pool,
    *,
    synced_root: Path | None,
    state_dir: Path,
) -> PoolSnapshot:
    from agentkit.memory._compactor_context import load_pool_snapshot as _load

    return _load(pool_root, pool, synced_root=synced_root, state_dir=state_dir)


def _spawn_compactor(
    pool: Pool,
    state_dir: Path,
    *,
    host_config: Path | None = None,
    auto_push: bool = False,
) -> int | None:
    from agentkit.memory._spawn import _spawn_compactor as _spawn

    return _spawn(pool, state_dir, host_config=host_config, auto_push=auto_push)


def spawn_due_compactors(
    state_dir: Path,
    *,
    host_config: Path | None = None,
    spawn: bool = True,
    now: float | None = None,
    warnings: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Spawn detached Compactor workers for due pools without blocking `drain --all`."""
    try:
        cfg = load_host_config(host_config)
    except (AgentKitMemoryError, OSError):
        return {}
    seat = cfg.compactor.profile
    if not cfg.compactor.enabled or seat is None:
        return {}
    real_state = ensure_real_state_dir(state_dir)
    cur_now = time.time() if now is None else now
    if load_profile_quota_not_before(real_state, seat.name, now=cur_now) is not None:
        return {}
    from agentkit.memory._compactor_scheduler import (
        compactor_lock_path,
        is_within_min_gap,
        load_compactor_state,
    )

    results: dict[str, dict[str, Any]] = {}
    for pool in (Pool.SYNCED, Pool.LOCAL):
        root = cfg.paths.layout.pool_root(pool)
        if (
            root is None
            or is_pool_copy(root)
            or not pool_store_toml_path(root, pool).exists()
        ):
            continue
        lock_path = compactor_lock_path(real_state, pool)
        if not _probe_run_lock(lock_path):
            results[pool.value] = {"status": "busy"}
            continue
        try:
            state = load_compactor_state(real_state, pool)
            if is_within_min_gap(state.last_run_at, cfg.compactor, cur_now):
                results[pool.value] = {"status": "noop"}
                continue
            from agentkit.memory._compactor import select_unit

            unit = select_unit(
                load_pool_snapshot(root, pool, synced_root=None, state_dir=real_state),
                mode="auto",
                channel=None,
                state=state,
                config=cfg,
                state_dir=real_state,
                now=cur_now,
            )
            if unit is None:
                sync_due = False
                if pool is Pool.SYNCED and not is_within_min_gap(
                    state.last_sync_at, cfg.compactor, cur_now
                ):
                    from agentkit.memory._sync_git import has_upstream_remote

                    sync_due = has_upstream_remote(root)
                if not sync_due:
                    results[pool.value] = {"status": "noop"}
                    continue
            entry: dict[str, Any] = {
                "status": "spawned",
                "unit_kind": unit.kind if unit is not None else "sync",
                "channel": unit.channel if unit is not None else None,
            }
            if spawn:
                entry["pid"] = _spawn_compactor(
                    pool,
                    real_state,
                    host_config=host_config,
                    auto_push=(pool is Pool.SYNCED),
                )
            results[pool.value] = entry
        except (AgentKitMemoryError, OSError) as exc:
            if warnings is not None:
                warnings.append(f"compactor spawn {pool.value} failed: {exc}")
            results[pool.value] = {"status": "error", "error": str(exc)}
    return results
