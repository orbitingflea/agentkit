"""Offline Compactor entrypoints: channel patrol/oversized wakes and `run_compactor`."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentkit.memory import HostConfig, Pool, RunnerFn, ValidationError
from agentkit.memory._compactor_buffer import run_buffer_wake
from agentkit.memory._compactor_channel import run_channel_wake
from agentkit.memory._compactor_context import (
    PoolSnapshot,
    RunAccumulator,
    buffer_created_map,
    format_compactor_commit_message,
    load_pool_snapshot,
    log_compactor_run,
)
from agentkit.memory._compactor_scheduler import (
    CompactorState,
    CompactorUnit,
    compactor_lock_path,
    is_within_min_gap,
    load_compactor_state,
    next_unit,
    patrol_sort_key,
    prune_compactor_state,
    record_compactor_outage,
    save_compactor_state,
    sort_buffer_by_age,
)
from agentkit.memory._git_commit import commit_v3_snapshot
from agentkit.memory._journal import check_pool_owned, recover_pending_tx
from agentkit.memory._locks import (
    _trylock_run,
    _unlock_and_unlink,
    ensure_real_state_dir,
)
from agentkit.memory._quota import (
    clear_profile_quota_backoff,
    is_outage_error_kind,
    load_profile_quota_not_before,
)
from agentkit.memory._runners import _resolve_seat_runner
from agentkit.memory._stats_signals import compute_channel_signals
from agentkit.memory._store import validate_pool_roots, verify_v3_store
from agentkit.memory._sync_git import SyncMergeResult, sync_synced_pool

CompactorMode = Literal["auto", "flush", "patrol"]
_SYNC_FAILURE_STATUSES: frozenset[str] = frozenset({"push_failed", "error"})


@dataclass(frozen=True, slots=True)
class CompactorOutcome:
    """Outcome of running one offline Compactor unit on one pool."""

    status: Literal[
        "applied",
        "noop",
        "busy",
        "disabled",
        "quota_blocked",
        "runner_failed",
        "sync_failed",
    ]
    pool: Pool
    mode: str = "auto"
    unit_kind: str = ""
    channel: str | None = None
    changed_files: tuple[str, ...] = ()
    deleted_files: tuple[str, ...] = ()
    created_ids: tuple[str, ...] = ()
    deleted_ids: tuple[str, ...] = ()
    deleted_reasons: tuple[tuple[str, str], ...] = ()
    filed_ids: tuple[str, ...] = ()
    conflicts_resolved: int = 0
    unverified_conflicts: int = 0
    pages_processed: int = 0
    notes: tuple[str, ...] = ()
    error_kind: str | None = None
    error_message: str = ""
    duration_ms: int = 0
    warnings: tuple[str, ...] = ()


def _sync_error_detail(sync_res: SyncMergeResult) -> str:
    return sync_res.error_message or (
        sync_res.warnings[-1] if sync_res.warnings else sync_res.status
    )


def _sync_failed_outcome(
    state_dir: Path,
    *,
    pool: Pool,
    mode: str,
    channel: str | None,
    t0: float,
    acc: RunAccumulator,
    err_kind: str | None,
    err_msg: str,
    state: CompactorState,
    now: float,
) -> CompactorOutcome:
    state.last_run_at = now
    state.last_sync_at = now
    save_compactor_state(state_dir, pool, state)
    dur_ms = int((time.monotonic() - t0) * 1000)
    log_compactor_run(
        state_dir,
        pool=pool,
        mode=mode,
        unit_kind="sync",
        channel=channel,
        status="sync_failed",
        acc=acc,
        duration_ms=dur_ms,
        error_kind=err_kind,
        error_message=err_msg,
    )
    return CompactorOutcome(
        status="sync_failed",
        pool=pool,
        mode=mode,
        unit_kind="sync",
        channel=channel,
        error_kind=err_kind,
        error_message=err_msg,
        duration_ms=dur_ms,
        warnings=tuple(acc.warnings),
    )


def _run_synced_git_step(
    pool_root: Path,
    *,
    state_dir: Path,
    config: HostConfig,
    auto_push: bool,
    acc: RunAccumulator,
) -> tuple[str, str]:
    sync_res = sync_synced_pool(
        pool_root,
        state_dir=state_dir,
        config=config,
        auto_push=auto_push,
    )
    acc.warnings.extend(sync_res.warnings)
    return sync_res.status, _sync_error_detail(sync_res)


def _run_post_sync_step(
    pool_root: Path,
    *,
    pool: Pool,
    state_dir: Path,
    config: HostConfig,
    state: CompactorState,
    pre_sync_status: str,
    now: float,
    acc: RunAccumulator,
) -> tuple[str | None, str]:
    """Run post-wake synced git push and update `last_sync_at`; return `(err_kind, err_msg)` on failure."""
    if pre_sync_status in {"no_repo", "no_remote"}:
        return None, ""
    if pre_sync_status == "fetch_failed":
        state.last_sync_at = now
        save_compactor_state(state_dir, pool, state)
        return None, ""
    s_status, s_msg = _run_synced_git_step(
        pool_root,
        state_dir=state_dir,
        config=config,
        auto_push=True,
        acc=acc,
    )
    if s_status in {"no_repo", "no_remote"}:
        return None, ""
    state.last_sync_at = now
    if s_status == "fetch_failed":
        acc.warnings.append(f"post-sync skipped (remote unreachable): {s_msg}")
        save_compactor_state(state_dir, pool, state)
        return None, ""
    if s_status in _SYNC_FAILURE_STATUSES:
        state.last_run_at = now
        save_compactor_state(state_dir, pool, state)
        return s_status, s_msg
    save_compactor_state(state_dir, pool, state)
    return None, ""


def select_auto_unit_for_pool(
    pool_root: Path,
    pool: Pool,
    *,
    synced_root: Path | None,
    state: CompactorState,
    config: HostConfig,
    state_dir: Path,
    now: float,
) -> CompactorUnit | None:
    """Load pool snapshot, prune stale state, compute 14d signals, and select next auto unit."""
    snap = load_pool_snapshot(
        pool_root, pool, synced_root=synced_root, state_dir=state_dir
    )
    prune_compactor_state(state, snap.routing)
    signals = compute_channel_signals(state_dir, snap.routing, days=14, now=now)
    miss_counts = {s: sig.miss_count_14d for s, sig in signals.items()}
    return next_unit(
        snap.routing,
        state,
        config.compactor,
        now,
        miss_counts=miss_counts,
        buffer_created_at=buffer_created_map(snap),
        enforce_min_gap=False,
    )


def _select_unit(
    snap: PoolSnapshot,
    *,
    pool: Pool,
    mode: CompactorMode,
    channel: str | None,
    config: HostConfig,
    state_dir: Path,
    now: float,
) -> CompactorUnit | None:
    if channel is not None:
        if channel not in snap.routing.channels:
            raise ValidationError(f"channel not found in {pool.value}: {channel!r}")
        return CompactorUnit(
            kind="patrol",
            pool=pool,
            reason=f"explicit channel patrol ({channel})",
            channel=channel,
        )
    if mode == "flush":
        if not snap.routing.buffer_ids:
            return None
        ordered = [
            bid
            for _, bid in sort_buffer_by_age(
                snap.routing.buffer_ids, buffer_created_map(snap)
            )[: config.compactor.buffer_batch_size]
        ]
        return CompactorUnit(
            kind="buffer",
            pool=pool,
            reason="explicit flush",
            buffer_ids=tuple(ordered),
        )
    signals = compute_channel_signals(state_dir, snap.routing, days=14, now=now)
    miss_counts = {s: sig.miss_count_14d for s, sig in signals.items()}
    cands = sorted(
        snap.routing.channels.values(),
        key=lambda c: patrol_sort_key(c, miss_counts),
    )
    if not cands:
        return None
    return CompactorUnit(
        kind="patrol",
        pool=pool,
        reason=f"explicit patrol (checked={cands[0].checked})",
        channel=cands[0].slug,
    )


def run_compactor(
    synced: Path | None,
    local: Path | None,
    *,
    pool: Pool,
    config: HostConfig,
    state_dir: Path,
    mode: CompactorMode = "auto",
    channel: str | None = None,
    runner_override: Mapping[str, RunnerFn] | None = None,
    enforce_min_gap: bool = True,
    auto_commit: bool = True,
    auto_push: bool = False,
    max_input_tokens: int | None = None,
    repo_root: Path | None = None,
    now_fn: Callable[[], float] | None = None,
) -> CompactorOutcome:
    """Run one starvation-free offline Compactor unit on `pool` via `publish()`."""
    t0 = time.monotonic()
    clock = now_fn if now_fn is not None else time.time
    now = clock()
    if channel is not None and mode == "flush":
        raise ValidationError("--channel cannot be combined with --mode flush")
    if auto_push and not auto_commit:
        raise ValidationError("--push cannot be combined with --no-commit")
    layout = validate_pool_roots(synced, local)
    pool_root = layout.pool_root(pool)
    if pool_root is None:
        raise ValidationError(f"{pool.value} pool path is not configured")
    check_pool_owned(pool_root)
    real_state = ensure_real_state_dir(state_dir)
    verify_v3_store(pool_root, pool)

    seat = config.compactor.profile
    if not config.compactor.enabled or seat is None:
        return CompactorOutcome(
            status="disabled",
            pool=pool,
            mode=mode,
            duration_ms=int((time.monotonic() - t0) * 1000),
        )

    if load_profile_quota_not_before(real_state, seat.name, now=now) is not None:
        return CompactorOutcome(
            status="quota_blocked",
            pool=pool,
            mode=mode,
            duration_ms=int((time.monotonic() - t0) * 1000),
        )

    lock_path = compactor_lock_path(real_state, pool)
    lock_fd = _trylock_run(lock_path)
    if lock_fd is None:
        return CompactorOutcome(
            status="busy",
            pool=pool,
            mode=mode,
            duration_ms=int((time.monotonic() - t0) * 1000),
        )

    acc = RunAccumulator()
    try:
        recover_pending_tx(real_state, pool)
        state = load_compactor_state(real_state, pool)
        auto_gated = enforce_min_gap and channel is None and mode == "auto"
        if auto_gated and is_within_min_gap(state.last_run_at, config.compactor, now):
            return CompactorOutcome(
                status="noop",
                pool=pool,
                mode=mode,
                duration_ms=int((time.monotonic() - t0) * 1000),
            )

        sync_cooldown = auto_gated and is_within_min_gap(
            state.last_sync_at, config.compactor, now
        )
        pre_sync_status = ""
        if auto_push and pool is Pool.SYNCED and not sync_cooldown:
            pre_sync_status, s_msg = _run_synced_git_step(
                pool_root,
                state_dir=real_state,
                config=config,
                auto_push=False,
                acc=acc,
            )
            if pre_sync_status == "fetch_failed":
                acc.warnings.append(f"pre-sync skipped (remote unreachable): {s_msg}")
            elif pre_sync_status in _SYNC_FAILURE_STATUSES:
                return _sync_failed_outcome(
                    real_state,
                    pool=pool,
                    mode=mode,
                    channel=channel,
                    t0=t0,
                    acc=acc,
                    err_kind=pre_sync_status,
                    err_msg=s_msg,
                    state=state,
                    now=now,
                )

        synced_root = layout.synced if pool is Pool.LOCAL else None
        if channel is None and mode == "auto":
            unit = select_auto_unit_for_pool(
                pool_root,
                pool,
                synced_root=synced_root,
                state=state,
                config=config,
                state_dir=real_state,
                now=now,
            )
        else:
            snap = load_pool_snapshot(
                pool_root, pool, synced_root=synced_root, state_dir=real_state
            )
            prune_compactor_state(state, snap.routing)
            unit = _select_unit(
                snap,
                pool=pool,
                mode=mode,
                channel=channel,
                config=config,
                state_dir=real_state,
                now=now,
            )
        if unit is None:
            if auto_push and pool is Pool.SYNCED and not sync_cooldown:
                s_err_kind, s_err_msg = _run_post_sync_step(
                    pool_root,
                    pool=pool,
                    state_dir=real_state,
                    config=config,
                    state=state,
                    pre_sync_status=pre_sync_status,
                    now=now,
                    acc=acc,
                )
                if s_err_kind is not None:
                    return _sync_failed_outcome(
                        real_state,
                        pool=pool,
                        mode=mode,
                        channel=None,
                        t0=t0,
                        acc=acc,
                        err_kind=s_err_kind,
                        err_msg=s_err_msg,
                        state=state,
                        now=now,
                    )
            return CompactorOutcome(
                status="noop",
                pool=pool,
                mode=mode,
                duration_ms=int((time.monotonic() - t0) * 1000),
                warnings=tuple(acc.warnings),
            )

        runner = _resolve_seat_runner(
            seat.runner,
            config,
            runner_override,
            reason=f"compactor:{pool.value}:{unit.kind}",
            warnings=acc.warnings,
        )

        wake_fn = run_buffer_wake if unit.kind == "buffer" else run_channel_wake
        ok, err_kind, err_msg, retry_after_s = wake_fn(
            unit=unit,
            pool_root=pool_root,
            synced_root=synced_root,
            state=state,
            config=config,
            seat=seat,
            runner=runner,
            state_dir=real_state,
            now=now,
            max_input_tokens=max_input_tokens,
            acc=acc,
            repo_root=repo_root,
        )
        if ok:
            clear_profile_quota_backoff(real_state, seat.name, now=clock())
        elif is_outage_error_kind(err_kind):
            record_compactor_outage(
                real_state,
                pool,
                state,
                seat_name=seat.name,
                error_kind=err_kind,
                detail=err_msg,
                retry_after_s=retry_after_s,
                now=clock(),
            )

        if auto_commit and (acc.changed_files or acc.deleted_files):
            git_res = commit_v3_snapshot(
                pool_root,
                pool,
                state_dir=real_state,
                message=format_compactor_commit_message(pool, unit.kind, acc),
                auto_push=False,
            )
            acc.warnings.extend(git_res.warnings)

        final_status: Literal["applied", "noop", "runner_failed", "sync_failed"] = (
            "runner_failed"
            if not ok
            else ("applied" if (acc.changed_files or acc.deleted_files) else "noop")
        )
        if ok and auto_push and pool is Pool.SYNCED and not sync_cooldown:
            s_err_kind, s_err_msg = _run_post_sync_step(
                pool_root,
                pool=pool,
                state_dir=real_state,
                config=config,
                state=state,
                pre_sync_status=pre_sync_status,
                now=now,
                acc=acc,
            )
            if s_err_kind is not None:
                final_status = "sync_failed"
                err_kind = s_err_kind
                err_msg = s_err_msg

        dur_ms = int((time.monotonic() - t0) * 1000)
        log_compactor_run(
            real_state,
            pool=pool,
            mode=mode,
            unit_kind=unit.kind,
            channel=unit.channel,
            status=final_status,
            acc=acc,
            duration_ms=dur_ms,
            error_kind=err_kind,
            error_message=err_msg,
        )
        return CompactorOutcome(
            status=final_status,
            pool=pool,
            mode=mode,
            unit_kind=unit.kind,
            channel=unit.channel,
            changed_files=tuple(sorted(set(acc.changed_files))),
            deleted_files=tuple(sorted(set(acc.deleted_files))),
            created_ids=tuple(acc.created_ids),
            deleted_ids=tuple(acc.deleted_ids),
            deleted_reasons=tuple(acc.deleted_reasons),
            filed_ids=tuple(acc.filed_ids),
            conflicts_resolved=acc.conflicts_resolved,
            unverified_conflicts=acc.unverified_conflicts,
            pages_processed=acc.pages_processed,
            notes=tuple(acc.notes),
            error_kind=err_kind,
            error_message=err_msg,
            duration_ms=dur_ms,
            warnings=tuple(acc.warnings),
        )
    finally:
        _unlock_and_unlink(lock_path, lock_fd)
