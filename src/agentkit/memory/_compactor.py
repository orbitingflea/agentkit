"""Offline Compactor entrypoint: choose one unit for one pool, run its wake, and sync."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from agentkit.memory import HostConfig, Pool, RunnerFn, SeatProfile, ValidationError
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
from agentkit.memory._compactor_wake import Wake, WakeError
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
from agentkit.memory._sync_git import sync_synced_pool

CompactorMode = Literal["auto", "flush", "patrol"]
CompactorStatus = Literal[
    "applied",
    "noop",
    "busy",
    "disabled",
    "quota_blocked",
    "runner_failed",
    "sync_failed",
]


@dataclass(frozen=True, slots=True)
class CompactorOutcome:
    """Outcome of running one offline Compactor unit on one pool."""

    status: CompactorStatus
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


class _SyncFailed(Exception):
    """The git sync of the synced pool ended with an error the user must see."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def select_unit(
    snap: PoolSnapshot,
    *,
    mode: CompactorMode,
    channel: str | None,
    state: CompactorState,
    config: HostConfig,
    state_dir: Path,
    now: float,
) -> CompactorUnit | None:
    """Drop state of removed channels and items, then choose the unit to run, if any."""
    routing, pool = snap.routing, snap.routing.pool
    prune_compactor_state(state, routing)
    if channel is not None:
        if channel not in routing.channels:
            raise ValidationError(f"channel not found in {pool.value}: {channel!r}")
        reason = f"explicit channel patrol ({channel})"
        return CompactorUnit("patrol", pool, reason, channel=channel)
    created_at = buffer_created_map(snap)
    if mode == "flush":
        oldest = sort_buffer_by_age(routing.buffer_ids, created_at)
        batch = tuple(iid for _, iid in oldest[: config.compactor.buffer_batch_size])
        if not batch:
            return None
        return CompactorUnit("buffer", pool, "explicit flush", buffer_ids=batch)
    signals = compute_channel_signals(state_dir, routing, days=14, now=now)
    miss_counts = {slug: sig.miss_count_14d for slug, sig in signals.items()}
    if mode == "auto":
        return next_unit(
            routing,
            state,
            config.compactor,
            now,
            miss_counts=miss_counts,
            buffer_created_at=created_at,
            enforce_min_gap=False,
        )
    if not routing.channels:
        return None
    first = min(
        routing.channels.values(), key=lambda ch: patrol_sort_key(ch, miss_counts)
    )
    reason = f"explicit patrol (checked={first.checked})"
    return CompactorUnit("patrol", pool, reason, channel=first.slug)


@dataclass(slots=True)
class _Run:
    """One `run_compactor` call on one pool."""

    pool: Pool
    pool_root: Path
    synced_root: Path | None
    state_dir: Path
    config: HostConfig
    mode: CompactorMode
    channel: str | None
    clock: Callable[[], float]
    now: float
    auto_commit: bool
    acc: RunAccumulator = field(default_factory=RunAccumulator)
    started_at: float = field(default_factory=time.monotonic)

    def outcome(
        self,
        status: CompactorStatus,
        *,
        unit_kind: str = "",
        channel: str | None = None,
        error_kind: str | None = None,
        error_message: str = "",
    ) -> CompactorOutcome:
        acc = self.acc
        return CompactorOutcome(
            status=status,
            pool=self.pool,
            mode=self.mode,
            unit_kind=unit_kind,
            channel=channel,
            changed_files=tuple(sorted(acc.changed_files)),
            deleted_files=tuple(sorted(acc.deleted_files)),
            created_ids=tuple(acc.created_ids),
            deleted_ids=tuple(acc.deleted_ids),
            deleted_reasons=tuple(acc.deleted_reasons),
            filed_ids=tuple(acc.filed_ids),
            conflicts_resolved=acc.conflicts_resolved,
            unverified_conflicts=acc.unverified_conflicts,
            pages_processed=acc.pages_processed,
            notes=tuple(acc.notes),
            error_kind=error_kind,
            error_message=error_message,
            duration_ms=int((time.monotonic() - self.started_at) * 1000),
            warnings=tuple(acc.warnings),
        )

    def _logged(self, outcome: CompactorOutcome) -> CompactorOutcome:
        log_compactor_run(
            self.state_dir,
            pool=self.pool,
            mode=self.mode,
            unit_kind=outcome.unit_kind,
            channel=outcome.channel,
            status=outcome.status,
            acc=self.acc,
            duration_ms=outcome.duration_ms,
            error_kind=outcome.error_kind,
            error_message=outcome.error_message,
        )
        return outcome

    def _sync(self, step: str, state: CompactorState, *, push: bool) -> bool:
        """Sync the pool with its remote; return whether a push may still follow."""
        res = sync_synced_pool(
            self.pool_root,
            state_dir=self.state_dir,
            config=self.config,
            auto_push=push,
        )
        self.acc.warnings.extend(res.warnings)
        if res.status in {"no_repo", "no_remote"}:
            return False
        detail = res.error_message or (res.warnings or (res.status,))[-1]
        is_unreachable = res.status == "fetch_failed"
        is_failed = res.status in {"push_failed", "error"}
        if is_unreachable:
            self.acc.warnings.append(
                f"{step}-sync skipped (remote unreachable): {detail}"
            )
        if push or is_unreachable or is_failed:
            state.last_sync_at = self.now
            if is_failed:
                state.last_run_at = self.now
            save_compactor_state(self.state_dir, self.pool, state)
        if is_failed:
            raise _SyncFailed(res.status, detail)
        return not is_unreachable

    def run_unit(
        self,
        seat: SeatProfile,
        *,
        enforce_min_gap: bool,
        auto_push: bool,
        runner_override: Mapping[str, RunnerFn] | None,
        max_input_tokens: int | None,
        repo_root: Path | None,
    ) -> CompactorOutcome:
        """Run one unit under the Compactor lock, between the two halves of a sync."""
        config, policy, now = self.config, self.config.compactor, self.now
        recover_pending_tx(self.state_dir, self.pool)
        state = load_compactor_state(self.state_dir, self.pool)
        is_gated = enforce_min_gap and self.channel is None and self.mode == "auto"
        if is_gated and is_within_min_gap(state.last_run_at, policy, now):
            return self.outcome("noop")

        can_push = (
            auto_push
            and self.pool is Pool.SYNCED
            and not (is_gated and is_within_min_gap(state.last_sync_at, policy, now))
        )
        unit: CompactorUnit | None = None
        try:
            if can_push:
                can_push = self._sync("pre", state, push=False)
            unit = select_unit(
                load_pool_snapshot(
                    self.pool_root,
                    self.pool,
                    synced_root=self.synced_root,
                    state_dir=self.state_dir,
                ),
                mode=self.mode,
                channel=self.channel,
                state=state,
                config=config,
                state_dir=self.state_dir,
                now=now,
            )
            if unit is None:
                if can_push:
                    self._sync("post", state, push=True)
                return self.outcome("noop")

            runner = _resolve_seat_runner(
                seat.runner,
                config,
                runner_override,
                reason=f"compactor:{self.pool.value}:{unit.kind}",
                warnings=self.acc.warnings,
            )
            error: WakeError | None = None
            try:
                Wake(
                    unit=unit,
                    pool_root=self.pool_root,
                    synced_root=self.synced_root,
                    state=state,
                    config=config,
                    seat=seat,
                    runner=runner,
                    state_dir=self.state_dir,
                    now=now,
                    acc=self.acc,
                    max_input_tokens=max_input_tokens,
                    repo_root=repo_root,
                ).run()
            except WakeError as exc:
                error = exc
                if is_outage_error_kind(exc.kind):
                    record_compactor_outage(
                        self.state_dir,
                        self.pool,
                        state,
                        seat_name=seat.name,
                        error_kind=exc.kind,
                        detail=str(exc),
                        retry_after_s=exc.retry_after_s,
                        now=self.clock(),
                    )
            else:
                clear_profile_quota_backoff(self.state_dir, seat.name, now=self.clock())

            has_changes = bool(self.acc.changed_files or self.acc.deleted_files)
            if self.auto_commit and has_changes:
                committed = commit_v3_snapshot(
                    self.pool_root,
                    self.pool,
                    state_dir=self.state_dir,
                    message=format_compactor_commit_message(
                        self.pool, unit.kind, self.acc
                    ),
                    auto_push=False,
                )
                self.acc.warnings.extend(committed.warnings)
            if error is not None:
                return self._logged(
                    self.outcome(
                        "runner_failed",
                        unit_kind=unit.kind,
                        channel=unit.channel,
                        error_kind=error.kind,
                        error_message=str(error),
                    )
                )
            if can_push:
                self._sync("post", state, push=True)
            return self._logged(
                self.outcome(
                    "applied" if has_changes else "noop",
                    unit_kind=unit.kind,
                    channel=unit.channel,
                )
            )
        except _SyncFailed as exc:
            return self._logged(
                self.outcome(
                    "sync_failed",
                    unit_kind=unit.kind if unit is not None else "sync",
                    channel=unit.channel if unit is not None else self.channel,
                    error_kind=exc.kind,
                    error_message=str(exc),
                )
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
    clock = now_fn if now_fn is not None else time.time
    run = _Run(
        pool=pool,
        pool_root=pool_root,
        synced_root=layout.synced if pool is Pool.LOCAL else None,
        state_dir=real_state,
        config=config,
        mode=mode,
        channel=channel,
        clock=clock,
        now=clock(),
        auto_commit=auto_commit,
    )
    seat = config.compactor.profile
    if not config.compactor.enabled or seat is None:
        return run.outcome("disabled")
    if load_profile_quota_not_before(real_state, seat.name, now=run.now) is not None:
        return run.outcome("quota_blocked")
    lock_path = compactor_lock_path(real_state, pool)
    lock_fd = _trylock_run(lock_path)
    if lock_fd is None:
        return run.outcome("busy")
    try:
        return run.run_unit(
            seat,
            enforce_min_gap=enforce_min_gap,
            auto_push=auto_push,
            runner_override=runner_override,
            max_input_tokens=max_input_tokens,
            repo_root=repo_root,
        )
    finally:
        _unlock_and_unlink(lock_path, lock_fd)
