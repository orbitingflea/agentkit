"""Starvation-free Compactor scheduler, persisted per-pool progress, and backoff state."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, TypeVar

from agentkit.memory import CompactorConfig, Pool
from agentkit.memory._ids import item_sort_key
from agentkit.memory._locks import (
    _LOCKS_DIRNAME,
    atomic_write_json,
    file_lock,
    finite_nonneg_float,
    nonneg_int,
    read_regular_bytes,
    state_subdir,
)
from agentkit.memory._quota import record_profile_quota_backoff
from agentkit.memory._routing import (
    Channel,
    PoolRouting,
    is_channel_oversized,
    is_channel_undersized,
)

UnitKind = Literal["patrol", "oversized", "buffer"]

_COMPACTOR_DIRNAME = "compactor"
_FAILURE_BACKOFFS: tuple[float, ...] = (
    600.0,
    1800.0,
    3600.0,
    7200.0,
    21600.0,
)
_NO_PROGRESS_BACKOFFS: tuple[float, ...] = (
    3600.0,
    7200.0,
    14400.0,
    28800.0,
    86400.0,
)


@dataclass(frozen=True, slots=True)
class CompactorUnit:
    """One scheduled Compactor wake target produced by `next_unit()`."""

    kind: UnitKind
    pool: Pool
    reason: str
    channel: str | None = None
    buffer_ids: tuple[str, ...] = ()


@dataclass(slots=True)
class ChannelProgress:
    """Per-channel retry backoff, no-progress backoff, page cursor, and small-channel streak."""

    retry_after: float = 0.0
    failures: int = 0
    no_progress_until: float = 0.0
    no_progress_count: int = 0
    cursor_item_id: str = ""
    small_streak: int = 0


@dataclass(slots=True)
class ItemBackoff:
    """Per-buffered-item retry backoff preventing head-of-line blocking."""

    flush_retry_after: float = 0.0
    failures: int = 0


@dataclass(slots=True)
class CompactorState:
    """Persisted Compactor scheduling state for one pool."""

    last_run_at: float = 0.0
    last_patrol_at: float = 0.0
    channels: dict[str, ChannelProgress] = field(default_factory=dict)
    buffer_items: dict[str, ItemBackoff] = field(default_factory=dict)
    last_sync_at: float = 0.0


_Record = TypeVar("_Record", ChannelProgress, ItemBackoff, CompactorState)


def compactor_lock_path(state_dir: Path, pool: Pool) -> Path:
    """Return `<state_dir>/locks/compactor-<pool>.lock` after creating its directory safely."""
    return state_subdir(state_dir, _LOCKS_DIRNAME) / f"compactor-{pool.value}.lock"


def compactor_state_path(state_dir: Path, pool: Pool) -> Path:
    """Return `<state_dir>/compactor/<pool>.json` after creating its directory safely."""
    return state_subdir(state_dir, _COMPACTOR_DIRNAME) / f"{pool.value}.json"


def _load_fields(cls: type[_Record], entry: Mapping[str, Any]) -> _Record:
    """Build `cls` from the scalar fields of `entry`; a bad value becomes the default."""
    record = cls()
    for f in fields(cls):
        default, value = getattr(record, f.name), entry.get(f.name)
        if isinstance(default, float):
            setattr(record, f.name, finite_nonneg_float(value))
        elif isinstance(default, int):
            setattr(record, f.name, nonneg_int(value))
        elif isinstance(default, str) and isinstance(value, str):
            setattr(record, f.name, value)
    return record


def _load_records(cls: type[_Record], entries: object) -> dict[str, _Record]:
    if not isinstance(entries, dict):
        return {}
    return {
        key: _load_fields(cls, entry)
        for key, entry in entries.items()
        if key and isinstance(entry, dict)
    }


def load_compactor_state(state_dir: Path, pool: Pool) -> CompactorState:
    """Load persisted Compactor scheduling state for `pool`, resetting safely if absent/corrupt."""
    path = compactor_state_path(state_dir, pool)
    if not path.exists() or path.is_symlink():
        return CompactorState()
    try:
        data = json.loads((read_regular_bytes(path) or b"").decode("utf-8"))
    except ValueError:
        return CompactorState()
    if not isinstance(data, dict):
        return CompactorState()
    state = _load_fields(CompactorState, data)
    state.channels = _load_records(ChannelProgress, data.get("channels"))
    state.buffer_items = _load_records(ItemBackoff, data.get("buffer_items"))
    return state


def save_compactor_state(state_dir: Path, pool: Pool, state: CompactorState) -> None:
    """Persist Compactor scheduling state atomically with file and directory fsync."""
    path = compactor_state_path(state_dir, pool)
    with file_lock(path.with_suffix(".lock")):
        atomic_write_json(path, asdict(state))


def prune_compactor_state(state: CompactorState, routing: PoolRouting) -> None:
    """Drop stale backoff entries for channels or buffer items no longer present."""
    for slug in state.channels.keys() - routing.channels.keys():
        del state.channels[slug]
    for iid in state.buffer_items.keys() - set(routing.buffer_ids):
        del state.buffer_items[iid]


def _delay(backoffs: Sequence[float], tries: int) -> float:
    return backoffs[min(tries, len(backoffs) - 1)]


def record_channel_failure(
    state: CompactorState,
    slug: str,
    *,
    now: float,
    cursor_item_id: str | None = None,
) -> None:
    """Apply exponential per-channel backoff so a failing channel never starves peers."""
    prog = state.channels.setdefault(slug, ChannelProgress())
    prog.retry_after = now + _delay(_FAILURE_BACKOFFS, prog.failures)
    prog.failures += 1
    if cursor_item_id is not None:
        prog.cursor_item_id = cursor_item_id
    state.last_run_at = now


def record_channel_page_progress(
    state: CompactorState,
    slug: str,
    *,
    cursor_item_id: str,
    now: float,
) -> None:
    """Checkpoint page progress mid-channel without advancing `channel.checked`."""
    prog = state.channels.setdefault(slug, ChannelProgress())
    prog.cursor_item_id = cursor_item_id
    prog.failures = 0
    prog.retry_after = 0.0
    state.last_run_at = now


def record_compactor_outage(
    state_dir: Path,
    pool: Pool,
    state: CompactorState,
    *,
    seat_name: str,
    error_kind: str | None,
    detail: str,
    retry_after_s: float | None,
    now: float,
) -> None:
    """Advance profile quota breaker monotonically using provider `retry_after_s` or backoff."""
    state.last_run_at = now
    record_profile_quota_backoff(
        state_dir,
        seat_name,
        retry_after_s=retry_after_s,
        error_kind=error_kind or "quota_exhausted",
        detail=detail,
        now=now,
    )
    save_compactor_state(state_dir, pool, state)


def record_channel_completed(
    state: CompactorState,
    slug: str,
    *,
    member_count: int,
    policy: CompactorConfig,
    now: float,
    was_patrol: bool,
    was_oversized: bool,
) -> None:
    """Clear channel cursor/retry backoff, update `small_streak` and oversized `no_progress_until`."""
    prog = state.channels.setdefault(slug, ChannelProgress())
    prog.cursor_item_id = ""
    prog.failures = 0
    prog.retry_after = 0.0
    if is_channel_undersized(slug, member_count, policy.drawer_soft_min):
        prog.small_streak += 1
    else:
        prog.small_streak = 0

    if not is_channel_oversized(member_count, policy.drawer_soft_max):
        prog.no_progress_until = 0.0
        prog.no_progress_count = 0
    elif was_oversized:
        prog.no_progress_until = now + _delay(
            _NO_PROGRESS_BACKOFFS, prog.no_progress_count
        )
        prog.no_progress_count += 1

    state.last_run_at = now
    if was_patrol:
        state.last_patrol_at = now


def record_buffer_item_failure(
    state: CompactorState, item_id: str, *, now: float
) -> None:
    """Apply exponential per-item `flush_retry_after` backoff preventing HOL blocking."""
    backoff = state.buffer_items.setdefault(item_id, ItemBackoff())
    backoff.flush_retry_after = now + _delay(_FAILURE_BACKOFFS, backoff.failures)
    backoff.failures += 1


def is_within_min_gap(last_at: float, policy: CompactorConfig, now: float) -> bool:
    """Return True when `last_at` is still inside `policy.min_gap_minutes`."""
    return last_at > 0.0 and (now - last_at) < policy.min_gap_minutes * 60.0


def patrol_sort_key(
    ch: Channel, miss_counts: Mapping[str, int]
) -> tuple[str, int, str]:
    """Canonical channel patrol priority key: oldest checked, highest misses, slug."""
    return (ch.checked, -miss_counts.get(ch.slug, 0), ch.slug)


def sort_buffer_by_age(
    buffer_ids: Sequence[str],
    buffer_created_at: Mapping[str, float],
) -> list[tuple[float, str]]:
    """Return `(created_epoch, item_id)` sorted oldest-first with deterministic ID tiebreak."""
    rows = [(buffer_created_at[bid], bid) for bid in buffer_ids]
    return sorted(rows, key=lambda pair: (pair[0], item_sort_key(pair[1])))


def _eligible_buffer_sorted(
    routing: PoolRouting,
    state: CompactorState,
    buffer_created_at: Mapping[str, float],
    *,
    now: float,
) -> list[tuple[float, str]]:
    eligible_ids = [
        bid
        for bid in routing.buffer_ids
        if (backoff := state.buffer_items.get(bid)) is None
        or backoff.flush_retry_after <= now
    ]
    return sort_buffer_by_age(eligible_ids, buffer_created_at)


def _patrol_candidates(
    routing: PoolRouting,
    compactor_state: CompactorState,
    policy: CompactorConfig,
    now: float,
) -> list[Channel]:
    patrol_interval_s = policy.patrol_interval_hours * 3600.0
    if (now - compactor_state.last_patrol_at) < patrol_interval_s:
        return []
    candidates: list[Channel] = []
    for ch in routing.channels.values():
        prog = compactor_state.channels.get(ch.slug)
        if prog is not None and prog.retry_after > now:
            continue
        if not ch.members and ch.slug == "global":
            continue
        candidates.append(ch)
    return candidates


def _select_patrol_unit(
    pool: Pool,
    candidates: Sequence[Channel],
    miss_counts: Mapping[str, int] | Callable[[], Mapping[str, int]] | None,
) -> CompactorUnit:
    if miss_counts is None:
        counts: Mapping[str, int] = {}
    elif callable(miss_counts):
        counts = miss_counts()
    else:
        counts = miss_counts
    chosen = min(candidates, key=lambda ch: patrol_sort_key(ch, counts))
    return CompactorUnit(
        kind="patrol",
        pool=pool,
        reason=f"reserved periodic patrol (checked={chosen.checked})",
        channel=chosen.slug,
    )


def next_unit(
    routing: PoolRouting,
    compactor_state: CompactorState,
    policy: CompactorConfig,
    now: float,
    *,
    miss_counts: Mapping[str, int] | Callable[[], Mapping[str, int]] | None = None,
    buffer_created_at: Mapping[str, float],
) -> CompactorUnit | None:
    """Select the next starvation-free Compactor wake unit per R6 priority ordering."""

    min_gap_s = policy.min_gap_minutes * 60.0
    patrol_interval_s = policy.patrol_interval_hours * 3600.0
    patrol_candidates = _patrol_candidates(routing, compactor_state, policy, now)
    defer_patrol = (
        bool(patrol_candidates)
        and min_gap_s > 0.0
        and patrol_interval_s <= min_gap_s
        and compactor_state.last_patrol_at > 0.0
        and compactor_state.last_patrol_at >= compactor_state.last_run_at
    )
    if patrol_candidates and not defer_patrol:
        return _select_patrol_unit(routing.pool, patrol_candidates, miss_counts)

    eligible_buffer = _eligible_buffer_sorted(
        routing, compactor_state, buffer_created_at, now=now
    )
    if eligible_buffer:
        oldest_ts = eligible_buffer[0][0]
        oldest_age_s = max(0.0, now - oldest_ts)
        if oldest_age_s >= policy.buffer_max_age_hours * 3600.0:
            batch = tuple(bid for _, bid in eligible_buffer[: policy.buffer_batch_size])
            return CompactorUnit(
                kind="buffer",
                pool=routing.pool,
                reason=(
                    f"aged L0 buffer ({oldest_age_s / 3600.0:.1f}h "
                    f">= {policy.buffer_max_age_hours:g}h)"
                ),
                buffer_ids=batch,
            )

    oversized_candidates = []
    for ch in routing.channels.values():
        if not is_channel_oversized(len(ch.members), policy.drawer_soft_max):
            continue
        prog = compactor_state.channels.get(ch.slug)
        if prog is not None and (
            prog.retry_after > now or prog.no_progress_until > now
        ):
            continue
        oversized_candidates.append(ch)
    if oversized_candidates:
        oversized_candidates.sort(key=lambda ch: (-len(ch.members), ch.slug))
        chosen = oversized_candidates[0]
        return CompactorUnit(
            kind="oversized",
            pool=routing.pool,
            reason=(
                f"oversized channel ({len(chosen.members)} > {policy.drawer_soft_max})"
            ),
            channel=chosen.slug,
        )

    if len(eligible_buffer) >= policy.buffer_high:
        batch = tuple(bid for _, bid in eligible_buffer[: policy.buffer_batch_size])
        return CompactorUnit(
            kind="buffer",
            pool=routing.pool,
            reason=(
                f"high-count L0 buffer ({len(eligible_buffer)} >= {policy.buffer_high})"
            ),
            buffer_ids=batch,
        )

    if patrol_candidates:
        return _select_patrol_unit(routing.pool, patrol_candidates, miss_counts)
    return None
