"""Starvation-free Compactor scheduler, persisted per-pool progress, and backoff state."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from agentkit.memory import CompactorConfig, Pool
from agentkit.memory._ids import item_id_created_epoch, item_sort_key
from agentkit.memory._locks import (
    _LOCKS_DIRNAME,
    atomic_write_json,
    ensure_real_state_dir,
    ensure_safe_dir,
    file_lock,
    nonneg_int,
    read_regular_bytes,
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


def _finite_nonneg_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    num = float(value)
    return num if math.isfinite(num) and num >= 0.0 else 0.0


def compactor_lock_path(state_dir: Path, pool: Pool) -> Path:
    """Return `<state_dir>/locks/compactor-<pool>.lock` after creating its directory safely."""
    real_state = ensure_real_state_dir(state_dir)
    locks_dir = real_state / _LOCKS_DIRNAME
    ensure_safe_dir(locks_dir)
    return locks_dir / f"compactor-{pool.value}.lock"


def compactor_state_path(state_dir: Path, pool: Pool) -> Path:
    """Return `<state_dir>/compactor/<pool>.json` after creating its directory safely."""
    real_state = ensure_real_state_dir(state_dir)
    cdir = real_state / _COMPACTOR_DIRNAME
    ensure_safe_dir(cdir)
    return cdir / f"{pool.value}.json"


def load_compactor_state(state_dir: Path, pool: Pool) -> CompactorState:
    """Load persisted Compactor scheduling state for `pool`, resetting safely if absent/corrupt."""
    path = compactor_state_path(state_dir, pool)
    if not path.exists() or path.is_symlink():
        return CompactorState()
    raw = read_regular_bytes(path)
    if raw is None:
        return CompactorState()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return CompactorState()
    if not isinstance(data, dict):
        return CompactorState()

    channels: dict[str, ChannelProgress] = {}
    raw_ch = data.get("channels")
    if isinstance(raw_ch, dict):
        for slug, entry in raw_ch.items():
            if not isinstance(slug, str) or not slug or not isinstance(entry, dict):
                continue
            cur_id = entry.get("cursor_item_id")
            channels[slug] = ChannelProgress(
                retry_after=_finite_nonneg_float(entry.get("retry_after", 0.0)),
                failures=nonneg_int(entry.get("failures", 0)),
                no_progress_until=_finite_nonneg_float(
                    entry.get("no_progress_until", 0.0)
                ),
                no_progress_count=nonneg_int(entry.get("no_progress_count", 0)),
                cursor_item_id=cur_id if isinstance(cur_id, str) else "",
                small_streak=nonneg_int(entry.get("small_streak", 0)),
            )

    buffer_items: dict[str, ItemBackoff] = {}
    raw_buf = data.get("buffer_items")
    if isinstance(raw_buf, dict):
        for iid, entry in raw_buf.items():
            if not isinstance(iid, str) or not iid or not isinstance(entry, dict):
                continue
            buffer_items[iid] = ItemBackoff(
                flush_retry_after=_finite_nonneg_float(
                    entry.get("flush_retry_after", 0.0)
                ),
                failures=nonneg_int(entry.get("failures", 0)),
            )

    return CompactorState(
        last_run_at=_finite_nonneg_float(data.get("last_run_at", 0.0)),
        last_patrol_at=_finite_nonneg_float(data.get("last_patrol_at", 0.0)),
        last_sync_at=_finite_nonneg_float(data.get("last_sync_at", 0.0)),
        channels=channels,
        buffer_items=buffer_items,
    )


def save_compactor_state(state_dir: Path, pool: Pool, state: CompactorState) -> None:
    """Persist Compactor scheduling state atomically with file and directory fsync."""
    path = compactor_state_path(state_dir, pool)
    payload: dict[str, Any] = {
        "last_run_at": state.last_run_at,
        "last_patrol_at": state.last_patrol_at,
        "last_sync_at": state.last_sync_at,
        "channels": {
            slug: {
                "retry_after": ch.retry_after,
                "failures": ch.failures,
                "no_progress_until": ch.no_progress_until,
                "no_progress_count": ch.no_progress_count,
                "cursor_item_id": ch.cursor_item_id,
                "small_streak": ch.small_streak,
            }
            for slug, ch in sorted(state.channels.items())
        },
        "buffer_items": {
            iid: {
                "flush_retry_after": it.flush_retry_after,
                "failures": it.failures,
            }
            for iid, it in sorted(state.buffer_items.items())
        },
    }
    with file_lock(path.with_suffix(".lock")):
        atomic_write_json(path, payload)


def prune_compactor_state(state: CompactorState, routing: PoolRouting) -> None:
    """Drop stale backoff entries for channels or buffer items no longer present."""
    live_channels = set(routing.channels.keys())
    live_buffer = set(routing.buffer_ids)
    for slug in list(state.channels.keys()):
        if slug not in live_channels:
            del state.channels[slug]
    for iid in list(state.buffer_items.keys()):
        if iid not in live_buffer:
            del state.buffer_items[iid]


def record_channel_failure(
    state: CompactorState,
    slug: str,
    *,
    now: float,
    cursor_item_id: str | None = None,
) -> None:
    """Apply exponential per-channel backoff so a failing channel never starves peers."""
    prog = state.channels.setdefault(slug, ChannelProgress())
    idx = min(prog.failures, len(_FAILURE_BACKOFFS) - 1)
    delay = _FAILURE_BACKOFFS[idx]
    prog.failures += 1
    prog.retry_after = now + delay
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
        idx = min(prog.no_progress_count, len(_NO_PROGRESS_BACKOFFS) - 1)
        prog.no_progress_until = now + _NO_PROGRESS_BACKOFFS[idx]
        prog.no_progress_count += 1

    state.last_run_at = now
    if was_patrol:
        state.last_patrol_at = now


def record_buffer_item_failure(
    state: CompactorState, item_id: str, *, now: float
) -> None:
    """Apply exponential per-item `flush_retry_after` backoff preventing HOL blocking."""
    backoff = state.buffer_items.setdefault(item_id, ItemBackoff())
    idx = min(backoff.failures, len(_FAILURE_BACKOFFS) - 1)
    delay = _FAILURE_BACKOFFS[idx]
    backoff.failures += 1
    backoff.flush_retry_after = now + delay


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
    rows: list[tuple[float, str]] = []
    for bid in buffer_ids:
        created = buffer_created_at.get(bid)
        ts = (
            created
            if created is not None and math.isfinite(created) and created > 0.0
            else item_id_created_epoch(bid)
        )
        rows.append((ts, bid))
    rows.sort(key=lambda pair: (pair[0], item_sort_key(pair[1])))
    return rows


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


def next_unit(
    routing: PoolRouting,
    compactor_state: CompactorState,
    policy: CompactorConfig,
    now: float,
    *,
    miss_counts: Mapping[str, int] = {},
    buffer_created_at: Mapping[str, float] = {},
    enforce_min_gap: bool = True,
) -> CompactorUnit | None:
    """Select the next starvation-free Compactor wake unit per R6 priority ordering."""
    if enforce_min_gap and is_within_min_gap(compactor_state.last_run_at, policy, now):
        return None

    min_gap_s = policy.min_gap_minutes * 60.0
    patrol_interval_s = policy.patrol_interval_hours * 3600.0
    patrol_unit: CompactorUnit | None = None
    if (now - compactor_state.last_patrol_at) >= patrol_interval_s:
        patrol_candidates = []
        for ch in routing.channels.values():
            prog = compactor_state.channels.get(ch.slug)
            if prog is not None and prog.retry_after > now:
                continue
            if not ch.members and ch.slug == "global":
                continue
            patrol_candidates.append(ch)
        if patrol_candidates:
            patrol_candidates.sort(key=lambda ch: patrol_sort_key(ch, miss_counts))
            chosen = patrol_candidates[0]
            patrol_unit = CompactorUnit(
                kind="patrol",
                pool=routing.pool,
                reason=f"reserved periodic patrol (checked={chosen.checked})",
                channel=chosen.slug,
            )

    defer_patrol = (
        patrol_unit is not None
        and min_gap_s > 0.0
        and patrol_interval_s <= min_gap_s
        and compactor_state.last_patrol_at > 0.0
        and compactor_state.last_patrol_at >= compactor_state.last_run_at
    )
    if patrol_unit is not None and not defer_patrol:
        return patrol_unit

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
                f"oversized channel ({len(chosen.members)} "
                f"> {policy.drawer_soft_max})"
            ),
            channel=chosen.slug,
        )

    if len(eligible_buffer) >= policy.buffer_high:
        batch = tuple(bid for _, bid in eligible_buffer[: policy.buffer_batch_size])
        return CompactorUnit(
            kind="buffer",
            pool=routing.pool,
            reason=(
                f"high-count L0 buffer ({len(eligible_buffer)} "
                f">= {policy.buffer_high})"
            ),
            buffer_ids=batch,
        )

    return patrol_unit
