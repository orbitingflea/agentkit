"""Read-only pool snapshot loading, channel context assembly, and Compactor telemetry folding."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentkit._markdown import render
from agentkit.agent import parse_iso_epoch
from agentkit.memory import HostConfig, Item, Pool, ValidationError
from agentkit.memory._compactor_plan import CompiledCompactorPlan
from agentkit.memory._compactor_scheduler import CompactorState
from agentkit.memory._compactor_slice import (
    CompactorSlice,
    build_channel_label_lines,
    build_channel_signal_lines,
    format_conflict_line,
    format_item_card,
    paginate_compactor_slices,
)
from agentkit.memory._conflicts import reconcile_cross_pool_conflict
from agentkit.memory._ids import item_id_created_epoch, item_sort_key
from agentkit.memory._journal import read_locked_pools
from agentkit.memory._lint import snapshot_pool_v3_files
from agentkit.memory._routing import PoolRouting, _load_pool_routing_unlocked
from agentkit.memory._runners import _scrub_secret_text
from agentkit.memory._selector_format import format_catalog_line
from agentkit.memory._session_state import _append_jsonl
from agentkit.memory._stats_signals import (
    COMPACTOR_LOG_FILENAME,
    compute_channel_signals,
    extract_session_ids_from_sources,
    was_item_delivered_to_session,
)
from agentkit.memory._store import load_pool_items, verify_v3_store
from agentkit.memory._yaml import utc_now_rfc3339


@dataclass(slots=True)
class PoolSnapshot:
    """Consistent in-memory read snapshot of one pool (and read-only synced overlay for local)."""

    routing: PoolRouting
    items: dict[str, Item]
    before_files: dict[str, bytes]
    synced_items: dict[str, Item] = field(default_factory=dict)


@dataclass(slots=True)
class RunAccumulator:
    """Accumulated file mutations, telemetry counts, and warnings across a Compactor wake."""

    changed_files: list[str] = field(default_factory=list)
    deleted_files: list[str] = field(default_factory=list)
    created_ids: list[str] = field(default_factory=list)
    deleted_ids: list[str] = field(default_factory=list)
    deleted_reasons: list[tuple[str, str]] = field(default_factory=list)
    filed_ids: list[str] = field(default_factory=list)
    merged_count: int = 0
    rediscovery_merges: int = 0
    rediscovery_target_ids: list[str] = field(default_factory=list)
    discarded_count: int = 0
    buffer_processed: int = 0
    conflicts_resolved: int = 0
    unverified_conflicts: int = 0
    pages_processed: int = 0
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def load_pool_snapshot(
    pool_root: Path,
    pool: Pool,
    *,
    synced_root: Path | None,
    state_dir: Path,
) -> PoolSnapshot:
    """Load one pool snapshot under `LOCK_SH` (H5: synced never reads local)."""
    use_synced = pool is Pool.SYNCED or (pool is Pool.LOCAL and synced_root is not None)
    with read_locked_pools(state_dir, synced=use_synced, local=(pool is Pool.LOCAL)):
        verify_v3_store(pool_root, pool)
        pr = _load_pool_routing_unlocked(pool_root, pool)
        items = {it.id: it for it in load_pool_items(pool_root, pool)}
        before_files, fs_issues = snapshot_pool_v3_files(pool_root, pool)
        if fs_issues:
            raise ValidationError(
                "store filesystem hazard(s): "
                + "; ".join(f"{i.file}: {i.message}" for i in fs_issues[:3])
            )
        synced_items: dict[str, Item] = {}
        if pool is Pool.LOCAL and synced_root is not None:
            try:
                s_pr = _load_pool_routing_unlocked(synced_root, Pool.SYNCED)
                synced_items = {
                    it.id: it for it in load_pool_items(synced_root, Pool.SYNCED)
                }
                s_ids = set(s_pr.item_ids)
                s_redirs = {e.old_id: e for e in s_pr.redirects}
                reconciled = tuple(
                    reconcile_cross_pool_conflict(
                        rec,
                        synced_root=synced_root,
                        synced_item_ids=s_ids,
                        synced_redirects=s_redirs,
                    )
                    for rec in pr.conflicts
                )
                pr = PoolRouting(
                    pool=pr.pool,
                    root=pr.root,
                    item_ids=pr.item_ids,
                    channels=pr.channels,
                    buffer_ids=pr.buffer_ids,
                    conflicts=reconciled,
                    redirects=pr.redirects,
                )
            except (ValidationError, OSError):
                synced_items = {}
        return PoolSnapshot(
            routing=pr,
            items=items,
            before_files=before_files,
            synced_items=synced_items,
        )


def item_created_epoch(item_id: str, item: Item | None) -> float:
    """Return creation epoch for `item_id` from `item.recorded_at` or ID timestamp."""
    ts = parse_iso_epoch(item.recorded_at) if item is not None else None
    return ts if ts is not None else item_id_created_epoch(item_id)


def buffer_created_map(snap: PoolSnapshot) -> dict[str, float]:
    """Return creation epoch per buffered item from `recorded_at` or ID timestamp."""
    return {
        bid: item_created_epoch(bid, snap.items.get(bid))
        for bid in snap.routing.buffer_ids
    }


def record_compactor_notes(
    acc: RunAccumulator,
    raw_notes: object,
    *,
    secrets: Sequence[str] = (),
) -> None:
    """Normalize, scrub secrets, and append a non-empty Compactor `notes` string to `acc.notes`."""
    if not isinstance(raw_notes, str):
        return
    scrubbed = _scrub_secret_text(raw_notes.replace("\x00", ""), secrets)
    clean = " ".join(scrubbed.split())
    if clean:
        clean = _scrub_secret_text(clean, secrets)
        capped = clean[:500]
        if capped not in acc.notes:
            acc.notes.append(capped)


def format_compactor_commit_message(
    pool: Pool, unit_kind: str, acc: RunAccumulator
) -> str:
    """Build snapshot commit message with per-item deletion reasons (and local-only notes)."""
    parts = [render("memory/commit#title", pool=pool.value, unit=unit_kind)]
    if acc.deleted_reasons:
        rows = [
            render("memory/commit#reason", id=iid, reason=reason)
            for iid, reason in acc.deleted_reasons
        ]
        parts.append(render("memory/commit#deleted", rows="\n".join(rows)))
    if pool is Pool.LOCAL and acc.notes:
        rows = [render("memory/selector#bullet", text=note) for note in acc.notes]
        parts.append(render("memory/commit#notes", rows="\n".join(rows)))
    return "\n\n".join(parts)


def record_plan_telemetry(
    acc: RunAccumulator,
    plan: CompiledCompactorPlan,
    *,
    initial_items: Mapping[str, Item],
    initial_buffer: set[str],
    state_dir: Path,
    pool: Pool,
    changed_paths: Sequence[str],
    deleted_paths: Sequence[str],
) -> None:
    """Fold one committed `CompiledCompactorPlan` into `RunAccumulator` stats."""
    acc.changed_files.extend(f"{pool.value}/{p}" for p in changed_paths)
    acc.deleted_files.extend(f"{pool.value}/{p}" for p in deleted_paths)
    acc.created_ids.extend(plan.created_ids)
    acc.deleted_ids.extend(plan.deleted_ids)
    seen_del = {iid for iid, _ in acc.deleted_reasons}
    for iid, reason in plan.deleted_reasons:
        if iid not in seen_del:
            seen_del.add(iid)
            acc.deleted_reasons.append((iid, reason))
    acc.filed_ids.extend(plan.filed_ids)
    acc.merged_count += len(plan.merged_pairs)
    acc.discarded_count += len(plan.discarded_buffer_ids)
    acc.conflicts_resolved += plan.conflicts_resolved
    touched_buf = set(plan.filed_ids) | set(plan.discarded_buffer_ids)
    for src_id, target_id, explicit_redisc in plan.merged_pairs:
        if src_id in initial_buffer:
            touched_buf.add(src_id)
            src_item = initial_items.get(src_id)
            sessions = (
                extract_session_ids_from_sources(src_item.sources)
                if src_item is not None
                else ()
            )
            if sessions:
                is_redisc = any(
                    not was_item_delivered_to_session(state_dir, sid, target_id)
                    for sid in sessions
                )
            else:
                is_redisc = explicit_redisc
            if is_redisc:
                acc.rediscovery_merges += 1
                if target_id not in acc.rediscovery_target_ids:
                    acc.rediscovery_target_ids.append(target_id)
    acc.buffer_processed += len(touched_buf)


def build_pool_routing_lines(
    snap: PoolSnapshot, state: CompactorState
) -> tuple[list[str], list[str]]:
    """Build channel label lines and canonical global-channel catalog lines for a wake."""
    streaks = {s: p.small_streak for s, p in state.channels.items()}
    labels = build_channel_label_lines(snap.routing.channels, streaks)
    global_ch = snap.routing.channels.get("global")
    global_lines = [
        format_catalog_line(mid, it.as_of, it.keywords, it.summary)
        for mid in (global_ch.members if global_ch is not None else ())
        if (it := snap.items.get(mid)) is not None
    ]
    return labels, global_lines


def build_channel_context_data(
    snap: PoolSnapshot,
    *,
    slug: str,
    state: CompactorState,
    state_dir: Path,
    config: HostConfig,
    now: float,
    extra_buffer_ids: Sequence[str] = (),
    triage_suggestions: Mapping[str, Sequence[str]] = {},
) -> tuple[
    list[str],
    list[str],
    list[str],
    list[str],
    list[tuple[str, str]],
    list[tuple[str, str]],
]:
    """Collect labels, global lines, open conflicts, signals, and item cards for one channel."""
    ch = snap.routing.channels[slug]
    labels, global_lines = build_pool_routing_lines(snap, state)
    focus_ids = set(ch.members) | set(extra_buffer_ids)
    conflict_lines = [
        format_conflict_line(rec)
        for rec in snap.routing.conflicts
        if rec.id_a in focus_ids
        or rec.id_b in focus_ids
        or any(r in focus_ids for r in rec.resolved_partner_ids)
    ]
    item_created_epochs = {
        iid: item_created_epoch(iid, it) for iid, it in snap.items.items()
    }
    signals_map = compute_channel_signals(
        state_dir,
        snap.routing,
        days=14,
        now=now,
        item_created_epochs=item_created_epochs,
    )
    sig = signals_map.get(slug)
    prog = state.channels.get(slug)
    signal_lines = build_channel_signal_lines(
        slug=slug,
        member_count=len(ch.members),
        policy=config.compactor,
        small_streak=prog.small_streak if prog is not None else 0,
        miss_count_14d=sig.miss_count_14d if sig is not None else 0,
        zero_read_ids=sig.zero_read_ids if sig is not None else (),
        rediscovery_ids=sig.rediscovery_ids if sig is not None else (),
        telemetry_span_days=sig.telemetry_span_days if sig is not None else 0,
    )
    item_ch_map: dict[str, list[str]] = {}
    for c_slug, c_obj in snap.routing.channels.items():
        for mid in c_obj.members:
            item_ch_map.setdefault(mid, []).append(c_slug)
    primary_items = [
        (
            mid,
            format_item_card(
                snap.items[mid], channels=sorted(item_ch_map.get(mid, ()))
            ),
        )
        for mid in sorted(ch.members, key=item_sort_key)
        if mid in snap.items
    ]
    extra_items = [
        (
            bid,
            format_item_card(
                snap.items[bid],
                channels=sorted(item_ch_map.get(bid, ())),
                triage_channels=triage_suggestions.get(bid, ()),
            ),
        )
        for bid in sorted(extra_buffer_ids, key=item_sort_key)
        if bid in snap.items
    ]
    return (
        labels,
        global_lines,
        conflict_lines,
        signal_lines,
        primary_items,
        extra_items,
    )


AuxSeenSets = tuple[set[str], set[str], set[str], set[str]]


def make_aux_seen() -> AuxSeenSets:
    """Create the four per-wake deduplication sets for channel aux lines."""
    return (set(), set(), set(), set())


def paginate_next_slice(
    *,
    wake_header: str,
    guide_tokens: int,
    channel_labels: Sequence[str],
    global_lines: Sequence[str],
    conflict_lines: Sequence[str],
    signal_lines: Sequence[str],
    primary_items: Sequence[tuple[str, str]],
    seen_aux: AuxSeenSets,
    extra_items: Sequence[tuple[str, str]] = (),
    cursor_item_id: str = "",
    page_offset: int = 0,
    max_input_tokens: int | None = None,
) -> CompactorSlice:
    """Drop already-shown aux lines and return the first paginated slice."""
    rem_labels = [ln for ln in channel_labels if ln not in seen_aux[0]]
    rem_globals = [ln for ln in global_lines if ln not in seen_aux[1]]
    rem_conflicts = [ln for ln in conflict_lines if ln not in seen_aux[2]]
    rem_signals = [ln for ln in signal_lines if ln not in seen_aux[3]]
    return paginate_compactor_slices(
        wake_header=wake_header,
        guide_tokens=guide_tokens,
        channel_labels=rem_labels,
        global_lines=rem_globals,
        conflict_lines=rem_conflicts,
        signal_lines=rem_signals,
        primary_items=primary_items,
        extra_items=extra_items,
        cursor_item_id=cursor_item_id,
        page_offset=page_offset,
        max_input_tokens=max_input_tokens,
    )[0]


def paginate_next_channel_slice(
    snap: PoolSnapshot,
    *,
    slug: str,
    wake_header: str,
    guide_tokens: int,
    state: CompactorState,
    state_dir: Path,
    config: HostConfig,
    now: float,
    seen_aux: AuxSeenSets,
    cursor_item_id: str,
    page_offset: int = 0,
    max_input_tokens: int | None = None,
    extra_buffer_ids: Sequence[str] = (),
    triage_suggestions: Mapping[str, Sequence[str]] = {},
) -> CompactorSlice:
    """Build channel context, drop already-shown aux lines, and return the next slice."""
    labels, global_lines, conflict_lines, signal_lines, primary_items, extra_items = (
        build_channel_context_data(
            snap,
            slug=slug,
            state=state,
            state_dir=state_dir,
            config=config,
            now=now,
            extra_buffer_ids=extra_buffer_ids,
            triage_suggestions=triage_suggestions,
        )
    )
    return paginate_next_slice(
        wake_header=wake_header,
        guide_tokens=guide_tokens,
        channel_labels=labels,
        global_lines=global_lines,
        conflict_lines=conflict_lines,
        signal_lines=signal_lines,
        primary_items=primary_items,
        seen_aux=seen_aux,
        extra_items=extra_items,
        cursor_item_id=cursor_item_id,
        page_offset=page_offset,
        max_input_tokens=max_input_tokens,
    )


def record_shown_aux(
    seen_aux: AuxSeenSets, aux_lines: tuple[tuple[str, ...], ...]
) -> None:
    """Mark aux lines emitted on a committed slice as already shown."""
    for bucket, lines in zip(seen_aux, aux_lines, strict=True):
        bucket.update(lines)


def log_compactor_run(
    state_dir: Path,
    *,
    pool: Pool,
    mode: str,
    unit_kind: str,
    channel: str | None,
    status: str,
    acc: RunAccumulator,
    duration_ms: int,
    error_kind: str | None = None,
    error_message: str = "",
) -> None:
    """Append one structured summary record to `<state_dir>/compactor.jsonl`."""
    record: dict[str, Any] = {
        "ts": utc_now_rfc3339(),
        "pool": pool.value,
        "mode": mode,
        "unit_kind": unit_kind,
        "status": status,
        "buffer_processed": acc.buffer_processed,
        "filed_count": len(acc.filed_ids),
        "merged_count": acc.merged_count,
        "rediscovery_merges": acc.rediscovery_merges,
        "discarded_count": acc.discarded_count,
        "deleted_count": len(acc.deleted_ids),
        "conflicts_resolved": acc.conflicts_resolved,
        "unverified_conflicts": acc.unverified_conflicts,
        "pages_processed": acc.pages_processed,
        "duration_ms": max(0, duration_ms),
    }
    if channel is not None:
        record["channel"] = channel
    if acc.deleted_reasons:
        record["deleted"] = [
            {"id": iid, "reason": reason} for iid, reason in acc.deleted_reasons
        ]
    if acc.notes:
        record["notes"] = list(acc.notes)
    if acc.rediscovery_target_ids:
        record["rediscovery_target_ids"] = list(acc.rediscovery_target_ids)
    if error_kind:
        record["error_kind"] = error_kind
    if error_message:
        record["error"] = _scrub_secret_text(error_message)[:500]
    with contextlib.suppress(Exception):
        _append_jsonl(state_dir, COMPACTOR_LOG_FILENAME, record)
