"""Read-only pool snapshot loading, channel context assembly, and Compactor telemetry folding."""

from __future__ import annotations

import contextlib
from collections.abc import Container, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from agentkit._markdown import render
from agentkit.memory import (
    ITEMS_DIRNAME,
    V3_DIRNAME,
    CompactorConfig,
    Item,
    Pool,
    ValidationError,
)
from agentkit.memory._compactor_plan import CompiledCompactorPlan
from agentkit.memory._compactor_scheduler import CompactorState
from agentkit.memory._compactor_slice import (
    build_channel_label_lines,
    build_channel_signal_lines,
    format_conflict_line,
)
from agentkit.memory._conflicts import RedirectEntry, reconcile_cross_pool_conflict
from agentkit.memory._ids import item_id_created_epoch
from agentkit.memory._journal import read_locked_pools
from agentkit.memory._lint import snapshot_pool_v3_files
from agentkit.memory._locks import sha256_file_if_exists
from agentkit.memory._publish import PublishResult
from agentkit.memory._routing import PoolRouting, _load_pool_routing_unlocked
from agentkit.memory._runners import _scrub_secret_text
from agentkit.memory._selector_format import format_catalog_line
from agentkit.memory._session_state import _append_jsonl
from agentkit.memory._stats_signals import (
    COMPACTOR_LOG_FILENAME,
    compute_channel_signals,
    extract_session_ids_from_sources,
    find_delivered_session_items,
)
from agentkit.memory._store import (
    load_pool_items,
    parse_item_bytes,
    pool_redirects_path,
    verify_v3_store,
)
from agentkit.memory._yaml import parse_iso_epoch, utc_now_rfc3339

_ITEMS_PREFIX = f"{V3_DIRNAME}/{ITEMS_DIRNAME}/"


@dataclass(slots=True)
class PoolSnapshot:
    """Consistent in-memory read snapshot of one pool (and read-only synced overlay for local)."""

    routing: PoolRouting
    items: dict[str, Item]
    before_files: dict[str, bytes]
    synced_items: dict[str, Item] = field(default_factory=dict)
    synced_redirects: dict[str, RedirectEntry] = field(default_factory=dict)
    synced_redirects_rev: str | None = None
    synced_loaded: bool = False

    def channels_of(self, item_id: str) -> list[str]:
        """Return the sorted slugs of the channels that hold `item_id`."""
        channels = self.routing.channels.items()
        return sorted(slug for slug, ch in channels if item_id in ch.members)

    def conflict_lines(self, item_ids: Container[str]) -> list[str]:
        """Render each open conflict that touches one of `item_ids`."""
        return [
            format_conflict_line(rec)
            for rec in self.routing.conflicts
            if any(
                i in item_ids for i in (rec.id_a, rec.id_b, *rec.resolved_partner_ids)
            )
        ]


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

    def add(self, step: Mapping[str, Any]) -> None:
        """Add the counts and the new list entries of one step's telemetry record."""
        for f in fields(self):
            value, total = step.get(f.name), getattr(self, f.name)
            if isinstance(total, int):
                setattr(self, f.name, total + int(value or 0))
                continue
            for entry in value or ():
                row = tuple(entry) if isinstance(entry, list) else entry
                if row not in total:
                    total.append(row)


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
        try:
            before_files, fs_issues = snapshot_pool_v3_files(pool_root, pool)
        except OSError as exc:
            raise ValidationError(
                f"cannot read {pool.value} store snapshot: {exc}"
            ) from exc
        if fs_issues:
            raise ValidationError(
                "store filesystem hazard(s): "
                + "; ".join(f"{i.file}: {i.message}" for i in fs_issues[:3])
            )
        items: dict[str, Item] = {}
        for rel, raw in before_files.items():
            if rel.startswith(_ITEMS_PREFIX) and rel.endswith(".md"):
                it = parse_item_bytes(raw, path=pool_root / rel, pool=pool)
                items[it.id] = it
        synced_items: dict[str, Item] = {}
        synced_redirects: dict[str, RedirectEntry] = {}
        synced_redirects_rev: str | None = None
        synced_loaded = False
        if pool is Pool.LOCAL and synced_root is not None:
            try:
                s_pr = _load_pool_routing_unlocked(synced_root, Pool.SYNCED)
                synced_items = {
                    it.id: it for it in load_pool_items(synced_root, Pool.SYNCED)
                }
                s_ids = set(s_pr.item_ids)
                synced_redirects = {e.old_id: e for e in s_pr.redirects}
                synced_redirects_rev = sha256_file_if_exists(
                    pool_redirects_path(synced_root, Pool.SYNCED)
                )
                synced_loaded = True
                reconciled = tuple(
                    reconcile_cross_pool_conflict(
                        rec,
                        synced_root=synced_root,
                        synced_item_ids=s_ids,
                        synced_redirects=synced_redirects,
                    )
                    for rec in pr.conflicts
                )
                pr = replace(pr, conflicts=reconciled)
            except (ValidationError, OSError):
                synced_items = {}
                synced_redirects = {}
                synced_redirects_rev = None
                synced_loaded = False
        return PoolSnapshot(
            routing=pr,
            items=items,
            before_files=before_files,
            synced_items=synced_items,
            synced_redirects=synced_redirects,
            synced_redirects_rev=synced_redirects_rev,
            synced_loaded=synced_loaded,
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
    snap: PoolSnapshot,
    state_dir: Path,
    published: PublishResult,
) -> None:
    """Add one committed `CompiledCompactorPlan` to `RunAccumulator` stats."""
    pool = snap.routing.pool.value
    initial_buffer = set(snap.routing.buffer_ids)
    buffered = {*plan.filed_ids, *plan.discarded_buffer_ids}
    merges: list[tuple[str, bool, tuple[str, ...]]] = []
    for src_id, target_id, is_rediscovery in plan.merged_pairs:
        if src_id not in initial_buffer:
            continue
        buffered.add(src_id)
        src = snap.items.get(src_id)
        sessions = extract_session_ids_from_sources(src.sources) if src else ()
        merges.append((target_id, is_rediscovery, sessions))
    pairs = [(sid, target_id) for target_id, _, sessions in merges for sid in sessions]
    delivered = find_delivered_session_items(state_dir, pairs) if pairs else set()
    rediscovered = [
        target_id
        for target_id, is_rediscovery, sessions in merges
        if (
            any((sid, target_id) not in delivered for sid in sessions)
            if sessions
            else is_rediscovery
        )
    ]
    acc.add(
        {
            "changed_files": [f"{pool}/{p}" for p in published.changed_paths],
            "deleted_files": [f"{pool}/{p}" for p in published.deleted_paths],
            "created_ids": plan.created_ids,
            "deleted_ids": plan.deleted_ids,
            "deleted_reasons": plan.deleted_reasons,
            "filed_ids": plan.filed_ids,
            "merged_count": len(plan.merged_pairs),
            "rediscovery_merges": len(rediscovered),
            "rediscovery_target_ids": rediscovered,
            "discarded_count": len(plan.discarded_buffer_ids),
            "buffer_processed": len(buffered),
            "conflicts_resolved": plan.conflicts_resolved,
            "warnings": published.warnings,
        }
    )


def routing_sections(snap: PoolSnapshot, state: CompactorState) -> dict[str, list[str]]:
    """Render the channel labels and the global channel's catalog lines."""
    streaks = {s: p.small_streak for s, p in state.channels.items()}
    global_ch = snap.routing.channels.get("global")
    return {
        "labels": build_channel_label_lines(snap.routing.channels, streaks),
        "global_lines": [
            format_catalog_line(mid, it.as_of, it.keywords, it.summary)
            for mid in (global_ch.members if global_ch is not None else ())
            if (it := snap.items.get(mid)) is not None
        ],
    }


def channel_sections(
    snap: PoolSnapshot,
    slug: str,
    *,
    state: CompactorState,
    state_dir: Path,
    policy: CompactorConfig,
    now: float,
) -> dict[str, list[str]]:
    """Render the open conflicts and the maintenance signals of one channel."""
    ch = snap.routing.channels[slug]
    signal = compute_channel_signals(
        state_dir,
        snap.routing,
        now=now,
        item_created_epochs={
            iid: item_created_epoch(iid, it) for iid, it in snap.items.items()
        },
    )[slug]
    progress = state.channels.get(slug)
    return {
        "conflicts": snap.conflict_lines(set(ch.members)),
        "signals": build_channel_signal_lines(
            signal,
            member_count=len(ch.members),
            policy=policy,
            small_streak=progress.small_streak if progress is not None else 0,
        ),
    }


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
