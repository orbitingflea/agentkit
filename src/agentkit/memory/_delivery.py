"""Pure conflict-aware selector delivery planner."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agentkit.memory import ValidationError
from agentkit.memory._conflicts import resolve_redirect
from agentkit.memory._ids import item_sort_key
from agentkit.memory._selector_format import (
    delivery_header,
    format_catalog_line,
)
from agentkit.memory._selector_snapshot import (
    ConflictGroupSpec,
    SelectorSnapshot,
    SnapshotItem,
    _record_node_ids,
    build_conflict_groups,
    format_conflict_group,
)

DEFAULT_RESURFACE_AFTER_ROUNDS: int = 12
MIN_DELIVERY_GRADE: int = 2
_MAX_POST_UTF16: int = 8_500
_MAX_POST_UTF8_BYTES: int = 60_000


@dataclass(frozen=True, slots=True)
class CandidatePick:
    """One scored candidate item emitted by a selector wave/page."""

    id: str
    grade: int
    source_key: str
    source_rank: int


@dataclass(frozen=True, slots=True)
class DeliveredItemMeta:
    """Metadata persisted for each item actually rendered in a delivery or replay."""

    id: str
    line_hash: str
    grade: int


@dataclass(frozen=True, slots=True)
class DeliveryChunk:
    """One transport-sized inbox message with the items and conflicts it carries."""

    text: str
    delivered_items: tuple[DeliveredItemMeta, ...]
    delivered_conflicts: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class DeliveryPlan:
    """Complete output of `plan_delivery()`."""

    next_round: int
    delivered_items: tuple[DeliveredItemMeta, ...]
    chunks: tuple[DeliveryChunk, ...]


@dataclass(frozen=True, slots=True)
class _RankedUnit:
    canonical_id: str
    grade: int
    source_key: str
    source_rank: int
    rendered: str
    conflict_group: ConflictGroupSpec | None = None
    item: SnapshotItem | None = None
    completes_group: bool = True


def _fits_post(text: str) -> bool:
    return (
        len(text.encode("utf-16-le")) // 2 <= _MAX_POST_UTF16
        and len(text.encode("utf-8")) <= _MAX_POST_UTF8_BYTES
    )


def _split_unit(
    unit: _RankedUnit, header: str, items: Mapping[str, SnapshotItem]
) -> list[_RankedUnit]:
    """Split a conflict group that exceeds one post into parts that keep each pair whole.

    Only the last part completes the group.
    """
    group = unit.conflict_group
    if (
        group is None
        or len(group.records) < 2
        or _fits_post(f"{header}\n{unit.rendered}")
    ):
        return [unit]
    mid = len(group.records) // 2
    parts: list[_RankedUnit] = []
    for records, completes in (
        (group.records[:mid], False),
        (group.records[mid:], unit.completes_group),
    ):
        nodes = {node for rec in records for node in _record_node_ids(rec)}
        part = replace(
            group,
            records=records,
            member_ids=tuple(sorted(nodes, key=item_sort_key)),
        )
        half = replace(
            unit,
            rendered=format_conflict_group(part, items),
            conflict_group=part,
            completes_group=completes,
        )
        parts.extend(_split_unit(half, header, items))
    return parts


def _chunk_units(
    units: Sequence[_RankedUnit],
    *,
    first_header: str,
    cont_header: str,
    items: Mapping[str, SnapshotItem],
) -> tuple[DeliveryChunk, ...]:
    if not units:
        return ()
    longest_header = max(first_header, cont_header, key=len)
    parts = [p for unit in units for p in _split_unit(unit, longest_header, items)]
    posts: list[tuple[str, list[_RankedUnit]]] = []
    text, cur = first_header, []
    for part in parts:
        extended = f"{text}\n{part.rendered}"
        if cur and not _fits_post(extended):
            posts.append((text, cur))
            extended, cur = f"{cont_header}\n{part.rendered}", []
        text = extended
        cur.append(part)
    posts.append((text, cur))
    return tuple(
        DeliveryChunk(text, *_extract_delivered(cur, items)) for text, cur in posts
    )


def _extract_delivered(
    fitted: Sequence[_RankedUnit],
    items: Mapping[str, SnapshotItem],
    *,
    grade_override: Mapping[str, tuple[int, int]] | None = None,
) -> tuple[tuple[DeliveredItemMeta, ...], dict[str, str]]:
    out: list[DeliveredItemMeta] = []
    seen: set[str] = set()
    conflicts: dict[str, str] = {}
    for u in fitted:
        if u.conflict_group is not None:
            if u.completes_group:
                conflicts[u.conflict_group.canonical_id] = u.conflict_group.state_hash
            for mid in u.conflict_group.member_ids:
                if mid in items and mid not in seen:
                    seen.add(mid)
                    g = (
                        grade_override[mid][0]
                        if grade_override and mid in grade_override
                        else u.grade
                    )
                    out.append(
                        DeliveredItemMeta(
                            id=mid, line_hash=items[mid].line_hash, grade=g
                        )
                    )
        elif u.item is not None and u.item.id not in seen:
            seen.add(u.item.id)
            out.append(
                DeliveredItemMeta(
                    id=u.item.id, line_hash=u.item.line_hash, grade=u.grade
                )
            )
    return tuple(out), conflicts


def _resolve_live_targets(
    item_id: str,
    snapshot: SelectorSnapshot,
    by_member_conflict: Mapping[str, ConflictGroupSpec],
) -> tuple[str, ...]:
    if item_id in snapshot.items:
        return (item_id,)
    try:
        redirected = resolve_redirect(item_id, snapshot.routing.redirects)
    except ValidationError:
        redirected = ()
    live = tuple(
        tid for tid in redirected if tid in snapshot.items or tid in by_member_conflict
    )
    if live:
        return live
    return (item_id,) if item_id in by_member_conflict else ()


def _is_single_item_suppressed(
    item: SnapshotItem,
    *,
    next_round: int,
    injected: Mapping[str, Mapping[str, Any]],
    read_map: Mapping[str, Mapping[str, Any]],
) -> bool:
    if item.id in read_map and read_map[item.id].get("sha256") == item.rev:
        return True
    meta = injected.get(item.id)
    if meta is not None:
        inj_round = int(meta.get("round", 0))
        saved_hash = str(meta.get("line_hash", ""))
        if saved_hash and saved_hash != item.line_hash:
            return False
        if item.id in read_map and not saved_hash:
            return False
        return (next_round - inj_round) < DEFAULT_RESURFACE_AFTER_ROUNDS
    return False


def _merge_picks(
    picks: Sequence[CandidatePick],
    snapshot: SelectorSnapshot,
    by_member_conflict: Mapping[str, ConflictGroupSpec],
) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for p in picks:
        if p.grade < MIN_DELIVERY_GRADE:
            continue
        for rid in _resolve_live_targets(p.id, snapshot, by_member_conflict):
            cur = merged.get(rid)
            if cur is None:
                merged[rid] = {
                    "grade": p.grade,
                    "source_key": p.source_key,
                    "source_rank": p.source_rank,
                }
            elif p.grade > cur["grade"] or (
                p.grade == cur["grade"] and p.source_rank < cur["source_rank"]
            ):
                cur.update(
                    grade=p.grade,
                    source_key=p.source_key,
                    source_rank=p.source_rank,
                )
    return merged


def plan_delivery(
    picks: Sequence[CandidatePick],
    snapshot: SelectorSnapshot,
    *,
    session_id: str,
    session_round: int,
    injected: Mapping[str, Mapping[str, Any]],
    read_map: Mapping[str, Mapping[str, Any]],
    seen_conflicts: Mapping[str, Mapping[str, Any]],
    turn_key: str,
    host_config: Path | None = None,
) -> DeliveryPlan:
    """Plan conflict-safe, fair-ranked selector delivery for grade >= 2 picks."""
    next_round = session_round + 1
    by_member_conflict = build_conflict_groups(snapshot.routing, snapshot.items)
    merged = _merge_picks(picks, snapshot, by_member_conflict)

    units: list[_RankedUnit] = []
    seen_groups: set[str] = set()

    for item_id, info in merged.items():
        group = by_member_conflict.get(item_id)
        if group is not None:
            if group.canonical_id in seen_groups:
                continue
            seen_groups.add(group.canonical_id)
            m_infos = [merged[m] for m in group.member_ids if m in merged]
            best_m = min(m_infos, key=lambda m: (-m["grade"], m["source_rank"]))
            prev = seen_conflicts.get(group.canonical_id)
            if (
                prev is not None
                and prev.get("state_hash") == group.state_hash
                and (next_round - int(prev.get("round", 0)))
                < DEFAULT_RESURFACE_AFTER_ROUNDS
            ):
                continue
            units.append(
                _RankedUnit(
                    canonical_id=group.canonical_id,
                    grade=max(m["grade"] for m in m_infos),
                    source_key=best_m["source_key"],
                    source_rank=best_m["source_rank"],
                    rendered=format_conflict_group(group, snapshot.items),
                    conflict_group=group,
                )
            )
            continue

        snap_item = snapshot.items.get(item_id)
        if snap_item is None or _is_single_item_suppressed(
            snap_item,
            next_round=next_round,
            injected=injected,
            read_map=read_map,
        ):
            continue
        units.append(
            _RankedUnit(
                canonical_id=snap_item.id,
                grade=info["grade"],
                source_key=info["source_key"],
                source_rank=info["source_rank"],
                rendered=format_catalog_line(
                    snap_item.id,
                    snap_item.as_of,
                    snap_item.keywords,
                    snap_item.summary,
                    is_buffer=snap_item.is_buffer,
                ),
                item=snap_item,
            )
        )

    def _tie_hash(cid: str) -> str:
        return hashlib.sha256(f"{turn_key}:{cid}".encode()).hexdigest()

    by_source: dict[str, list[_RankedUnit]] = {}
    for u in units:
        by_source.setdefault(u.source_key, []).append(u)
    rr_rank: dict[str, int] = {}
    for group_list in by_source.values():
        group_list.sort(
            key=lambda u: (
                -u.grade,
                u.source_rank,
                _tie_hash(u.canonical_id),
            )
        )
        for pos, u in enumerate(group_list):
            rr_rank[u.canonical_id] = pos

    units.sort(
        key=lambda u: (
            -u.grade,
            rr_rank[u.canonical_id],
            _tie_hash(u.canonical_id),
        )
    )

    first_header = delivery_header(
        session_id, is_first=(not injected), host_config=host_config
    )
    cont_header = delivery_header(session_id, is_first=False, host_config=host_config)
    chunks = _chunk_units(
        units,
        first_header=first_header,
        cont_header=cont_header,
        items=snapshot.items,
    )
    delivered_items, _ = _extract_delivered(units, snapshot.items)
    return DeliveryPlan(
        next_round=next_round,
        delivered_items=delivered_items,
        chunks=chunks,
    )
