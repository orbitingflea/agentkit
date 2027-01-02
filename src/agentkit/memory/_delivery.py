"""Pure conflict-aware selector delivery planner."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agentkit.memory import ValidationError
from agentkit.memory._conflicts import resolve_redirect
from agentkit.memory._ids import item_sort_key
from agentkit.memory._selector_format import (
    delivery_header,
)
from agentkit.memory._selector_snapshot import (
    ConflictGroupSpec,
    SelectorSnapshot,
    SnapshotItem,
    _record_node_ids,
    build_conflict_groups,
    format_conflict_group,
    format_note,
)

DEFAULT_RESURFACE_AFTER_ROUNDS: int = 12
MIN_DELIVERY_GRADE: int = 3
_MAX_POST_UTF16: int = 8_500
_MAX_POST_UTF8_BYTES: int = 60_000


@dataclass(frozen=True, slots=True)
class CandidatePick:
    """One candidate item with the 0-10 grade of the check wave."""

    id: str
    grade: int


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
    chunks: tuple[DeliveryChunk, ...]


@dataclass(frozen=True, slots=True)
class _RankedUnit:
    canonical_id: str
    grade: int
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
    """Split a conflict group that exceeds one post while keeping both sides together.

    Only the last part completes the group.
    """
    group = unit.conflict_group
    if group is None or _fits_post(f"{header}\n{unit.rendered}"):
        return [unit]
    if len(group.records) >= 2:
        mid = len(group.records) // 2
        halves = (group.records[:mid], group.records[mid:])
    elif len(group.records) == 1 and len(group.records[0].resolved_partner_ids) >= 2:
        rec = group.records[0]
        mid = len(rec.resolved_partner_ids) // 2
        halves = (
            (replace(rec, resolved_partner_ids=rec.resolved_partner_ids[:mid]),),
            (replace(rec, resolved_partner_ids=rec.resolved_partner_ids[mid:]),),
        )
    else:
        return [unit]
    parts: list[_RankedUnit] = []
    for records, completes in (
        (halves[0], False),
        (halves[1], unit.completes_group),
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
                    out.append(
                        DeliveredItemMeta(
                            id=mid, line_hash=items[mid].line_hash, grade=u.grade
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


def _is_group_suppressed(
    group: ConflictGroupSpec,
    *,
    next_round: int,
    seen_conflicts: Mapping[str, Mapping[str, Any]],
) -> bool:
    prev = seen_conflicts.get(group.canonical_id)
    return (
        prev is not None
        and prev.get("state_hash") == group.state_hash
        and (next_round - int(prev.get("round", 0))) < DEFAULT_RESURFACE_AFTER_ROUNDS
    )


def undelivered_ids(
    item_ids: Sequence[str],
    snapshot: SelectorSnapshot,
    *,
    session_round: int,
    injected: Mapping[str, Mapping[str, Any]],
    read_map: Mapping[str, Mapping[str, Any]],
    seen_conflicts: Mapping[str, Mapping[str, Any]],
) -> tuple[str, ...]:
    """Return the live items of `item_ids` that `plan_delivery` would not suppress."""
    next_round = session_round + 1
    by_member_conflict = build_conflict_groups(snapshot.routing, snapshot.items)
    out: dict[str, None] = {}
    for item_id in item_ids:
        for live_id in _resolve_live_targets(item_id, snapshot, by_member_conflict):
            item = snapshot.items.get(live_id)
            if item is None:
                continue
            group = by_member_conflict.get(live_id)
            if (
                _is_group_suppressed(
                    group, next_round=next_round, seen_conflicts=seen_conflicts
                )
                if group is not None
                else _is_single_item_suppressed(
                    item, next_round=next_round, injected=injected, read_map=read_map
                )
            ):
                continue
            out[live_id] = None
    return tuple(out)


def plan_delivery(
    picks: Sequence[CandidatePick],
    snapshot: SelectorSnapshot,
    *,
    session_id: str,
    session_round: int,
    injected: Mapping[str, Mapping[str, Any]],
    read_map: Mapping[str, Mapping[str, Any]],
    seen_conflicts: Mapping[str, Mapping[str, Any]],
    min_grade: int = MIN_DELIVERY_GRADE,
    host_config: Path | None = None,
) -> DeliveryPlan:
    """Plan the conflict-safe delivery of the picks from `min_grade` up, best first."""
    next_round = session_round + 1
    by_member_conflict = build_conflict_groups(snapshot.routing, snapshot.items)
    grades: dict[str, int] = {}
    for pick in picks:
        if pick.grade < min_grade:
            continue
        for live_id in _resolve_live_targets(pick.id, snapshot, by_member_conflict):
            grades[live_id] = max(pick.grade, grades.get(live_id, pick.grade))

    units: list[_RankedUnit] = []
    seen_groups: set[str] = set()
    for item_id, grade in grades.items():
        group = by_member_conflict.get(item_id)
        if group is not None:
            if group.canonical_id in seen_groups:
                continue
            seen_groups.add(group.canonical_id)
            if _is_group_suppressed(
                group, next_round=next_round, seen_conflicts=seen_conflicts
            ):
                continue
            units.append(
                _RankedUnit(
                    canonical_id=group.canonical_id,
                    grade=max(grades[m] for m in group.member_ids if m in grades),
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
                grade=grade,
                rendered=format_note(snap_item),
                item=snap_item,
            )
        )
    units.sort(key=lambda u: -u.grade)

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
    return DeliveryPlan(next_round=next_round, chunks=chunks)
