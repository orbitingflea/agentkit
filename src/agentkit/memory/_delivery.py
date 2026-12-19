"""Pure conflict-aware selector delivery planner strictly bounded to `<= max_chars`."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit.memory import ValidationError
from agentkit.memory._conflicts import resolve_redirect
from agentkit.memory._selector_format import (
    _MAX_INBOX_CHARS,
    _OVERFLOW_FOOTER_RESERVE,
    delivery_header,
    format_catalog_line,
    format_overflow_footer,
)
from agentkit.memory._selector_snapshot import (
    ConflictGroupSpec,
    SelectorSnapshot,
    SnapshotItem,
    build_conflict_groups,
    format_conflict_group,
    serialize_conflict_group,
    serialize_overflow_item,
)
from agentkit.memory._session_state import active_deferred_entries

DEFAULT_RESURFACE_AFTER_ROUNDS: int = 12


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
class DeliveryPlan:
    """Complete output of `plan_delivery()`, strictly bounded to `<= max_chars`."""

    text: str
    next_round: int
    delivered_items: tuple[DeliveredItemMeta, ...]
    delivered_conflicts: Mapping[str, str]
    deferred_items: tuple[tuple[str, int], ...]
    overflow_groups: tuple[dict[str, Any], ...]
    overflow_items: tuple[dict[str, Any], ...]
    overflow_token: str | None
    overflow_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _RankedUnit:
    canonical_id: str
    grade: int
    deferred: bool
    source_key: str
    source_rank: int
    picked_this_round: bool
    rendered: str
    conflict_group: ConflictGroupSpec | None = None
    item: SnapshotItem | None = None


def _pack_units_with_footer(
    header: str,
    units: Sequence[_RankedUnit],
    *,
    overflow_token: str | None,
    host_config: Path | None = None,
    max_chars: int,
) -> tuple[str, list[_RankedUnit], list[_RankedUnit]]:
    if not units:
        return "", [], []
    if len(header) + sum(1 + len(u.rendered) for u in units) <= max_chars:
        return "\n".join([header, *(u.rendered for u in units)]), list(units), []

    cg_total = sum(1 for u in units if u.conflict_group is not None)
    sample_footer = format_overflow_footer(
        cg_total, len(units) - cg_total, overflow_token, host_config=host_config
    )
    budget = max_chars - max(_OVERFLOW_FOOTER_RESERVE, len(sample_footer)) - 1
    used = len(header)
    fitted: list[_RankedUnit] = []
    overflowed: list[_RankedUnit] = []
    for unit in units:
        needed = 1 + len(unit.rendered)
        if used + needed <= budget:
            fitted.append(unit)
            used += needed
        else:
            overflowed.append(unit)

    def _footer(ovf: Sequence[_RankedUnit]) -> str:
        cg_n = sum(1 for u in ovf if u.conflict_group is not None)
        return format_overflow_footer(
            cg_n, len(ovf) - cg_n, overflow_token, host_config=host_config
        )

    def _render(fit: Sequence[_RankedUnit], ovf: Sequence[_RankedUnit]) -> str:
        return "\n".join([header, *(u.rendered for u in fit), _footer(ovf)])

    text = _render(fitted, overflowed)
    while len(text) > max_chars and fitted:
        overflowed.insert(0, fitted.pop())
        text = _render(fitted, overflowed)
    if len(text) > max_chars:
        footer = _footer(overflowed)
        text = footer if len(footer) <= max_chars else footer[: max(0, max_chars)]
    return text, fitted, overflowed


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


def _extract_overflow(
    overflowed: Sequence[_RankedUnit],
    items: Mapping[str, SnapshotItem],
    *,
    collect_deferred: bool = False,
) -> tuple[
    tuple[dict[str, Any], ...],
    tuple[dict[str, Any], ...],
    tuple[str, ...],
    tuple[tuple[str, int], ...],
]:
    groups: list[dict[str, Any]] = []
    ovf_items: list[dict[str, Any]] = []
    ovf_ids: list[str] = []
    deferred: list[tuple[str, int]] = []
    def_seen: set[str] = set()
    for u in overflowed:
        if u.conflict_group is not None:
            groups.append(serialize_conflict_group(u.conflict_group, items))
            for mid in u.conflict_group.member_ids:
                if mid not in ovf_ids:
                    ovf_ids.append(mid)
                if (
                    collect_deferred
                    and u.picked_this_round
                    and u.grade >= 2
                    and mid in items
                    and mid not in def_seen
                ):
                    def_seen.add(mid)
                    deferred.append((mid, u.grade))
        elif u.item is not None:
            ovf_items.append(serialize_overflow_item(u.item, u.grade))
            if u.item.id not in ovf_ids:
                ovf_ids.append(u.item.id)
            if (
                collect_deferred
                and u.picked_this_round
                and u.grade >= 2
                and u.item.id not in def_seen
            ):
                def_seen.add(u.item.id)
                deferred.append((u.item.id, u.grade))
    return tuple(groups), tuple(ovf_items), tuple(ovf_ids), tuple(deferred)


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


def _merge_picks_and_deferred(
    picks: Sequence[CandidatePick],
    snapshot: SelectorSnapshot,
    by_member_conflict: Mapping[str, ConflictGroupSpec],
    *,
    deferred: Mapping[str, Any],
    session_round: int,
) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for p in picks:
        for rid in _resolve_live_targets(p.id, snapshot, by_member_conflict):
            cur = merged.get(rid)
            if cur is None:
                merged[rid] = {
                    "grade": p.grade,
                    "source_key": p.source_key,
                    "source_rank": p.source_rank,
                    "deferred": False,
                    "picked_this_round": True,
                }
            elif p.grade > cur["grade"] or (
                p.grade == cur["grade"] and p.source_rank < cur["source_rank"]
            ):
                cur.update(
                    grade=p.grade,
                    source_key=p.source_key,
                    source_rank=p.source_rank,
                    picked_this_round=True,
                )

    for idx, (did, dgrade) in enumerate(
        active_deferred_entries(deferred, session_round)
    ):
        for rid in _resolve_live_targets(did, snapshot, by_member_conflict):
            cur = merged.get(rid)
            if cur is None:
                merged[rid] = {
                    "grade": dgrade,
                    "source_key": "deferred",
                    "source_rank": idx,
                    "deferred": True,
                    "picked_this_round": False,
                }
            else:
                cur["deferred"] = True
                cur["grade"] = max(cur["grade"], dgrade)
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
    deferred: Mapping[str, Any],
    turn_key: str,
    overflow_token: str | None,
    host_config: Path | None = None,
    max_chars: int = _MAX_INBOX_CHARS,
) -> DeliveryPlan:
    """Plan conflict-safe, fair-ranked, `<= max_chars` selector delivery."""
    next_round = session_round + 1
    by_member_conflict = build_conflict_groups(snapshot.routing, snapshot.items)
    merged = _merge_picks_and_deferred(
        picks,
        snapshot,
        by_member_conflict,
        deferred=deferred,
        session_round=session_round,
    )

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
                    deferred=any(m["deferred"] for m in m_infos),
                    source_key=best_m["source_key"],
                    source_rank=best_m["source_rank"],
                    picked_this_round=any(m["picked_this_round"] for m in m_infos),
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
                deferred=info["deferred"],
                source_key=info["source_key"],
                source_rank=info["source_rank"],
                picked_this_round=info["picked_this_round"],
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
                0 if u.deferred else 1,
                u.source_rank,
                _tie_hash(u.canonical_id),
            )
        )
        for pos, u in enumerate(group_list):
            rr_rank[u.canonical_id] = pos

    units.sort(
        key=lambda u: (
            -u.grade,
            0 if u.deferred else 1,
            rr_rank[u.canonical_id],
            _tie_hash(u.canonical_id),
        )
    )

    header = delivery_header(
        session_id, is_first=(not injected), host_config=host_config
    )
    text, fitted, overflowed = _pack_units_with_footer(
        header,
        units,
        overflow_token=overflow_token,
        host_config=host_config,
        max_chars=max_chars,
    )
    delivered_items, delivered_conflicts = _extract_delivered(fitted, snapshot.items)
    ovf_groups, ovf_items, ovf_ids, deferred_next = _extract_overflow(
        overflowed, snapshot.items, collect_deferred=True
    )
    return DeliveryPlan(
        text=text,
        next_round=next_round,
        delivered_items=delivered_items,
        delivered_conflicts=delivered_conflicts,
        deferred_items=deferred_next,
        overflow_groups=ovf_groups,
        overflow_items=ovf_items,
        overflow_token=overflow_token if (ovf_groups or ovf_items) else None,
        overflow_ids=ovf_ids,
    )
