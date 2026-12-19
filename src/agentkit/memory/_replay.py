"""Deterministic 3-tier `PostCompact` replay planner strictly bounded to `<= max_chars`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit.memory._delivery import (
    DeliveredItemMeta,
    _extract_delivered,
    _extract_overflow,
    _pack_units_with_footer,
    _RankedUnit,
    _resolve_live_targets,
)
from agentkit.memory._ids import item_sort_key
from agentkit.memory._selector_format import _MAX_INBOX_CHARS, format_catalog_line
from agentkit.memory._selector_snapshot import (
    ConflictGroupSpec,
    SelectorSnapshot,
    build_conflict_groups,
    format_conflict_group,
)
from agentkit.memory._session_state import format_read_cmd


@dataclass(frozen=True, slots=True)
class ReplayPlan:
    """Complete output of `plan_replay()`, strictly bounded to `<= max_chars`."""

    text: str
    replayed_items: tuple[DeliveredItemMeta, ...]
    replayed_conflicts: Mapping[str, str]
    overflow_groups: tuple[dict[str, Any], ...]
    overflow_items: tuple[dict[str, Any], ...]
    overflow_token: str | None


def plan_replay(
    snapshot: SelectorSnapshot,
    *,
    session_id: str,
    injected: Mapping[str, Mapping[str, Any]],
    read_map: Mapping[str, Mapping[str, Any]],
    pending_deliveries: Mapping[str, Mapping[str, Any]],
    overflow_token: str | None,
    host_config: Path | None = None,
    max_chars: int = _MAX_INBOX_CHARS,
) -> ReplayPlan:
    """Plan deterministic 3-tier `PostCompact` replay strictly bounded to `<= max_chars`."""
    by_member_conflict = build_conflict_groups(snapshot.routing, snapshot.items)

    meta_by_id: dict[str, tuple[int, int]] = {
        iid: (
            int(meta.get("grade", 2)),
            int(meta.get("round", 0)),
        )
        for iid, meta in injected.items()
    }
    for pending in pending_deliveries.values():
        p_round = int(pending.get("round", 0))
        for item in pending.get("items", ()):
            if isinstance(item, Mapping) and isinstance(iid := item.get("id"), str):
                cand = (int(item.get("grade", 2)), p_round)
                if iid not in meta_by_id or cand > meta_by_id[iid]:
                    meta_by_id[iid] = cand

    live_candidates: set[str] = set()
    read_seq_live: dict[str, int] = {}
    live_meta: dict[str, tuple[int, int]] = {}
    for cid in sorted(set(read_map) | set(meta_by_id), key=item_sort_key):
        for tid in _resolve_live_targets(cid, snapshot, by_member_conflict):
            live_candidates.add(tid)
            if cid in read_map:
                seq = int(read_map[cid].get("read_seq", 0))
                read_seq_live[tid] = max(read_seq_live.get(tid, -1), seq)
            if cid in meta_by_id:
                cand = meta_by_id[cid]
                if tid not in live_meta or cand > live_meta[tid]:
                    live_meta[tid] = cand

    tier1_groups: list[ConflictGroupSpec] = []
    seen_cg: set[str] = set()
    for cid in sorted(live_candidates, key=item_sort_key):
        group = by_member_conflict.get(cid)
        if group is not None and group.canonical_id not in seen_cg:
            seen_cg.add(group.canonical_id)
            tier1_groups.append(group)

    conflict_members = {mid for g in tier1_groups for mid in g.member_ids}
    tier2_ids = sorted(
        (t for t in read_seq_live if t in snapshot.items and t not in conflict_members),
        key=lambda t: (-read_seq_live[t], item_sort_key(t)),
    )
    tier2_set = set(tier2_ids)
    tier3_ids = sorted(
        (
            t
            for t in live_candidates
            if t in snapshot.items and t not in conflict_members and t not in tier2_set
        ),
        key=lambda t: (
            -live_meta.get(t, (2, 0))[0],
            -live_meta.get(t, (2, 0))[1],
            item_sort_key(t),
        ),
    )

    all_units: list[_RankedUnit] = [
        _RankedUnit(
            canonical_id=g.canonical_id,
            grade=3,
            deferred=False,
            source_key="conflict",
            source_rank=idx,
            picked_this_round=False,
            rendered=format_conflict_group(g, snapshot.items),
            conflict_group=g,
        )
        for idx, g in enumerate(tier1_groups)
    ]
    for source_key, id_list in (("read", tier2_ids), ("unread", tier3_ids)):
        for pos, tid in enumerate(id_list):
            it = snapshot.items[tid]
            all_units.append(
                _RankedUnit(
                    canonical_id=tid,
                    grade=live_meta.get(tid, (2, 0))[0],
                    deferred=False,
                    source_key=source_key,
                    source_rank=pos,
                    picked_this_round=False,
                    rendered=format_catalog_line(
                        it.id, it.as_of, it.keywords, it.summary, is_buffer=it.is_buffer
                    ),
                    item=it,
                )
            )

    read_cmd = format_read_cmd(session_id, host_config=host_config)
    header = (
        f"[agentkit-memory] Replayed catalog after compaction "
        f"(session `{session_id}`; read via `{read_cmd}`):"
    )
    text, fitted, overflowed = _pack_units_with_footer(
        header,
        all_units,
        overflow_token=overflow_token,
        host_config=host_config,
        max_chars=max_chars,
    )
    replayed_items, replayed_conflicts = _extract_delivered(
        fitted, snapshot.items, grade_override=live_meta
    )
    ovf_groups, ovf_items, _, _ = _extract_overflow(overflowed, snapshot.items)
    return ReplayPlan(
        text=text,
        replayed_items=replayed_items,
        replayed_conflicts=replayed_conflicts,
        overflow_groups=ovf_groups,
        overflow_items=ovf_items,
        overflow_token=overflow_token if (ovf_groups or ovf_items) else None,
    )
