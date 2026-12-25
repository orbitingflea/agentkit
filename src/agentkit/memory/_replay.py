"""Deterministic 3-tier `PostCompact` replay planner."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit._markdown import render
from agentkit.memory._delivery import (
    DeliveredItemMeta,
    DeliveryChunk,
    _chunk_units,
    _extract_delivered,
    _RankedUnit,
    _resolve_live_targets,
)
from agentkit.memory._ids import item_sort_key
from agentkit.memory._selector_format import format_catalog_line
from agentkit.memory._selector_snapshot import (
    ConflictGroupSpec,
    SelectorSnapshot,
    build_conflict_groups,
    format_conflict_group,
)
from agentkit.memory._session_state import format_read_cmd

# The hook runner rejects a hook that prints more than 1 MiB.
_MAX_HOOK_REPLY_BYTES = 1_000_000


def fits_hook_reply(text: str) -> bool:
    """Return whether the hook runner accepts `text` as the context of one reply."""
    encoded = json.dumps(text, ensure_ascii=False).encode("utf-8")
    return len(encoded) <= _MAX_HOOK_REPLY_BYTES


@dataclass(frozen=True, slots=True)
class ReplayPlan:
    """Complete output of `plan_replay()`."""

    text: str
    replayed_items: tuple[DeliveredItemMeta, ...]
    replayed_conflicts: Mapping[str, str]
    overflow: tuple[DeliveryChunk, ...] = ()


def plan_replay(
    snapshot: SelectorSnapshot,
    *,
    session_id: str,
    injected: Mapping[str, Mapping[str, Any]],
    read_map: Mapping[str, Mapping[str, Any]],
    host_config: Path | None = None,
) -> ReplayPlan:
    """Plan deterministic 3-tier `PostCompact` replay of the items that the session has seen."""
    by_member_conflict = build_conflict_groups(snapshot.routing, snapshot.items)

    meta_by_id: dict[str, tuple[int, int]] = {
        iid: (
            int(meta.get("grade", 2)),
            int(meta.get("round", 0)),
        )
        for iid, meta in injected.items()
    }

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
            source_key="conflict",
            source_rank=idx,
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
                    source_key=source_key,
                    source_rank=pos,
                    rendered=format_catalog_line(
                        it.id, it.as_of, it.keywords, it.summary, is_buffer=it.is_buffer
                    ),
                    item=it,
                )
            )

    read_cmd = format_read_cmd(session_id, host_config=host_config)
    header = render("memory/catalog#replay", session=session_id, command=read_cmd)

    def _text(units: Sequence[_RankedUnit]) -> str:
        return "\n".join([header, *(u.rendered for u in units)]) if units else ""

    shown = all_units
    while not fits_hook_reply(_text(shown)):
        shown = shown[: len(shown) // 2]
    replayed_items, replayed_conflicts = _extract_delivered(
        shown, snapshot.items, grade_override=live_meta
    )
    overflow = _chunk_units(
        all_units[len(shown) :],
        first_header=header,
        cont_header=header,
        items=snapshot.items,
    )
    return ReplayPlan(
        text=_text(shown),
        replayed_items=replayed_items,
        replayed_conflicts=replayed_conflicts,
        overflow=overflow,
    )
