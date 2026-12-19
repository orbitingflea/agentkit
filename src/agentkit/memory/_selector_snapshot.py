"""Locked selector snapshots and indivisible conflict-group graph/rendering (R3, H7)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit._markdown import render
from agentkit.memory import Pool, StoreLayout, ValidationError
from agentkit.memory._conflicts import ConflictRecord, PartnerSnapshot, resolve_redirect
from agentkit.memory._ids import item_sort_key, pool_for_item_id
from agentkit.memory._journal import read_locked_pools
from agentkit.memory._routing import RoutingSnapshot, _load_routing_unlocked
from agentkit.memory._selector_format import format_catalog_line
from agentkit.memory._store import load_item, pool_items_dir, resolve_target_pools
from agentkit.memory._types import _CatalogLineMixin


@dataclass(frozen=True, slots=True)
class SnapshotItem(_CatalogLineMixin):
    """Pinned read-only item metadata captured under `LOCK_SH`."""

    id: str
    pool: Pool
    keywords: str
    summary: str
    as_of: str
    sources: tuple[str, ...]
    rev: str
    is_buffer: bool
    channels: tuple[str, ...] = ()

    @property
    def line_hash(self) -> str:
        raw = f"{self.id}|{self.as_of}|{self.keywords}|{self.summary}|{self.rev}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class SelectorSnapshot:
    """Consistent routing view plus pinned item metadata for selector/replay planning."""

    routing: RoutingSnapshot
    items: Mapping[str, SnapshotItem]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ConflictGroupSpec:
    """Indivisible connected component of unresolved conflict records."""

    canonical_id: str
    records: tuple[ConflictRecord, ...]
    member_ids: tuple[str, ...]
    state_hash: str


def _load_snapshot_items_unlocked(
    routing: RoutingSnapshot,
    target_ids: set[str],
    warnings: list[str],
) -> dict[str, SnapshotItem]:
    buf_set = set(routing.buffer_ids)
    loaded: dict[str, SnapshotItem] = {}
    for item_id in sorted(target_ids, key=item_sort_key):
        try:
            pool = pool_for_item_id(item_id)
        except ValidationError:
            continue
        pr = routing.pools.get(pool)
        if pr is None:
            continue
        path = pool_items_dir(pr.root, pool) / f"{item_id}.md"
        if not path.is_file() or path.is_symlink():
            continue
        try:
            item = load_item(path, pool=pool)
        except ValidationError as exc:
            warnings.append(f"{pool.value}/{path.name}: {exc}")
            continue
        loaded[item.id] = SnapshotItem(
            id=item.id,
            pool=pool,
            keywords=item.keywords,
            summary=item.summary,
            as_of=item.as_of,
            sources=item.sources,
            rev=item.revision.sha256,
            is_buffer=(item.id in buf_set),
            channels=routing.item_channels.get(item.id, ()),
        )
    return loaded


def _conflict_referenced_ids(routing: RoutingSnapshot) -> set[str]:
    ids: set[str] = set()
    for rec in routing.conflicts:
        ids.add(rec.id_a)
        ids.add(rec.id_b)
        ids.update(rec.resolved_partner_ids)
    return ids


def _resolve_target_ids(routing: RoutingSnapshot, raw_ids: Sequence[str]) -> set[str]:
    out: set[str] = set()
    for item_id in raw_ids:
        out.add(item_id)
        try:
            out.update(resolve_redirect(item_id, routing.redirects))
        except ValidationError:
            pass
    return out


def _load_snapshot_unlocked(
    layout: StoreLayout,
    target_pools: tuple[Pool, ...],
    *,
    select_wanted: Callable[[RoutingSnapshot], set[str]],
) -> SelectorSnapshot:
    warnings: list[str] = []
    routing = _load_routing_unlocked(
        layout, target_pools, skip_uninitialized=(len(target_pools) > 1)
    )
    wanted = select_wanted(routing)
    wanted.update(_conflict_referenced_ids(routing))
    items = _load_snapshot_items_unlocked(routing, wanted, warnings)
    return SelectorSnapshot(routing=routing, items=items, warnings=tuple(warnings))


def _load_snapshot_locked(
    layout: StoreLayout,
    *,
    state_dir: Path,
    select_wanted: Callable[[RoutingSnapshot], set[str]],
) -> SelectorSnapshot:
    target_pools = resolve_target_pools(layout)
    with read_locked_pools(
        state_dir, synced=(layout.synced is not None), local=(layout.local is not None)
    ):
        return _load_snapshot_unlocked(
            layout, target_pools, select_wanted=select_wanted
        )


def load_selector_snapshot(
    layout: StoreLayout,
    *,
    state_dir: Path,
    extra_item_ids: Sequence[str] = (),
    include_wave0: bool = True,
    include_all: bool = False,
) -> SelectorSnapshot:
    """Load routing plus pinned `SnapshotItem`s under one `LOCK_SH(synced -> local)`."""

    def _select(routing: RoutingSnapshot) -> set[str]:
        wanted: set[str] = set()
        if include_all:
            for pr in routing.pools.values():
                wanted.update(pr.item_ids)
        else:
            if include_wave0:
                wanted.update(routing.buffer_ids)
                for ch in routing.channels.values():
                    if ch.scan == "always":
                        wanted.update(ch.all_members)
            wanted.update(_resolve_target_ids(routing, extra_item_ids))
        return wanted

    return _load_snapshot_locked(layout, state_dir=state_dir, select_wanted=_select)


def extend_selector_snapshot(
    snapshot: SelectorSnapshot,
    layout: StoreLayout,
    *,
    state_dir: Path,
    channel_slugs: Sequence[str] = (),
    extra_item_ids: Sequence[str] = (),
) -> SelectorSnapshot:
    """Reload routing and all retained, Wave 1, extra, and conflict items under one `LOCK_SH`."""

    def _select(routing: RoutingSnapshot) -> set[str]:
        wanted: set[str] = set(_resolve_target_ids(routing, tuple(snapshot.items)))
        wanted.update(_resolve_target_ids(routing, extra_item_ids))
        for slug in channel_slugs:
            ch = routing.channels.get(slug)
            if ch is not None:
                wanted.update(ch.all_members)
        return wanted

    return _load_snapshot_locked(layout, state_dir=state_dir, select_wanted=_select)


def _record_node_ids(rec: ConflictRecord) -> tuple[str, ...]:
    nodes = [rec.id_a, rec.id_b, *rec.resolved_partner_ids]
    return tuple(sorted(set(nodes), key=item_sort_key))


def build_conflict_groups(
    routing: RoutingSnapshot,
    items: Mapping[str, SnapshotItem],
) -> dict[str, ConflictGroupSpec]:
    """Return `by_member_id` connected conflict components."""
    if not routing.conflicts:
        return {}
    parent: dict[str, str] = {}

    def _find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if item_sort_key(ra) <= item_sort_key(rb):
                parent[rb] = ra
            else:
                parent[ra] = rb

    for rec in routing.conflicts:
        nodes = _record_node_ids(rec)
        for node in nodes:
            parent.setdefault(node, node)
        for nxt in nodes[1:]:
            _union(nodes[0], nxt)

    comp_recs: dict[str, list[ConflictRecord]] = {}
    comp_nodes: dict[str, set[str]] = {}
    for rec in routing.conflicts:
        root = _find(rec.id_a)
        comp_recs.setdefault(root, []).append(rec)
        comp_nodes.setdefault(root, set()).update(_record_node_ids(rec))

    by_member: dict[str, ConflictGroupSpec] = {}
    for root, recs in comp_recs.items():
        members = tuple(sorted(comp_nodes[root], key=item_sort_key))
        ordered_recs = tuple(
            sorted(recs, key=lambda r: (item_sort_key(r.id_a), item_sort_key(r.id_b)))
        )
        canonical_id = "conflict:" + ",".join(members)
        state_payload = {
            "members": [(m, items[m].rev if m in items else "") for m in members],
            "records": [
                (
                    r.id_a,
                    r.id_b,
                    r.rev_a,
                    r.rev_b,
                    r.status,
                    r.needs_recheck,
                    list(r.resolved_partner_ids),
                )
                for r in ordered_recs
            ],
        }
        state_hash = hashlib.sha256(
            json.dumps(state_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        spec = ConflictGroupSpec(
            canonical_id=canonical_id,
            records=ordered_recs,
            member_ids=members,
            state_hash=state_hash,
        )
        for mid in members:
            by_member[mid] = spec
    return by_member


def _compact_sources(sources: Sequence[str]) -> str:
    return ", ".join(sources) if sources else "(none)"


def _format_snapshot_partner(snap: PartnerSnapshot, *, tag: str) -> str:
    return render(
        "memory/catalog#snapshot",
        id=snap.id,
        date=snap.as_of,
        tag=tag,
        line=snap.catalog_line,
        sources=_compact_sources(snap.sources),
    )


def format_conflict_group(
    group: ConflictGroupSpec,
    items: Mapping[str, SnapshotItem],
) -> str:
    """Render one indivisible conflict group with dates, summaries, sources, and R3 warnings."""
    lines = [render("memory/catalog#conflict")]
    recs_by_partner: dict[str, list[ConflictRecord]] = {}
    for rec in group.records:
        if rec.partner_snapshot is not None:
            recs_by_partner.setdefault(rec.id_b, []).append(rec)
    for mid in group.member_ids:
        partner_recs = recs_by_partner.get(mid, ())
        rendered_warning = False
        seen_warn: set[tuple[str, bool, tuple[str, ...], str]] = set()
        for rec in partner_recs:
            snap = rec.partner_snapshot
            if snap is None:
                continue
            warn_key = (
                rec.status,
                rec.needs_recheck,
                rec.resolved_partner_ids,
                snap.rev,
            )
            if warn_key in seen_warn:
                continue
            if rec.status == "orphaned_synced_partner":
                lines.append(
                    _format_snapshot_partner(
                        snap,
                        tag="orphaned synced partner; deleted without redirect; re-verify",
                    )
                )
            elif rec.status == "partner_changed":
                lines.append(
                    _format_snapshot_partner(
                        snap,
                        tag="partner changed since conflict noted; preserved snapshot; re-verify",
                    )
                )
            elif rec.needs_recheck and rec.resolved_partner_ids:
                targets = ", ".join(rec.resolved_partner_ids)
                lines.append(
                    _format_snapshot_partner(
                        snap,
                        tag=f"redirected -> {targets}; recheck needed",
                    )
                )
            else:
                continue
            seen_warn.add(warn_key)
            rendered_warning = True

        live_item = items.get(mid)
        if live_item is not None:
            if rendered_warning:
                lines.append(
                    render(
                        "memory/catalog#current",
                        id=live_item.id,
                        date=live_item.as_of,
                        summary=live_item.summary,
                    )
                )
            else:
                line = format_catalog_line(
                    live_item.id,
                    live_item.as_of,
                    live_item.keywords,
                    live_item.summary,
                    is_buffer=live_item.is_buffer,
                    prefix="",
                )
                lines.append(
                    render(
                        "memory/catalog#nested",
                        line=line,
                        sources=_compact_sources(live_item.sources),
                    )
                )
        elif not rendered_warning:
            seen_revs: set[str] = set()
            for rec in partner_recs:
                snap = rec.partner_snapshot
                if snap is not None and snap.rev not in seen_revs:
                    seen_revs.add(snap.rev)
                    lines.append(
                        _format_snapshot_partner(
                            snap,
                            tag="synced pool unavailable; preserved snapshot; re-verify",
                        )
                    )
            if not seen_revs:
                lines.append(render("memory/catalog#unavailable", id=mid))
    return "\n".join(lines)


def serialize_conflict_group(
    group: ConflictGroupSpec, items: Mapping[str, SnapshotItem]
) -> dict[str, Any]:
    """Serialize a conflict group with pinned revisions for overflow persistence."""
    members = [
        {
            "id": it.id,
            "rev": it.rev,
            "as_of": it.as_of,
            "keywords": it.keywords,
            "summary": it.summary,
            "is_buffer": it.is_buffer,
            "sources": list(it.sources),
        }
        for mid in group.member_ids
        if (it := items.get(mid)) is not None
    ]
    records: list[dict[str, Any]] = []
    for rec in group.records:
        row: dict[str, Any] = {
            "id_a": rec.id_a,
            "id_b": rec.id_b,
            "rev_a": rec.rev_a,
            "rev_b": rec.rev_b,
            "status": rec.status,
            "needs_recheck": rec.needs_recheck,
            "resolved_partner_ids": list(rec.resolved_partner_ids),
        }
        if rec.partner_snapshot is not None:
            row["partner_snapshot"] = rec.partner_snapshot.to_dict()
        records.append(row)
    return {
        "canonical_id": group.canonical_id,
        "state_hash": group.state_hash,
        "member_ids": list(group.member_ids),
        "members": members,
        "records": records,
        "rendered": format_conflict_group(group, items),
    }


def serialize_overflow_item(item: SnapshotItem, grade: int) -> dict[str, Any]:
    """Serialize one overflowed standard item with pinned revision."""
    return {
        "id": item.id,
        "rev": item.rev,
        "as_of": item.as_of,
        "keywords": item.keywords,
        "summary": item.summary,
        "is_buffer": item.is_buffer,
        "grade": grade,
        "rendered": format_catalog_line(
            item.id, item.as_of, item.keywords, item.summary, is_buffer=item.is_buffer
        ),
    }
