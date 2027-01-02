"""Locked selector snapshots and conflict-group graph/rendering (R3, H7)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from agentkit._markdown import render
from agentkit.memory import Pool, StoreLayout, ValidationError
from agentkit.memory._conflicts import ConflictRecord, PartnerSnapshot, resolve_redirect
from agentkit.memory._ids import item_sort_key, pool_for_item_id
from agentkit.memory._journal import read_locked_pools
from agentkit.memory._routing import RoutingSnapshot, _load_routing_unlocked
from agentkit.memory._selector_format import BULLET, format_catalog_line
from agentkit.memory._store import load_item, pool_items_dir, resolve_target_pools
from agentkit.memory._types import _CatalogLineMixin


@dataclass(frozen=True, slots=True)
class SnapshotItem(_CatalogLineMixin):
    """Pinned read-only item metadata captured under `LOCK_SH`."""

    id: str
    pool: Pool
    keywords: str
    summary: str
    body: str
    as_of: str
    sources: tuple[str, ...]
    rev: str
    is_buffer: bool

    @property
    def line_hash(self) -> str:
        raw = f"{self.id}|{self.as_of}|{self.keywords}|{self.summary}|{self.rev}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def format_item_line(item: SnapshotItem) -> str:
    """Render the catalog line of a pinned item."""
    return format_catalog_line(
        item.id,
        item.as_of,
        item.keywords,
        item.summary,
        is_buffer=item.is_buffer,
    )


def format_note(item: SnapshotItem, *, prefix: str = BULLET) -> str:
    """Render a pinned item with its full body, as the check and the session see it.

    `MAX_BODY_CHARS` bounds the body of every item that loads.
    """
    return render(
        "memory/selector#note",
        prefix=prefix,
        id=item.id,
        date=item.as_of,
        summary=item.summary,
        body=item.body.strip(),
    )


@dataclass(frozen=True, slots=True)
class SelectorSnapshot:
    """Consistent routing view plus pinned item metadata for selector/replay planning."""

    routing: RoutingSnapshot
    items: Mapping[str, SnapshotItem]


@dataclass(frozen=True, slots=True)
class ConflictGroupSpec:
    """Connected component of unresolved conflict records."""

    canonical_id: str
    records: tuple[ConflictRecord, ...]
    member_ids: tuple[str, ...]
    state_hash: str


def _load_snapshot_items_unlocked(
    routing: RoutingSnapshot,
    target_ids: set[str],
) -> dict[str, SnapshotItem]:
    buf_set = set(routing.buffer_ids)
    loaded: dict[str, SnapshotItem] = {}
    items_dirs: dict[Pool, Path] = {}
    for item_id in sorted(target_ids, key=item_sort_key):
        pool = pool_for_item_id(item_id)
        pr = routing.pools.get(pool)
        if pr is None:
            continue
        items_dir = items_dirs.get(pool)
        if items_dir is None:
            items_dir = pool_items_dir(pr.root, pool)
            items_dirs[pool] = items_dir
        path = items_dir / f"{item_id}.md"
        try:
            item = load_item(path, pool=pool)
        except ValidationError:
            continue
        loaded[item.id] = SnapshotItem(
            id=item.id,
            pool=pool,
            keywords=item.keywords,
            summary=item.summary,
            body=item.body,
            as_of=item.as_of,
            sources=item.sources,
            rev=item.revision.sha256,
            is_buffer=(item.id in buf_set),
        )
    return loaded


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
    routing = _load_routing_unlocked(
        layout, target_pools, skip_uninitialized=(len(target_pools) > 1)
    )
    wanted = select_wanted(routing)
    wanted.update(*map(_record_node_ids, routing.conflicts))
    items = _load_snapshot_items_unlocked(routing, wanted)
    return SelectorSnapshot(routing=routing, items=items)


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


def load_selector_snapshot(layout: StoreLayout, *, state_dir: Path) -> SelectorSnapshot:
    """Load routing plus the pinned Wave 0 items under one `LOCK_SH(synced -> local)`."""

    def _select(routing: RoutingSnapshot) -> set[str]:
        wanted = set(routing.buffer_ids)
        for ch in routing.channels.values():
            if ch.scan == "always":
                wanted.update(ch.all_members)
        return wanted

    return _load_snapshot_locked(layout, state_dir=state_dir, select_wanted=_select)


def extend_selector_snapshot(
    snapshot: SelectorSnapshot,
    layout: StoreLayout,
    *,
    state_dir: Path,
    channel_slugs: Sequence[str] = (),
) -> SelectorSnapshot:
    """Reload routing and all retained, Wave 1, and conflict items under one `LOCK_SH`."""

    def _select(routing: RoutingSnapshot) -> set[str]:
        wanted: set[str] = set(_resolve_target_ids(routing, tuple(snapshot.items)))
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
        parent[_find(b)] = _find(a)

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
    """Render the members of a conflict group with dates, bodies, sources, and R3 warnings."""
    lines = [render("memory/catalog#conflict")]
    recs_by_partner: dict[str, list[tuple[ConflictRecord, PartnerSnapshot]]] = {}
    for rec in group.records:
        if rec.partner_snapshot is not None:
            recs_by_partner.setdefault(rec.id_b, []).append((rec, rec.partner_snapshot))
    for mid in group.member_ids:
        partner_recs = recs_by_partner.get(mid, ())
        warnings: dict[str, None] = {}
        for rec, snap in partner_recs:
            if rec.status == "orphaned_synced_partner":
                tag = "orphaned synced partner; deleted without redirect; re-verify"
            elif rec.status == "partner_changed":
                tag = "partner changed since conflict noted; preserved snapshot; re-verify"
            elif rec.needs_recheck and rec.resolved_partner_ids:
                targets = ", ".join(rec.resolved_partner_ids)
                tag = f"redirected -> {targets}; recheck needed"
            else:
                continue
            warnings[_format_snapshot_partner(snap, tag=tag)] = None
        lines.extend(warnings)

        live_item = items.get(mid)
        if live_item is not None:
            template = "memory/catalog#current" if warnings else "memory/catalog#nested"
            lines.append(
                render(
                    template,
                    line=format_note(live_item, prefix=""),
                    sources=_compact_sources(live_item.sources),
                )
            )
        elif partner_recs and not warnings:
            tag = "synced pool unavailable; preserved snapshot; re-verify"
            lines.extend(
                dict.fromkeys(
                    _format_snapshot_partner(snap, tag=tag) for _, snap in partner_recs
                )
            )
        elif not warnings:
            lines.append(render("memory/catalog#unavailable", id=mid))
    return "\n".join(lines)
