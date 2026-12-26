"""Deterministic lossless-coexistence merge over `synced/v3/` snapshots."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from pathlib import Path

from agentkit.memory import (
    CONFLICTS_FILENAME,
    ITEMS_DIRNAME,
    REDIRECTS_FILENAME,
    V3_DIRNAME,
    Pool,
    RevisionMarker,
)
from agentkit.memory._conflicts import (
    ConflictRecord,
    canonical_conflict_pair,
    format_conflicts_json,
    parse_conflicts_json,
    parse_redirects_text,
    resolve_redirect,
)
from agentkit.memory._ids import item_sort_key
from agentkit.memory._locks import sha256_bytes
from agentkit.memory._store import format_item, item_rel_path, parse_item_text
from agentkit.memory._yaml import utc_now_rfc3339

_ITEM_PREFIX = f"{V3_DIRNAME}/{ITEMS_DIRNAME}/"
_CONFLICTS_REL = f"{V3_DIRNAME}/{CONFLICTS_FILENAME}"
_REDIRECTS_REL = f"{V3_DIRNAME}/{REDIRECTS_FILENAME}"


@dataclass(frozen=True, slots=True)
class StructuralMergeResult:
    """Output of deterministic merge over `v3/` file snapshots."""

    merged_files: Mapping[str, bytes]
    forked_items: tuple[tuple[str, str], ...] = ()


def _fork_item_bytes(raw: bytes, *, orig_id: str, new_id: str) -> bytes:
    item = parse_item_text(
        raw.decode("utf-8"),
        pool=Pool.SYNCED,
        expected_id=orig_id,
        path=Path(item_rel_path(orig_id)),
        revision=RevisionMarker(sha256=sha256_bytes(raw) or ""),
    )
    return format_item(
        new_id,
        item.keywords,
        item.summary,
        item.sources,
        item.body,
        as_of=item.as_of,
        recorded_at=item.recorded_at,
    ).encode("utf-8")


def _parse_conflicts(
    files: Mapping[str, bytes],
) -> dict[tuple[str, str], ConflictRecord]:
    raw = files.get(_CONFLICTS_REL, b"").decode("utf-8")
    records = parse_conflicts_json(raw, pool=Pool.SYNCED) if raw.strip() else ()
    return {(rec.id_a, rec.id_b): rec for rec in records}


def merge_v3_snapshots(
    base_files: Mapping[str, bytes],
    ours_files: Mapping[str, bytes],
    theirs_files: Mapping[str, bytes],
    *,
    mint_id: Callable[[AbstractSet[str]], str],
) -> StructuralMergeResult:
    """Keep `theirs` as structural truth; carry over local cards, edits and new conflicts."""
    merged: dict[str, bytes] = dict(theirs_files)
    redirects = parse_redirects_text(
        theirs_files.get(_REDIRECTS_REL, b"").decode("utf-8"), pool=Pool.SYNCED
    )
    theirs_redirects = {e.old_id: e for e in redirects}
    conflicts = _parse_conflicts(theirs_files)
    theirs_conflict_ids = {iid for pair in conflicts for iid in pair}
    used_ids: set[str] = {
        Path(r).stem
        for snap in (base_files, ours_files, theirs_files)
        for r in snap
        if r.startswith(_ITEM_PREFIX) and r.endswith(".md")
    } | set(theirs_redirects)
    ours_item_rels = sorted(
        (r for r in ours_files if r.startswith(_ITEM_PREFIX) and r.endswith(".md")),
        key=lambda r: item_sort_key(Path(r).stem),
    )

    forked: dict[str, str] = {}
    for rel in ours_item_rels:
        b, o, t = base_files.get(rel), ours_files[rel], theirs_files.get(rel)
        if o == b or o == t:
            continue
        orig_id = Path(rel).stem
        if (
            (t == b or t is None)
            and orig_id not in theirs_redirects
            and orig_id not in theirs_conflict_ids
        ):
            merged[rel] = o
            continue
        new_id = mint_id(used_ids)
        used_ids.add(new_id)
        fork_bytes = _fork_item_bytes(o, orig_id=orig_id, new_id=new_id)
        merged[item_rel_path(new_id)] = fork_bytes
        forked[orig_id] = new_id

    def _live(item_id: str) -> list[str]:
        targets = resolve_redirect(item_id, theirs_redirects) or (item_id,)
        return [t for t in targets if item_rel_path(t) in merged]

    links = [
        (old, new, ConflictRecord(old, new, "", "", noted_at=utc_now_rfc3339()))
        for old, new in forked.items()
    ]
    base_conflicts = _parse_conflicts(base_files)
    for pair, rec in _parse_conflicts(ours_files).items():
        if pair not in base_conflicts:
            id_x, id_y = (forked.get(iid, iid) for iid in pair)
            links.append((id_x, id_y, rec))
    for id_x, id_y, rec in links:
        noted = {
            iid: rev
            for iid, rev in ((rec.id_a, rec.rev_a), (rec.id_b, rec.rev_b))
            if rev
            and merged.get(item_rel_path(iid)) == ours_files.get(item_rel_path(iid))
        }
        live_x, live_y = _live(id_x), _live(id_y)
        if live_x == live_y:
            continue  # The remote merged these two cards into the same cards.
        for x, y in itertools.product(live_x, live_y):
            if x == y or (pair := canonical_conflict_pair(x, y)) in conflicts:
                continue
            rev_a, rev_b = (
                noted.get(iid) or sha256_bytes(merged[item_rel_path(iid)]) or ""
                for iid in pair
            )
            conflicts[pair] = replace(
                rec, id_a=pair[0], id_b=pair[1], rev_a=rev_a, rev_b=rev_b
            )
            merged[_CONFLICTS_REL] = format_conflicts_json(
                [*conflicts.values()]
            ).encode()
    return StructuralMergeResult(
        merged_files=merged, forked_items=tuple(forked.items())
    )
