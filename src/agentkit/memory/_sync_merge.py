"""Deterministic lossless-coexistence merge over `synced/v3/` snapshots."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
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
    RedirectEntry,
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


def _fork_item_bytes(raw: bytes, *, orig_id: str, new_id: str, pool: Pool) -> bytes:
    item = parse_item_text(
        raw.decode("utf-8"),
        pool=pool,
        expected_id=orig_id,
        path=Path(item_rel_path(orig_id)),
        revision=RevisionMarker(
            mtime_ns=0, size=len(raw), sha256=sha256_bytes(raw) or ""
        ),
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


def _parse_redirects(raw: bytes | None, pool: Pool) -> dict[str, RedirectEntry]:
    if raw is None or not raw.strip():
        return {}
    return {e.old_id: e for e in parse_redirects_text(raw.decode("utf-8"), pool=pool)}


def _parse_conflicts(raw: bytes | None, pool: Pool) -> tuple[ConflictRecord, ...]:
    if raw is None or not raw.strip():
        return ()
    return parse_conflicts_json(raw.decode("utf-8"), pool=pool)


def merge_v3_snapshots(
    base_files: Mapping[str, bytes],
    ours_files: Mapping[str, bytes],
    theirs_files: Mapping[str, bytes],
    *,
    pool: Pool = Pool.SYNCED,
    mint_id: Callable[[AbstractSet[str]], str],
) -> StructuralMergeResult:
    """Keep `theirs` as structural truth and carry over local item additions/edits losslessly."""
    merged: dict[str, bytes] = dict(theirs_files)
    theirs_redirects = _parse_redirects(theirs_files.get(_REDIRECTS_REL), pool)
    theirs_conflicts = _parse_conflicts(theirs_files.get(_CONFLICTS_REL), pool)
    theirs_conflict_ids = {
        iid for rec in theirs_conflicts for iid in (rec.id_a, rec.id_b)
    }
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

    forked: list[tuple[str, str]] = []
    fork_conflicts: list[ConflictRecord] = []
    stamp = utc_now_rfc3339()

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
        fork_bytes = _fork_item_bytes(o, orig_id=orig_id, new_id=new_id, pool=pool)
        merged[item_rel_path(new_id)] = fork_bytes
        forked.append((orig_id, new_id))
        partner_ids = (
            (orig_id,)
            if t is not None
            else tuple(
                tid
                for tid in resolve_redirect(orig_id, theirs_redirects)
                if item_rel_path(tid) in theirs_files
            )
        )
        rev_new = sha256_bytes(fork_bytes) or ""
        for partner_id in partner_ids:
            rev_partner = sha256_bytes(theirs_files[item_rel_path(partner_id)]) or ""
            id_a, id_b = canonical_conflict_pair(partner_id, new_id)
            rev_a, rev_b = (
                (rev_partner, rev_new) if id_a == partner_id else (rev_new, rev_partner)
            )
            fork_conflicts.append(
                ConflictRecord(
                    id_a=id_a,
                    id_b=id_b,
                    rev_a=rev_a,
                    rev_b=rev_b,
                    noted_at=stamp,
                )
            )

    if fork_conflicts:
        by_pair = {(r.id_a, r.id_b): r for r in theirs_conflicts}
        for rec in fork_conflicts:
            by_pair[(rec.id_a, rec.id_b)] = rec
        merged[_CONFLICTS_REL] = format_conflicts_json(list(by_pair.values())).encode(
            "utf-8"
        )

    return StructuralMergeResult(merged_files=merged, forked_items=tuple(forked))


__all__ = [
    "StructuralMergeResult",
    "merge_v3_snapshots",
]
