"""v3 conflicts.json and permanent append-only redirects.tsv codecs and R3 reconciliation."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast, get_args

from agentkit.memory import Item, Pool, ValidationError
from agentkit.memory._ids import item_sort_key, pool_for_item_id, validate_item_id
from agentkit.memory._store import load_item, pool_items_dir
from agentkit.memory._types import _CatalogLineMixin
from agentkit.memory._yaml import (
    validate_as_of,
    validate_iso_date,
    validate_recorded_at,
)

ConflictStatus = Literal["open", "partner_changed", "orphaned_synced_partner"]
_VALID_CONFLICT_STATUSES: frozenset[str] = frozenset(get_args(ConflictStatus))


@dataclass(frozen=True, slots=True)
class PartnerSnapshot(_CatalogLineMixin):
    """Preserved snapshot of a `synced` item cited in a cross-pool `local` conflict."""

    id: str
    rev: str
    keywords: str
    summary: str
    as_of: str
    sources: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "rev": self.rev,
            "keywords": self.keywords,
            "summary": self.summary,
            "as_of": self.as_of,
            "sources": list(self.sources),
        }


@dataclass(frozen=True, slots=True)
class ConflictRecord:
    """One unresolved conflict pair in `<pool>/v3/conflicts.json`."""

    id_a: str
    id_b: str
    rev_a: str
    rev_b: str
    noted_at: str
    recheck_after: str | None = None
    status: ConflictStatus = "open"
    partner_snapshot: PartnerSnapshot | None = None
    needs_recheck: bool = False
    resolved_partner_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RedirectEntry:
    """One permanent append-only forwarding record in `<pool>/v3/redirects.tsv`."""

    old_id: str
    new_ids: tuple[str, ...]
    date: str


def canonical_conflict_pair(id_x: str, id_y: str) -> tuple[str, str]:
    """Return canonical `(id_a, id_b)`: cross-pool `(l-*, s-*)`, same-pool sorted."""
    validate_item_id(id_x)
    validate_item_id(id_y)
    if id_x == id_y:
        raise ValidationError(f"conflict pair cannot reference the same item: {id_x!r}")
    pool_x = pool_for_item_id(id_x)
    pool_y = pool_for_item_id(id_y)
    if pool_x is not pool_y:
        return (id_x, id_y) if pool_x is Pool.LOCAL else (id_y, id_x)
    return (id_x, id_y) if item_sort_key(id_x) < item_sort_key(id_y) else (id_y, id_x)


def partner_snapshot_from_item(item: Item) -> PartnerSnapshot:
    """Capture a `PartnerSnapshot` from a live `synced` Item."""
    return PartnerSnapshot(
        id=item.id,
        rev=item.revision.sha256,
        keywords=item.keywords,
        summary=item.summary,
        as_of=item.as_of,
        sources=item.sources,
    )


def _parse_partner_snapshot(raw: Any) -> PartnerSnapshot:
    if not isinstance(raw, dict):
        raise ValidationError("partner_snapshot must be a JSON object")
    item_id = raw.get("id")
    rev = raw.get("rev")
    keywords = raw.get("keywords")
    summary = raw.get("summary")
    as_of = raw.get("as_of")
    sources = raw.get("sources")
    if not isinstance(item_id, str):
        raise ValidationError("partner_snapshot.id must be a string")
    validate_item_id(item_id, pool=Pool.SYNCED)
    if not isinstance(rev, str) or len(rev) != 64:
        raise ValidationError("partner_snapshot.rev must be a 64-char hex sha256")
    if not isinstance(keywords, str) or not keywords.strip():
        raise ValidationError("partner_snapshot.keywords must be non-empty string")
    if not isinstance(summary, str) or not summary.strip():
        raise ValidationError("partner_snapshot.summary must be non-empty string")
    if not isinstance(as_of, str):
        raise ValidationError("partner_snapshot.as_of must be a string")
    validate_as_of(as_of)
    if (
        not isinstance(sources, list)
        or not sources
        or not all(isinstance(s, str) and s.strip() for s in sources)
    ):
        raise ValidationError(
            "partner_snapshot.sources must be a non-empty string list"
        )
    return PartnerSnapshot(
        id=item_id,
        rev=rev,
        keywords=keywords,
        summary=summary,
        as_of=as_of,
        sources=tuple(sources),
    )


def parse_conflicts_json(raw: str, *, pool: Pool) -> tuple[ConflictRecord, ...]:
    """Parse and validate `<pool>/v3/conflicts.json`."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"invalid conflicts.json: {exc}") from exc
    if not isinstance(data, list):
        raise ValidationError("conflicts.json must be a JSON array")
    records: list[ConflictRecord] = []
    seen_pairs: set[tuple[str, str]] = set()
    for idx, entry in enumerate(data):
        if not isinstance(entry, dict):
            raise ValidationError(f"conflicts.json[{idx}] must be an object")
        id_a = entry.get("id_a")
        id_b = entry.get("id_b")
        rev_a = entry.get("rev_a")
        rev_b = entry.get("rev_b")
        noted_at = entry.get("noted_at")
        recheck_after = entry.get("recheck_after")
        status_raw = entry.get("status", "open")
        if not isinstance(id_a, str) or not isinstance(id_b, str):
            raise ValidationError(f"conflicts.json[{idx}] missing string id_a/id_b")
        canon = canonical_conflict_pair(id_a, id_b)
        if (id_a, id_b) != canon:
            raise ValidationError(
                f"conflicts.json[{idx}] pair ({id_a}, {id_b}) not in canonical order {canon}"
            )
        pool_a, pool_b = pool_for_item_id(id_a), pool_for_item_id(id_b)
        if pool is Pool.SYNCED and (
            pool_a is not Pool.SYNCED or pool_b is not Pool.SYNCED
        ):
            raise ValidationError(
                f"synced conflicts.json cannot contain local/cross-pool pair ({id_a}, {id_b})"
            )
        if pool is Pool.LOCAL and pool_a is not Pool.LOCAL:
            raise ValidationError(
                f"local conflicts.json pair ({id_a}, {id_b}) must include a local item"
            )
        if canon in seen_pairs:
            raise ValidationError(f"duplicate conflict pair in conflicts.json: {canon}")
        seen_pairs.add(canon)
        if not isinstance(rev_a, str) or len(rev_a) != 64:
            raise ValidationError(f"conflicts.json[{idx}].rev_a must be 64-hex sha256")
        if not isinstance(rev_b, str) or len(rev_b) != 64:
            raise ValidationError(f"conflicts.json[{idx}].rev_b must be 64-hex sha256")
        if not isinstance(noted_at, str):
            raise ValidationError(f"conflicts.json[{idx}].noted_at must be a string")
        validate_recorded_at(noted_at)
        if recheck_after is not None:
            if not isinstance(recheck_after, str):
                raise ValidationError(
                    f"conflicts.json[{idx}].recheck_after must be string or null"
                )
            validate_recorded_at(recheck_after)
        if (
            not isinstance(status_raw, str)
            or status_raw not in _VALID_CONFLICT_STATUSES
        ):
            raise ValidationError(
                f"conflicts.json[{idx}] invalid status {status_raw!r}"
            )
        status_lit = cast(ConflictStatus, status_raw)
        raw_snap = entry.get("partner_snapshot")
        snapshot = _parse_partner_snapshot(raw_snap) if raw_snap is not None else None
        is_cross_pool = pool_a is Pool.LOCAL and pool_b is Pool.SYNCED
        if is_cross_pool:
            if snapshot is None:
                raise ValidationError(
                    f"cross-pool conflict ({id_a}, {id_b}) missing required partner_snapshot"
                )
            if snapshot.id != id_b or snapshot.rev != rev_b:
                raise ValidationError(
                    f"cross-pool partner_snapshot mismatch for ({id_a}, {id_b})"
                )
        elif snapshot is not None:
            raise ValidationError(
                f"same-pool conflict ({id_a}, {id_b}) must not include partner_snapshot"
            )
        records.append(
            ConflictRecord(
                id_a=id_a,
                id_b=id_b,
                rev_a=rev_a,
                rev_b=rev_b,
                noted_at=noted_at,
                recheck_after=recheck_after,
                status=status_lit,
                partner_snapshot=snapshot,
            )
        )
    return tuple(records)


def format_conflicts_json(records: Sequence[ConflictRecord]) -> str:
    """Serialize conflict records sorted deterministically by canonical `(id_a, id_b)`."""
    ordered = sorted(
        records, key=lambda r: (item_sort_key(r.id_a), item_sort_key(r.id_b))
    )
    payload: list[dict[str, Any]] = []
    for rec in ordered:
        obj: dict[str, Any] = {
            "id_a": rec.id_a,
            "id_b": rec.id_b,
            "rev_a": rec.rev_a,
            "rev_b": rec.rev_b,
            "noted_at": rec.noted_at,
            "recheck_after": rec.recheck_after,
            "status": rec.status,
        }
        if rec.partner_snapshot is not None:
            obj["partner_snapshot"] = rec.partner_snapshot.to_dict()
        payload.append(obj)
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def parse_redirects_text(raw: str, *, pool: Pool) -> tuple[RedirectEntry, ...]:
    """Parse append-only `<pool>/v3/redirects.tsv` (`<old_id>\\t<new_ids>\\t<YYYY-MM-DD>`)."""
    entries: list[RedirectEntry] = []
    seen_old: set[str] = set()
    for line_no, raw_line in enumerate(raw.splitlines(), start=1):
        if not raw_line.strip():
            continue
        parts = raw_line.split("\t")
        if len(parts) != 3:
            raise ValidationError(
                f"redirects.tsv line {line_no}: expected 3 tab-separated columns"
            )
        old_id, raw_targets, raw_date = (p.strip() for p in parts)
        validate_item_id(old_id, pool=pool)
        if old_id in seen_old:
            raise ValidationError(
                f"redirects.tsv line {line_no}: duplicate redirect source {old_id!r}"
            )
        seen_old.add(old_id)
        targets = tuple(
            validate_item_id(t.strip(), pool=pool)
            for t in raw_targets.split(",")
            if t.strip()
        )
        if not targets or old_id in targets:
            raise ValidationError(
                f"redirects.tsv line {line_no}: invalid redirect targets for {old_id!r}"
            )
        validate_iso_date(raw_date, field="redirect date")
        entries.append(RedirectEntry(old_id=old_id, new_ids=targets, date=raw_date))
    return tuple(entries)


def format_redirects(entries: Sequence[RedirectEntry]) -> str:
    """Serialize permanent append-only redirects TSV preserving insertion order."""
    if not entries:
        return ""
    return (
        "\n".join(f"{e.old_id}\t{','.join(e.new_ids)}\t{e.date}" for e in entries)
        + "\n"
    )


def resolve_redirect(
    item_id: str, redirects: Mapping[str, RedirectEntry]
) -> tuple[str, ...]:
    """Follow transitive redirect chains with cycle detection; returns `()` if unredirected."""
    if item_id not in redirects:
        return ()
    terminals: list[str] = []
    seen_terminals: set[str] = set()

    def _walk(cur: str, path: set[str]) -> None:
        entry = redirects.get(cur)
        if entry is None:
            if cur not in seen_terminals:
                seen_terminals.add(cur)
                terminals.append(cur)
            return
        for nxt in entry.new_ids:
            if nxt in path:
                raise ValidationError(f"redirect cycle detected involving {nxt!r}")
            _walk(nxt, path | {nxt})

    _walk(item_id, {item_id})
    return tuple(terminals)


def reconcile_cross_pool_conflict(
    rec: ConflictRecord,
    *,
    synced_root: Path | None,
    synced_item_ids: set[str],
    synced_redirects: Mapping[str, RedirectEntry],
) -> ConflictRecord:
    """Reconcile a cross-pool `local` conflict against live `synced` state per R3."""
    if pool_for_item_id(rec.id_b) is not Pool.SYNCED or synced_root is None:
        return rec
    if rec.id_b in synced_item_ids:
        item_path = pool_items_dir(synced_root, Pool.SYNCED) / f"{rec.id_b}.md"
        try:
            live_item = load_item(item_path, pool=Pool.SYNCED)
        except ValidationError:
            return replace(rec, status="partner_changed", needs_recheck=True)
        if live_item.revision.sha256 == rec.rev_b:
            return replace(
                rec,
                status="open",
                needs_recheck=False,
                resolved_partner_ids=(rec.id_b,),
            )
        return replace(
            rec,
            status="partner_changed",
            needs_recheck=True,
            resolved_partner_ids=(rec.id_b,),
        )
    try:
        targets = resolve_redirect(rec.id_b, synced_redirects)
    except ValidationError:
        targets = ()
    surviving = tuple(t for t in targets if t in synced_item_ids)
    if surviving:
        return replace(
            rec, status="open", needs_recheck=True, resolved_partner_ids=surviving
        )
    return replace(
        rec,
        status="orphaned_synced_partner",
        needs_recheck=True,
        resolved_partner_ids=(),
    )
