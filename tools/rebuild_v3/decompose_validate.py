"""Batch decomposition validation and global cross-reference rewriting for Slice 6."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from agentkit.memory import (
    MAX_BODY_CHARS,
    MAX_KEYWORDS_CHARS,
    MAX_SUMMARY_CHARS,
    Pool,
)
from agentkit.memory._extract_validate import _validate_draft_text_fields
from agentkit.memory._locks import atomic_write_bytes
from agentkit.memory._store import format_item, load_pool_items, pool_tmp_dir
from tools.rebuild_v3 import LegacyItem
from tools.rebuild_v3.v2_reader import LEGACY_ID_REF_RE, extract_legacy_id_refs

DispositionAction = Literal["migrated", "split", "dropped"]


@dataclass(frozen=True, slots=True)
class ParsedAtom:
    """Validated v3 atom draft emitted from one legacy item."""

    keywords: str
    summary: str
    body: str
    channels: tuple[str, ...]
    raw_sources: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ParsedDisposition:
    """Validated per-legacy-ID disposition returned by one decomposition batch."""

    legacy_id: str
    action: DispositionAction
    drop_reason: str
    atoms: tuple[ParsedAtom, ...]


def validate_batch_response(
    parsed: Any,
    batch: Sequence[LegacyItem],
    allowed_slugs: frozenset[str],
) -> tuple[list[ParsedDisposition], list[str]]:
    """Validate one model batch response against hard v3 caps, channels, and pool purity."""
    errors: list[str] = []
    if not isinstance(parsed, Mapping) or not isinstance(
        parsed.get("dispositions"), list
    ):
        return [], ["response must be a JSON object containing a 'dispositions' list"]

    by_id = {item.id: item for item in batch}
    seen: set[str] = set()
    out: list[ParsedDisposition] = []

    for idx, raw_disp in enumerate(parsed["dispositions"]):
        if not isinstance(raw_disp, Mapping):
            errors.append(f"dispositions[{idx}] must be an object")
            continue
        lid = raw_disp.get("legacy_id")
        if not isinstance(lid, str) or lid not in by_id:
            errors.append(f"dispositions[{idx}] has unknown legacy_id {lid!r}")
            continue
        if lid in seen:
            errors.append(f"duplicate disposition for {lid}")
            continue
        seen.add(lid)
        legacy = by_id[lid]
        action = raw_disp.get("action")
        if action not in {"migrated", "split", "dropped"}:
            errors.append(f"{lid}: invalid action {action!r}")
            continue
        drop_reason = raw_disp.get("drop_reason", "")
        if not isinstance(drop_reason, str):
            errors.append(f"{lid}: drop_reason must be a string")
            continue
        raw_atoms = raw_disp.get("atoms", [])
        if not isinstance(raw_atoms, list):
            errors.append(f"{lid}: atoms must be a list")
            continue

        if action == "dropped":
            if not drop_reason.strip():
                errors.append(f"{lid}: dropped item requires non-empty drop_reason")
                continue
            if raw_atoms:
                errors.append(f"{lid}: dropped item must not emit atoms")
                continue
            out.append(
                ParsedDisposition(
                    legacy_id=lid,
                    action="dropped",
                    drop_reason=drop_reason.strip(),
                    atoms=(),
                )
            )
            continue

        if not raw_atoms:
            errors.append(f"{lid}: action={action!r} must emit at least one atom")
            continue

        parsed_atoms: list[ParsedAtom] = []
        for aidx, raw_atom in enumerate(raw_atoms):
            if not isinstance(raw_atom, Mapping):
                errors.append(f"{lid} atom[{aidx}] must be an object")
                continue
            raw_chs = raw_atom.get("channels")
            raw_srcs = raw_atom.get("sources", [])
            text_fields, text_err = _validate_draft_text_fields(
                raw_atom.get("keywords"),
                raw_atom.get("summary"),
                raw_atom.get("body"),
                pool=legacy.pool,
            )
            if text_fields is None:
                errors.append(f"{lid} atom[{aidx}]: {text_err}")
                continue
            clean_kw, clean_summ, clean_body = text_fields
            if (
                not isinstance(raw_chs, list)
                or not (1 <= len(raw_chs) <= 2)
                or not all(isinstance(c, str) and c in allowed_slugs for c in raw_chs)
            ):
                errors.append(
                    f"{lid} atom[{aidx}]: channels must list 1..2 approved taxonomy slugs"
                )
                continue
            dedup_chs = tuple(dict.fromkeys(raw_chs))
            if not isinstance(raw_srcs, list) or not all(
                isinstance(s, str) for s in raw_srcs
            ):
                errors.append(f"{lid} atom[{aidx}]: sources must be a list of strings")
                continue
            allowed_srcs = {s.strip() for s in legacy.sources}
            clean_srcs = tuple(s.strip() for s in raw_srcs if s.strip())
            foreign_srcs = [s for s in clean_srcs if s not in allowed_srcs]
            if foreign_srcs:
                errors.append(
                    f"{lid} atom[{aidx}]: sources must come from legacy item sources "
                    f"(unexpected: {', '.join(foreign_srcs[:3])})"
                )
                continue
            if legacy.pool is Pool.SYNCED:
                _, legacy_l = extract_legacy_id_refs(
                    f"{clean_kw}\n{clean_summ}\n{clean_body}"
                )
                if legacy_l:
                    errors.append(
                        f"{lid} atom[{aidx}]: synced atom cannot reference local IDs"
                    )
                    continue
            parsed_atoms.append(
                ParsedAtom(
                    keywords=clean_kw,
                    summary=clean_summ,
                    body=clean_body,
                    channels=dedup_chs,
                    raw_sources=clean_srcs,
                )
            )
        norm_action: DispositionAction = (
            "split" if len(parsed_atoms) > 1 else "migrated"
        )
        out.append(
            ParsedDisposition(
                legacy_id=lid,
                action=norm_action,
                drop_reason="",
                atoms=tuple(parsed_atoms),
            )
        )

    missing_ids = [item.id for item in batch if item.id not in seen]
    if missing_ids:
        errors.append(f"missing dispositions for legacy IDs: {', '.join(missing_ids)}")
    return out, errors


def _rewrite_field_refs(
    text: str,
    *,
    item_id: str,
    field_name: str,
    max_len: int,
    old_to_new: Mapping[str, Sequence[str]],
    dangling: list[str],
    overflowed: list[str],
) -> tuple[str, int]:
    rewrites = 0

    def _sub(match: re.Match[str]) -> str:
        nonlocal rewrites
        old_id = match.group(1)
        if old_id not in old_to_new:
            return old_id
        mapped = list(old_to_new[old_id])
        if not mapped:
            dangling.append(f"{item_id} -> {old_id} (dropped)")
            return old_id
        rewrites += 1
        return ", ".join(mapped)

    updated = LEGACY_ID_REF_RE.sub(_sub, text)
    if len(updated) > max_len:
        overflowed.append(f"{item_id}:{field_name}")
        return text, 0
    return updated, rewrites


def rewrite_cross_references(
    *,
    staging_synced: Path | None,
    staging_local: Path | None,
    old_to_new: Mapping[str, Sequence[str]],
) -> tuple[int, tuple[str, ...], tuple[str, ...]]:
    """Rewrite legacy `s-NNN`/`l-NNN` cross-references in staged v3 items via `old_to_new`."""
    rewritten_count = 0
    dangling: list[str] = []
    overflowed: list[str] = []

    for pool, root in ((Pool.SYNCED, staging_synced), (Pool.LOCAL, staging_local)):
        if root is None:
            continue
        tmp_dir = pool_tmp_dir(root, pool)
        for item in load_pool_items(root, pool):
            new_kw, rw_kw = _rewrite_field_refs(
                item.keywords,
                item_id=item.id,
                field_name="keywords",
                max_len=MAX_KEYWORDS_CHARS,
                old_to_new=old_to_new,
                dangling=dangling,
                overflowed=overflowed,
            )
            new_summ, rw_summ = _rewrite_field_refs(
                item.summary,
                item_id=item.id,
                field_name="summary",
                max_len=MAX_SUMMARY_CHARS,
                old_to_new=old_to_new,
                dangling=dangling,
                overflowed=overflowed,
            )
            new_body, rw_body = _rewrite_field_refs(
                item.body,
                item_id=item.id,
                field_name="body",
                max_len=MAX_BODY_CHARS,
                old_to_new=old_to_new,
                dangling=dangling,
                overflowed=overflowed,
            )
            delta = rw_kw + rw_summ + rw_body
            if delta > 0:
                rewritten_count += delta
                rendered = format_item(
                    item.id,
                    new_kw,
                    new_summ,
                    item.sources,
                    new_body,
                    as_of=item.as_of,
                    recorded_at=item.recorded_at,
                )
                atomic_write_bytes(
                    item.path, rendered.encode("utf-8"), tmp_dir=tmp_dir, mode=0o644
                )

    return rewritten_count, tuple(sorted(set(dangling))), tuple(sorted(set(overflowed)))


__all__ = [
    "ParsedAtom",
    "ParsedDisposition",
    "rewrite_cross_references",
    "validate_batch_response",
]
