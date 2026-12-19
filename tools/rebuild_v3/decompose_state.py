"""Checkpointed decomposition state, crash recovery, and staged pool helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentkit.memory import Pool, ValidationError
from agentkit.memory._locks import atomic_write_bytes, atomic_write_json
from agentkit.memory._routing import ChannelScan, format_channel, load_channel
from agentkit.memory._store import (
    init_v3_pool,
    pool_channels_dir,
    pool_items_dir,
    pool_tmp_dir,
)
from tools.rebuild_v3 import ChannelTaxonomy, LegacyItem, read_json_dict


def _write_channel_file(
    ch_path: Path,
    *,
    slug: str,
    label: str,
    scan: ChannelScan,
    checked: str,
    members: Sequence[str],
    pool: Pool,
    tmp_dir: Path,
) -> None:
    content = format_channel(slug, label, scan, checked, members, pool=pool)
    atomic_write_bytes(ch_path, content.encode("utf-8"), tmp_dir=tmp_dir, mode=0o644)


def taxonomy_digest(taxonomy: ChannelTaxonomy) -> str:
    """Compute a stable SHA-256 digest of channel slugs, labels, and scan modes."""
    canonical = [
        [ch.slug, ch.label, ch.scan]
        for ch in sorted(taxonomy.channels, key=lambda c: c.slug)
    ]
    return hashlib.sha256(
        json.dumps(canonical, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def init_staging_pools(
    staging_synced: Path | None,
    staging_local: Path | None,
    taxonomy: ChannelTaxonomy,
    checked_date: str,
) -> None:
    """Initialize staged v3 pools and empty taxonomy channel files."""
    global_ch = taxonomy.by_slug()["global"]
    for pool, root in ((Pool.SYNCED, staging_synced), (Pool.LOCAL, staging_local)):
        if root is None:
            continue
        init_v3_pool(
            root,
            pool,
            global_label=global_ch.label,
            checked_date=checked_date,
        )
        ch_dir = pool_channels_dir(root, pool)
        tmp_dir = pool_tmp_dir(root, pool)
        for ch in taxonomy.channels:
            ch_path = ch_dir / f"{ch.slug}.md"
            if not ch_path.exists():
                _write_channel_file(
                    ch_path,
                    slug=ch.slug,
                    label=ch.label,
                    scan=ch.scan,
                    checked=checked_date,
                    members=(),
                    pool=pool,
                    tmp_dir=tmp_dir,
                )


def load_checkpoint(path: Path, *, require_exists: bool = False) -> dict[str, Any]:
    """Load `decompose-checkpoint.json` or initialize a blank checkpoint structure."""
    if not path.exists():
        if require_exists:
            raise ValidationError(f"decompose checkpoint missing: {path}")
        return {
            "version": 1,
            "taxonomy_sha256": "",
            "legacy_hashes": {},
            "in_flight_batch": None,
            "dispositions": {},
            "refs_rewritten": False,
            "refs_rewritten_count": 0,
            "dangling_refs": [],
            "ref_overflow_items": [],
        }
    data = read_json_dict(path, label="decompose checkpoint")
    if not isinstance(data.get("dispositions"), dict):
        raise ValidationError(f"corrupt decompose checkpoint: {path}")
    return data


def recover_in_flight_batch(
    ckpt: dict[str, Any],
    ckpt_path: Path,
    pool_roots: Mapping[Pool, Path | None],
) -> None:
    """Roll back partially emitted files/channel links from an interrupted batch."""
    in_flight = ckpt.get("in_flight_batch")
    if not isinstance(in_flight, dict):
        return
    raw_items = in_flight.get("items")
    if isinstance(raw_items, dict):
        for pool in (Pool.SYNCED, Pool.LOCAL):
            root = pool_roots.get(pool)
            ids = raw_items.get(pool.value)
            if root is None or not isinstance(ids, list):
                continue
            orphan_ids = {i for i in ids if isinstance(i, str) and i}
            if not orphan_ids:
                continue
            items_dir = pool_items_dir(root, pool)
            for oid in orphan_ids:
                target = items_dir / f"{oid}.md"
                if target.exists() and not target.is_symlink():
                    target.unlink(missing_ok=True)
            ch_dir = pool_channels_dir(root, pool)
            tmp_dir = pool_tmp_dir(root, pool)
            for ch_path in sorted(ch_dir.glob("*.md")):
                if ch_path.is_symlink():
                    continue
                existing = load_channel(ch_path, pool=pool)
                kept = [m for m in existing.members if m not in orphan_ids]
                if len(kept) != len(existing.members):
                    _write_channel_file(
                        ch_path,
                        slug=existing.slug,
                        label=existing.label,
                        scan=existing.scan,
                        checked=existing.checked,
                        members=kept,
                        pool=pool,
                        tmp_dir=tmp_dir,
                    )
    ckpt["in_flight_batch"] = None
    atomic_write_json(ckpt_path, ckpt)


def validate_resume_state(
    *,
    ckpt: dict[str, Any],
    items: Sequence[LegacyItem],
    taxonomy_sha: str,
    dispositions: Mapping[str, Mapping[str, Any]],
    pool_roots: Mapping[Pool, Path | None],
) -> None:
    """Verify taxonomy, legacy item hashes, and staged item files match the checkpoint."""
    if not dispositions:
        return
    saved_tax = ckpt.get("taxonomy_sha256")
    if saved_tax and saved_tax != taxonomy_sha:
        raise ValidationError(
            "taxonomy changed since decompose checkpoint was created; "
            "start a clean rebuild in a fresh work_dir and staging dir"
        )
    saved_hashes = ckpt.get("legacy_hashes")
    hashes_map = saved_hashes if isinstance(saved_hashes, dict) else {}
    for item in items:
        disp = dispositions.get(item.id)
        if disp is None:
            continue
        recorded_sha = hashes_map.get(item.id)
        if recorded_sha is not None and recorded_sha != item.sha256:
            raise ValidationError(
                f"legacy item {item.id} content changed since checkpoint; "
                "start a clean rebuild in a fresh work_dir and staging dir"
            )
        target_root = pool_roots.get(item.pool)
        assert target_root is not None
        items_dir = pool_items_dir(target_root, item.pool)
        raw_ids = disp.get("new_ids", ())
        new_ids = raw_ids if isinstance(raw_ids, list) else ()
        for nid in new_ids:
            if not (items_dir / f"{nid}.md").is_file():
                raise ValidationError(
                    f"staged item {nid} for completed legacy {item.id} is missing "
                    "from staging; start a clean rebuild in a fresh work_dir"
                )


def update_channel_members(
    pool_root: Path,
    pool: Pool,
    additions_by_slug: Mapping[str, list[str]],
) -> None:
    """Atomically append minted item IDs into staged channel member lists."""
    ch_dir = pool_channels_dir(pool_root, pool)
    tmp_dir = pool_tmp_dir(pool_root, pool)
    for slug, new_ids in additions_by_slug.items():
        if not new_ids:
            continue
        ch_path = ch_dir / f"{slug}.md"
        existing = load_channel(ch_path, pool=pool)
        _write_channel_file(
            ch_path,
            slug=existing.slug,
            label=existing.label,
            scan=existing.scan,
            checked=existing.checked,
            members=(*existing.members, *new_ids),
            pool=pool,
            tmp_dir=tmp_dir,
        )
