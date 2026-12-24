"""High-level v3 store write operations built on `publish()`: `append_item` and `repair_routing`."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit.memory import (
    CONFLICTS_FILENAME,
    V3_DIRNAME,
    Pool,
    StoreLayout,
    ValidationError,
)
from agentkit.memory._conflicts import (
    ConflictRecord,
    canonical_conflict_pair,
    format_conflicts_json,
    parse_conflicts_json,
    parse_redirects_text,
    partner_snapshot_from_item,
    resolve_redirect,
)
from agentkit.memory._ids import (
    item_sort_key,
    mint_item_id,
    pool_for_item_id,
    validate_channel_slug,
    validate_item_id,
)
from agentkit.memory._journal import read_locked_pools
from agentkit.memory._locks import ensure_real_state_dir, read_regular_bytes
from agentkit.memory._publish import (
    FileOp,
    PublishRequest,
    PublishResult,
    publish,
)
from agentkit.memory._routing import (
    ChannelScan,
    _read_optional_utf8,
    channel_sort_key,
    format_channel,
    parse_channel_text,
)
from agentkit.memory._store import (
    DEFAULT_GLOBAL_LABEL,
    channel_rel_path,
    format_item,
    item_rel_path,
    load_item,
    pool_channels_dir,
    pool_conflicts_path,
    pool_items_dir,
    pool_redirects_path,
    resolve_target_pools,
    verify_v3_store,
)
from agentkit.memory._yaml import (
    parse_frontmatter_fields,
    split_frontmatter,
    utc_now_rfc3339,
)


@dataclass(frozen=True, slots=True)
class RepairOutcome:
    """Outcome of `repair_routing()` (`agentkit memory lint --repair-routing`)."""

    repaired_files: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def _resolve_revises_targets(
    target_id: str,
    *,
    pool: Pool,
    pool_root: Path,
    synced_root: Path | None,
) -> list[tuple[str, str, Any | None]]:
    target_pool = pool_for_item_id(target_id)
    if pool is Pool.SYNCED and target_pool is Pool.LOCAL:
        raise ValidationError(f"H5 synced item cannot revise local item: {target_id!r}")
    t_root = pool_root if target_pool is pool else synced_root
    if t_root is None:
        raise ValidationError(
            f"cannot resolve cross-pool revises target {target_id!r}: synced_root not provided"
        )
    items_dir = pool_items_dir(t_root, target_pool)

    def _load_target(rid: str) -> tuple[str, str, Any | None] | None:
        item_path = items_dir / f"{rid}.md"
        if not item_path.is_file() or item_path.is_symlink():
            return None
        target_item = load_item(item_path, pool=target_pool)
        snap = (
            partner_snapshot_from_item(target_item) if target_pool is not pool else None
        )
        return (rid, target_item.revision.sha256, snap)

    direct = _load_target(target_id)
    if direct is not None:
        return [direct]

    redir_text = _read_optional_utf8(
        pool_redirects_path(t_root, target_pool),
        f"{target_pool.value} redirects.tsv",
    )
    redirects = (
        {e.old_id: e for e in parse_redirects_text(redir_text, pool=target_pool)}
        if redir_text is not None
        else {}
    )
    try:
        targets = resolve_redirect(target_id, redirects)
    except ValidationError:
        targets = ()
    resolved = [loaded for rid in targets if (loaded := _load_target(rid)) is not None]
    if not resolved:
        raise ValidationError(f"revises target not found: {target_id!r}")
    return resolved


def append_item(
    pool_root: Path,
    pool: Pool,
    *,
    state_dir: Path,
    host_tag: str = "",
    item_id: str | None = None,
    keywords: str,
    summary: str,
    sources: Sequence[str],
    body: str,
    as_of: str = "unknown",
    recorded_at: str | None = None,
    revises: Sequence[str] = (),
    synced_root: Path | None = None,
    allow_legacy_sources: bool = False,
    auto_commit: bool = True,
    auto_push: bool = False,
) -> tuple[str, PublishResult]:
    """Append an item (+ conflicts.json edges per R2/R3) under `item_id` or a newly minted ID."""
    real_state = ensure_real_state_dir(state_dir)
    revises_clean = tuple(dict.fromkeys(validate_item_id(r) for r in revises))
    cross_pool = pool is Pool.LOCAL and any(
        pool_for_item_id(r) is Pool.SYNCED for r in revises_clean
    )
    if cross_pool and synced_root is None:
        raise ValidationError(
            "synced_root is required when local item revises a synced item"
        )

    existing_ids: set[str] = set()
    read_deps: dict[str, str | None] = {}
    synced_read_deps: dict[str, str | None] = {}
    resolved_targets: list[tuple[str, str, Any | None]] = []

    with read_locked_pools(
        real_state,
        synced=(pool is Pool.SYNCED or cross_pool),
        local=(pool is Pool.LOCAL),
    ):
        verify_v3_store(pool_root, pool)
        items_dir = pool_items_dir(pool_root, pool)
        if items_dir.is_dir():
            for entry in items_dir.iterdir():
                if entry.suffix == ".md" and not entry.is_symlink() and entry.is_file():
                    existing_ids.add(entry.stem)

        existing_conflicts: list[ConflictRecord] = []
        if revises_clean:
            conflicts_rel = f"{V3_DIRNAME}/{CONFLICTS_FILENAME}"
            c_text = _read_optional_utf8(
                pool_conflicts_path(pool_root, pool), f"{pool.value} conflicts.json"
            )
            if c_text is not None:
                read_deps[conflicts_rel] = hashlib.sha256(
                    c_text.encode("utf-8")
                ).hexdigest()
                existing_conflicts = list(parse_conflicts_json(c_text, pool=pool))
            else:
                read_deps[conflicts_rel] = None

        seen_resolved: set[str] = set()
        for target_id in revises_clean:
            for rid, rev_sha, snap in _resolve_revises_targets(
                target_id, pool=pool, pool_root=pool_root, synced_root=synced_root
            ):
                if rid in seen_resolved:
                    continue
                seen_resolved.add(rid)
                resolved_targets.append((rid, rev_sha, snap))
                if pool_for_item_id(rid) is pool:
                    read_deps[item_rel_path(rid)] = rev_sha
                else:
                    synced_read_deps[item_rel_path(rid)] = rev_sha

    new_id = (
        validate_item_id(item_id, pool=pool)
        if item_id is not None
        else mint_item_id(
            pool, host_tag=host_tag, state_dir=real_state, existing_ids=existing_ids
        )
    )
    stamped_at = utc_now_rfc3339() if recorded_at is None else recorded_at
    item_bytes = format_item(
        new_id,
        keywords,
        summary,
        sources,
        body,
        as_of=as_of,
        recorded_at=stamped_at,
    ).encode("utf-8")
    new_rev = hashlib.sha256(item_bytes).hexdigest()

    ops: list[FileOp] = [
        FileOp(rel_path=item_rel_path(new_id), content=item_bytes, create_only=True)
    ]
    if resolved_targets:
        seen_pairs = {(c.id_a, c.id_b) for c in existing_conflicts}
        for rid, target_rev, snap in resolved_targets:
            id_a, id_b = canonical_conflict_pair(new_id, rid)
            if (id_a, id_b) in seen_pairs:
                continue
            seen_pairs.add((id_a, id_b))
            rev_a, rev_b = (
                (new_rev, target_rev) if id_a == new_id else (target_rev, new_rev)
            )
            existing_conflicts.append(
                ConflictRecord(
                    id_a=id_a,
                    id_b=id_b,
                    rev_a=rev_a,
                    rev_b=rev_b,
                    noted_at=stamped_at,
                    recheck_after=None,
                    status="open",
                    partner_snapshot=snap,
                )
            )
        ops.append(
            FileOp(
                rel_path=f"{V3_DIRNAME}/{CONFLICTS_FILENAME}",
                content=format_conflicts_json(existing_conflicts).encode("utf-8"),
            )
        )

    res = publish(
        PublishRequest(
            pool=pool,
            pool_root=pool_root,
            state_dir=real_state,
            ops=tuple(ops),
            read_deps=read_deps,
            synced_read_deps=synced_read_deps,
            synced_root=synced_root if pool is Pool.LOCAL else None,
            commit_message=f"agentkit-memory: append {new_id}",
            allow_legacy_sources=allow_legacy_sources,
            auto_commit=auto_commit,
            auto_push=auto_push,
        )
    )
    return new_id, res


def _plan_routing_repairs_with_deps(
    pool_root: Path, pool: Pool
) -> tuple[list[tuple[str, bytes]], dict[str, str | None]]:
    items_dir = pool_items_dir(pool_root, pool)
    live_ids: set[str] = set()
    if items_dir.is_dir():
        with os.scandir(items_dir) as it:
            for entry in it:
                if (
                    entry.name.endswith(".md")
                    and not entry.is_symlink()
                    and entry.is_file(follow_symlinks=False)
                ):
                    try:
                        live_ids.add(validate_item_id(entry.name[:-3], pool=pool))
                    except ValidationError:
                        continue

    channels_dir = pool_channels_dir(pool_root, pool)
    global_path = channels_dir / "global.md"
    global_exists = global_path.exists() or global_path.is_symlink()
    parsed_channels: dict[str, tuple[str, ChannelScan, str, list[str]]] = {}
    original_bytes: dict[str, bytes] = {}
    removed_dangling: set[str] = set()
    if channels_dir.is_dir():
        for entry in sorted(channels_dir.iterdir(), key=lambda p: p.name):
            if entry.is_symlink() or not entry.is_file() or entry.suffix != ".md":
                continue
            slug = entry.stem
            try:
                validate_channel_slug(slug)
            except ValidationError:
                continue
            raw = read_regular_bytes(entry)
            if raw is None:
                continue
            rel = channel_rel_path(slug)
            original_bytes[rel] = raw
            text = raw.decode("utf-8", errors="replace")
            try:
                ch = parse_channel_text(text, pool=pool, expected_slug=slug)
                members = [m for m in ch.members if m in live_ids]
                removed_dangling.update(m for m in ch.members if m not in live_ids)
                parsed_channels[slug] = (ch.label, ch.scan, ch.checked, members)
            except ValidationError:
                try:
                    fm_text, body_raw = split_frontmatter(text)
                    fields = parse_frontmatter_fields(
                        fm_text,
                        allowed_keys=frozenset({"channel", "label", "scan", "checked"}),
                    )
                    lbl = str(fields["label"])
                    scn: ChannelScan = (
                        "always"
                        if slug == "global" or fields["scan"] == "always"
                        else "matched"
                    )
                    chk = str(fields["checked"])
                    members = []
                    for line in body_raw.splitlines():
                        token = line.strip()
                        if not token:
                            continue
                        if token in live_ids:
                            members.append(token)
                        else:
                            try:
                                removed_dangling.add(validate_item_id(token, pool=pool))
                            except ValidationError:
                                pass
                    format_channel(slug, lbl, scn, chk, (), pool=pool)
                    parsed_channels[slug] = (lbl, scn, chk, members)
                except (ValidationError, KeyError, ValueError):
                    continue

    if "global" not in parsed_channels:
        if global_exists:
            raise ValidationError(
                f"{pool.value} channels/global.md exists with unparseable frontmatter; "
                "fix it manually before repairing routing"
            )
        parsed_channels["global"] = (DEFAULT_GLOBAL_LABEL, "always", "1970-01-01", [])

    item_to_slugs: dict[str, list[str]] = {}
    ordered_slugs = sorted(parsed_channels, key=channel_sort_key)
    for slug in ordered_slugs:
        lbl, scn, chk, members = parsed_channels[slug]
        kept: list[str] = []
        for mid in sorted(set(members), key=item_sort_key):
            assigned = item_to_slugs.setdefault(mid, [])
            if len(assigned) < 2:
                assigned.append(slug)
                kept.append(mid)
        parsed_channels[slug] = (lbl, scn, chk, kept)

    updates: list[tuple[str, bytes]] = []
    for slug in sorted(parsed_channels):
        lbl, scn, chk, members = parsed_channels[slug]
        rendered = format_channel(slug, lbl, scn, chk, members, pool=pool).encode(
            "utf-8"
        )
        rel = channel_rel_path(slug)
        if original_bytes.get(rel) != rendered:
            updates.append((rel, rendered))

    read_deps: dict[str, str | None] = {
        rel: hashlib.sha256(raw).hexdigest() for rel, raw in original_bytes.items()
    }
    for rel, _ in updates:
        read_deps.setdefault(rel, None)
    for missing_id in sorted(removed_dangling, key=item_sort_key):
        read_deps[item_rel_path(missing_id)] = None
    return updates, read_deps


def repair_routing(
    synced: Path | None,
    local: Path | None,
    *,
    state_dir: Path,
    pools: Sequence[Pool] = (),
    auto_commit: bool = True,
) -> RepairOutcome:
    """Repair dangling/duplicate/excess channel pointers via transactional `publish()`."""
    layout = StoreLayout(synced=synced, local=local)
    target_pools = resolve_target_pools(layout, pools)
    repaired: list[str] = []
    warnings: list[str] = []
    for pool in target_pools:
        root = layout.pool_root(pool)
        assert root is not None
        with read_locked_pools(
            state_dir,
            synced=(pool is Pool.SYNCED),
            local=(pool is Pool.LOCAL),
        ):
            verify_v3_store(root, pool)
            updates, read_deps = _plan_routing_repairs_with_deps(root, pool)
        if not updates:
            continue
        ops = tuple(FileOp(rel_path=rel, content=data) for rel, data in updates)
        res = publish(
            PublishRequest(
                pool=pool,
                pool_root=root,
                state_dir=state_dir,
                ops=ops,
                read_deps=read_deps,
                synced_root=layout.synced if pool is Pool.LOCAL else None,
                commit_message=f"agentkit-memory: repair {pool.value} channel routing",
                allow_legacy_sources=True,
                auto_commit=auto_commit,
            )
        )
        repaired.extend(f"{pool.value}/{p}" for p in res.changed_paths)
        warnings.extend(res.warnings)
    return RepairOutcome(repaired_files=tuple(repaired), warnings=tuple(warnings))
