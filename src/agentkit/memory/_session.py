"""v3 catalog listing, item reads with conflict/redirect info, and source show."""

from __future__ import annotations

import datetime
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from agentkit.memory import (
    ITEM_ID_RE,
    CatalogEntry,
    CatalogSnapshot,
    Item,
    Pool,
    StoreLayout,
    ValidationError,
)
from agentkit.memory._conflicts import (
    ConflictRecord,
    parse_conflicts_json,
)
from agentkit.memory._ids import item_sort_key, pool_for_item_id
from agentkit.memory._journal import read_locked_pools
from agentkit.memory._locks import read_regular_bytes
from agentkit.memory._routing import _load_routing_unlocked, resolve_pool_redirect
from agentkit.memory._session_state import (
    _TELEMETRY_FILENAME,
    _append_jsonl,
    _locked_session,
    _scan_pool_safe,
    _validate_session_id,
    default_state_dir,
)
from agentkit.memory._source import (
    RECEIPT_LOG_ENV_VAR,
    ResolvedSource,
    append_receipt,
    resolve_source,
)
from agentkit.memory._store import (
    load_item,
    pool_conflicts_path,
    pool_items_dir,
    pool_store_toml_path,
    resolve_target_pools,
    validate_pool_roots,
    verify_v3_store,
)


class _ItemMissingError(ValidationError):
    """Raised when an item file is missing or redirected."""


@dataclass(frozen=True, slots=True)
class ReadResult:
    """Detailed outcome of `read_item_detail()`, covering live items and redirects."""

    id: str
    pool: Pool
    item: Item | None = None
    state: str = "buffer"
    channels: tuple[str, ...] = ()
    conflicts: tuple[ConflictRecord, ...] = ()
    redirected_to: tuple[str, ...] = ()


def list_catalog(
    layout: StoreLayout,
    *,
    pools: Sequence[Pool] = (),
    state_dir: Path | None = None,
) -> CatalogSnapshot:
    """List valid v3 `(id, pool, keywords, summary, as_of)` entries across pools."""
    pools_to_scan = resolve_target_pools(layout, pools)

    effective_state = state_dir if state_dir is not None else default_state_dir()
    with read_locked_pools(
        effective_state,
        synced=(Pool.SYNCED in pools_to_scan),
        local=(Pool.LOCAL in pools_to_scan),
    ):
        entries: list[CatalogEntry] = []
        warnings: list[str] = []
        scanned_any = False
        for pool in pools_to_scan:
            root = layout.pool_root(pool)
            assert root is not None
            if (
                not pools
                and len(pools_to_scan) > 1
                and not pool_store_toml_path(root, pool).exists()
            ):
                continue
            verify_v3_store(root, pool)
            directory = pool_items_dir(root, pool)
            scanned_any = True
            valid, pool_warnings = _scan_pool_safe(directory, pool)
            entries.extend(valid[k] for k in sorted(valid, key=item_sort_key))
            warnings.extend(pool_warnings)

        if not scanned_any:
            raise ValidationError("no initialized v3 memory pools found")
        entries.sort(key=lambda e: item_sort_key(e.id))
        return CatalogSnapshot(entries=tuple(entries), warnings=tuple(warnings))


def read_item_detail(
    synced: Path | None,
    local: Path | None,
    item_id: str,
    *,
    session: str | None = None,
    state_dir: Path | None = None,
    log_telemetry: bool = True,
) -> ReadResult:
    """Read a v3 item with routing state, conflict notices, and redirect reporting."""
    pool = pool_for_item_id(item_id)
    layout = validate_pool_roots(synced, local)
    if session is not None:
        _validate_session_id(session)
    root = layout.pool_root(pool)
    if root is None:
        raise _ItemMissingError(
            f"{pool.value} pool is not configured for item {item_id}"
        )

    effective_state = state_dir if state_dir is not None else default_state_dir()
    need_synced = layout.synced is not None
    need_local = layout.local is not None

    channels: tuple[str, ...] = ()
    with read_locked_pools(effective_state, synced=need_synced, local=need_local):
        verify_v3_store(root, pool)
        items_dir = pool_items_dir(root, pool)
        path = items_dir / f"{item_id}.md"
        if not (path.exists() or path.is_symlink()):
            try:
                targets, live_targets = resolve_pool_redirect(root, pool, item_id)
            except ValidationError as exc:
                raise _ItemMissingError(str(exc)) from exc
            if live_targets:
                return ReadResult(
                    id=item_id,
                    pool=pool,
                    state="redirected",
                    redirected_to=live_targets,
                )
            if targets:
                raise _ItemMissingError(
                    f"item {item_id} redirected to deleted target(s): "
                    f"{', '.join(targets)}"
                )
            raise _ItemMissingError(f"item not found: {item_id}")
        item = load_item(path, pool=pool)

        matched_conflicts: list[ConflictRecord] = []
        try:
            own_routing = _load_routing_unlocked(layout, (pool,))
            channels = own_routing.item_channels.get(item.id, ())
            matched_conflicts.extend(
                c
                for c in own_routing.conflicts
                if c.id_a == item.id
                or c.id_b == item.id
                or item.id in c.resolved_partner_ids
            )
        except ValidationError:
            pass
        if pool is Pool.SYNCED and layout.local is not None:
            try:
                local_routing = _load_routing_unlocked(layout, (Pool.LOCAL,))
                matched_conflicts.extend(
                    c
                    for c in local_routing.conflicts
                    if c.id_b == item.id or item.id in c.resolved_partner_ids
                )
            except (ValidationError, OSError):
                pass
        conflicts = tuple(matched_conflicts)

    state_label = "buffer" if not channels else f"channels: {', '.join(channels)}"
    if state_dir is not None:
        if log_telemetry:
            record = {
                "ts": datetime.datetime.now(datetime.UTC).isoformat(),
                "session": session or "",
                "pool": pool.value,
                "id": item.id,
            }
            _append_jsonl(state_dir, _TELEMETRY_FILENAME, record)
        if session is not None:
            with _locked_session(state_dir, session) as state:
                state.read_seq += 1
                state.read[item.id] = {
                    "sha256": item.revision.sha256,
                    "read_seq": state.read_seq,
                }

    return ReadResult(
        id=item.id,
        pool=pool,
        item=item,
        state=state_label,
        channels=channels,
        conflicts=conflicts,
    )


def read_item(
    synced: Path | None,
    local: Path | None,
    item_id: str,
    *,
    session: str | None = None,
    state_dir: Path | None = None,
    log_telemetry: bool = True,
) -> Item:
    """Read one atomic v3 item by ID, logging telemetry and revision state."""
    detail = read_item_detail(
        synced,
        local,
        item_id,
        session=session,
        state_dir=state_dir,
        log_telemetry=log_telemetry,
    )
    if detail.item is None:
        raise _ItemMissingError(
            f"item {item_id} redirected to {', '.join(detail.redirected_to)}"
        )
    return detail.item


def _find_partner_cards(
    local: Path | None, item_id: str, *, state_dir: Path
) -> list[tuple[str, str, tuple[str, ...]]]:
    """Return the `(id, rev, sources)` that local conflicts keep of a missing synced card."""
    if local is None or pool_for_item_id(item_id) is not Pool.SYNCED:
        return []
    with read_locked_pools(state_dir, local=True):
        path = pool_conflicts_path(local, Pool.LOCAL)
        raw = read_regular_bytes(path) if path.exists() else None
    if raw is None:
        return []
    snaps = [
        rec.partner_snapshot
        for rec in parse_conflicts_json(raw.decode("utf-8"), pool=Pool.LOCAL)
        if rec.id_b == item_id and rec.partner_snapshot is not None
    ]
    return list(dict.fromkeys((snap.id, snap.rev, snap.sources) for snap in snaps))


def _show_source_with_live_rev(
    synced: Path | None,
    local: Path | None,
    target: str,
    *,
    transcript_roots: Sequence[Path] = (),
    repo_root: Path | None = None,
    t3_base_dir: Path | None = None,
    receipt_log: Path | None = None,
    state_dir: Path | None = None,
) -> tuple[tuple[ResolvedSource, ...], str | None]:
    receipts = receipt_log or (
        Path(raw) if (raw := os.environ.get(RECEIPT_LOG_ENV_VAR, "").strip()) else None
    )

    def resolve(source: str) -> ResolvedSource:
        return resolve_source(
            source,
            transcript_roots=transcript_roots,
            repo_root=repo_root,
            t3_base_dir=t3_base_dir,
        )

    item_id = target.strip()
    if not ITEM_ID_RE.match(item_id):
        return (resolve(target),), None
    live_rev: str | None = None
    try:
        item = read_item(
            synced, local, item_id, state_dir=state_dir, log_telemetry=False
        )
        live_rev = item.revision.sha256
        cards = [(item.id, item.revision.sha256, item.sources)]
    except _ItemMissingError:
        cards = _find_partner_cards(
            local, item_id, state_dir=state_dir or default_state_dir()
        )
        if not cards:
            raise
    results: list[ResolvedSource] = []
    for card_id, rev, sources in cards:
        for source in sources:
            found = resolve(source)
            if found.verified and receipts is not None:
                append_receipt(
                    receipts,
                    item_id=card_id,
                    item_rev=rev,
                    allowed_sources=sources,
                    resolved=found,
                )
            results.append(found)
    return tuple(results), live_rev


def show_source(
    synced: Path | None,
    local: Path | None,
    target: str,
    *,
    transcript_roots: Sequence[Path] = (),
    repo_root: Path | None = None,
    t3_base_dir: Path | None = None,
    receipt_log: Path | None = None,
    state_dir: Path | None = None,
) -> tuple[ResolvedSource, ...]:
    """Resolve an item's anchored sources (issuing Compactor receipts when configured) or one locator."""
    results, _ = _show_source_with_live_rev(
        synced,
        local,
        target,
        transcript_roots=transcript_roots,
        repo_root=repo_root,
        t3_base_dir=t3_base_dir,
        receipt_log=receipt_log,
        state_dir=state_dir,
    )
    return results
