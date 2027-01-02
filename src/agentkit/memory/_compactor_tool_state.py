"""Compactor tool context, source verification receipts, and tool telemetry folding."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agentkit._markdown import render
from agentkit.memory import AgentKitMemoryError, Item, Pool
from agentkit.memory._compactor_context import (
    RunAccumulator,
    record_compactor_notes,
)
from agentkit.memory._ids import pool_for_item_id, validate_item_id
from agentkit.memory._journal import read_locked_pools
from agentkit.memory._locks import atomic_write_json, iter_jsonl
from agentkit.memory._pool_server import received_sources
from agentkit.memory._routing import resolve_pool_redirect
from agentkit.memory._runners import _scrub_secret_text
from agentkit.memory._session import _ItemMissingError, show_source
from agentkit.memory._source import ResolvedSource, load_receipts
from agentkit.memory._store import item_rel_path, verify_v3_store


@dataclass(slots=True)
class ToolTelemetrySummary:
    """What the tool calls of one Compactor run did, apart from the counts."""

    is_applied: bool = False
    channels_deleted: set[str] = field(default_factory=set)
    patrol_channel_rev: str | None = None
    error: tuple[str, str] | None = None


@dataclass(frozen=True, slots=True)
class CompactorToolContext:
    """Serializable configuration for one pool-isolated Compactor tool session."""

    pool: str
    pool_root: str
    synced_root: str | None
    state_dir: str
    host_tag: str
    transcript_roots: list[str]
    repo_root: str | None
    receipt_log: str
    telemetry_log: str
    drawer_soft_min: int
    drawer_soft_max: int
    now_epoch: float
    commit_message: str
    initial_seen_revs: dict[str, str] = field(default_factory=dict)
    initial_seen_synced_revs: dict[str, str] = field(default_factory=dict)
    patrol_channel: str | None = None

    def write_private(self, path: Path) -> None:
        atomic_write_json(path, asdict(self))

    @classmethod
    def load(cls, path: Path) -> CompactorToolContext:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data)


def item_to_dict(
    item: Item,
    *,
    channels: Sequence[str] = (),
    read_only: bool = False,
) -> dict[str, Any]:
    """Serialize one `Item` into a structured tool payload."""
    out: dict[str, Any] = {
        "id": item.id,
        "pool": item.pool.value,
        "channels": list(channels),
        "as_of": item.as_of,
        "keywords": item.keywords,
        "summary": item.summary,
        "sources": list(item.sources),
        "body": item.body,
    }
    if read_only:
        out["read_only"] = True
    return out


def _all_live_synced_redirect_targets(
    synced: Path, state_dir: Path, item_id: str
) -> tuple[str, ...]:
    try:
        with read_locked_pools(state_dir, synced=True):
            verify_v3_store(synced, Pool.SYNCED)
            targets, live_targets = resolve_pool_redirect(synced, Pool.SYNCED, item_id)
    except (AgentKitMemoryError, OSError):
        return ()
    if targets and len(live_targets) == len(targets):
        return live_targets
    return ()


def verify_requested_sources(
    targets: Sequence[str],
    *,
    pool: Pool,
    synced: Path | None,
    local: Path | None,
    transcript_roots: Sequence[Path],
    repo_root: Path | None,
    receipt_log: Path,
    state_dir: Path,
    verified_synced_revs: dict[str, str] | None = None,
    max_items: int = 30,
) -> tuple[str, int]:
    """Resolve requested item sources via `show_source()`, issuing receipts for verified hits."""
    lines: list[str] = []
    unverified_count = 0
    processed_count = 0
    resolved_synced_targets: set[str] = set()

    def _show(local_root: Path | None, item_id: str) -> tuple[ResolvedSource, ...]:
        return show_source(
            synced,
            local_root,
            item_id,
            transcript_roots=transcript_roots,
            repo_root=repo_root,
            receipt_log=receipt_log,
            state_dir=state_dir,
        )

    def _record_results(
        item_id: str,
        results: tuple[ResolvedSource, ...],
        *,
        is_live_synced: bool,
        is_blocked: bool = False,
    ) -> None:
        nonlocal unverified_count
        if any(r.verified for r in results):
            if is_live_synced and verified_synced_revs is not None:
                for receipt in reversed(load_receipts(receipt_log)):
                    if receipt.item_id == item_id:
                        verified_synced_revs.setdefault(
                            item_rel_path(item_id), receipt.item_rev
                        )
                        break
            lines.extend(
                (
                    render(
                        "memory/wake#verified",
                        id=item_id,
                        ref=r.ref,
                        excerpt=_scrub_secret_text(r.excerpt),
                    )
                    if r.verified
                    else render(
                        "memory/wake#unchecked", id=item_id, ref=r.ref, reason=r.reason
                    )
                )
                for r in results
            )
            return
        unverified_count += 1
        is_lost = {r.reason for r in results} == {"source_not_in_store"}
        if is_blocked:
            lines.append(render("memory/wake#blocked", id=item_id))
        elif is_lost and {r.ref for r in results} <= received_sources(
            state_dir, item_id
        ):
            lines.append(render("memory/wake#not_in_store", id=item_id))
        else:
            reasons = ", ".join(r.reason or "unverified" for r in results) or "none"
            lines.append(render("memory/wake#unverified", id=item_id, error=reasons))

    for tid in dict.fromkeys(target.strip() for target in targets):
        if tid in resolved_synced_targets:
            continue
        if processed_count >= max_items:
            lines.append(
                render(
                    "memory/wake#unverified",
                    id=tid,
                    error=f"verification limit ({max_items}) reached; verify in a follow-up call",
                )
            )
            unverified_count += 1
            continue
        is_live_synced = False
        try:
            item_pool = pool_for_item_id(validate_item_id(tid))
            is_blocked = pool is Pool.SYNCED and item_pool is Pool.LOCAL
            if is_blocked:
                results: tuple[ResolvedSource, ...] = ()
            elif pool is Pool.LOCAL and item_pool is Pool.SYNCED and synced is not None:
                try:
                    results = _show(None, tid)
                    is_live_synced = True
                except _ItemMissingError:
                    live_targets = _all_live_synced_redirect_targets(
                        synced, state_dir, tid
                    )
                    if live_targets:
                        lines.append(
                            render(
                                "memory/wake#redirected",
                                id=tid,
                                targets=", ".join(live_targets),
                            )
                        )
                        unseen = [
                            t for t in live_targets if t not in resolved_synced_targets
                        ]
                        budget = max(0, max_items - processed_count)
                        for target_id in unseen[:budget]:
                            resolved_synced_targets.add(target_id)
                            processed_count += 1
                            try:
                                target_results = _show(None, target_id)
                            except AgentKitMemoryError as exc:
                                lines.append(
                                    render(
                                        "memory/wake#unverified",
                                        id=target_id,
                                        error=exc,
                                    )
                                )
                                unverified_count += 1
                                continue
                            _record_results(
                                target_id, target_results, is_live_synced=True
                            )
                        overflow = unseen[budget:]
                        if overflow:
                            lines.append(
                                render(
                                    "memory/wake#unverified",
                                    id=tid,
                                    error=(
                                        f"redirect expanded past {max_items} IDs; "
                                        f"verify directly: {', '.join(overflow)}"
                                    ),
                                )
                            )
                            unverified_count += 1
                        continue
                    results = _show(local, tid)
            else:
                results = _show(local if pool is Pool.LOCAL else None, tid)
        except AgentKitMemoryError as exc:
            lines.append(render("memory/wake#unverified", id=tid, error=exc))
            unverified_count += 1
            processed_count += 1
            continue
        if is_live_synced:
            resolved_synced_targets.add(tid)
        processed_count += 1
        _record_results(
            tid, results, is_live_synced=is_live_synced, is_blocked=is_blocked
        )
    return "\n".join(lines), unverified_count


def fold_telemetry_events(
    telemetry_log: Path, acc: RunAccumulator, *, secrets: Sequence[str] = ()
) -> ToolTelemetrySummary:
    """Add all tool telemetry records in `telemetry_log` to `acc`."""
    summary = ToolTelemetrySummary()
    for event in iter_jsonl(telemetry_log):
        for note in event.pop("notes", ()):
            record_compactor_notes(acc, note, secrets=secrets)
        acc.add(event)
        if event["kind"] == "apply_error":
            message = _scrub_secret_text(event["error_message"], secrets)
            summary.error = (event["error_kind"], message)
        elif event["kind"] == "apply":
            summary.is_applied = True
            summary.error = None
            summary.channels_deleted.update(event["channels_deleted"])
            summary.patrol_channel_rev = event["patrol_channel_rev"]
    return summary
