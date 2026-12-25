"""Compactor tool context, source verification receipts, and tool telemetry folding."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agentkit._markdown import render
from agentkit.memory import AgentKitMemoryError, Item, Pool, ValidationError
from agentkit.memory._compactor_context import (
    RunAccumulator,
    record_compactor_notes,
    record_plan_telemetry,
)
from agentkit.memory._compactor_plan import CompiledCompactorPlan
from agentkit.memory._ids import pool_for_item_id, validate_item_id
from agentkit.memory._locks import ensure_safe_dir, file_lock, read_regular_bytes
from agentkit.memory._pool_server import should_delete_missing_source
from agentkit.memory._runners import _scrub_secret_text
from agentkit.memory._session import show_source


@dataclass(slots=True)
class ToolTelemetrySummary:
    """Folded outcomes from all tool invocations during one Compactor run."""

    completed_apply: bool = False
    channels_deleted: list[str] = field(default_factory=list)
    patrol_channel_rev: str | None = None
    last_apply_error_kind: str | None = None
    last_apply_error_message: str = ""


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
    patrol_channel: str | None = None

    def write_private(self, path: Path) -> None:
        ensure_safe_dir(path.parent)
        raw = json.dumps(asdict(self), ensure_ascii=False).encode("utf-8")
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_TRUNC
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        fd = os.open(path, flags, 0o600)
        try:
            os.fchmod(fd, 0o600)
            os.write(fd, raw)
            os.fsync(fd)
        finally:
            os.close(fd)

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
        "recorded_at": item.recorded_at,
        "keywords": item.keywords,
        "summary": item.summary,
        "sources": list(item.sources),
        "body": item.body,
    }
    if read_only:
        out["read_only"] = True
    return out


def verify_requested_sources(
    targets: Sequence[Any],
    *,
    pool: Pool,
    synced: Path | None,
    local: Path | None,
    transcript_roots: Sequence[Path],
    repo_root: Path | None,
    receipt_log: Path,
    state_dir: Path,
) -> tuple[str, int]:
    """Resolve requested item sources via `show_source()`, issuing receipts for verified hits."""
    lines: list[str] = []
    unverified_count = 0
    seen: set[str] = set()
    src_local = local if pool is Pool.LOCAL else None
    for raw in targets:
        if not isinstance(raw, str) or not raw.strip():
            continue
        tid = raw.strip()
        if tid in seen:
            continue
        seen.add(tid)
        try:
            tid = validate_item_id(tid)
        except ValidationError as exc:
            lines.append(render("memory/wake#unverified", id=tid, error=exc))
            unverified_count += 1
            continue
        if pool is Pool.SYNCED and pool_for_item_id(tid) is Pool.LOCAL:
            lines.append(render("memory/wake#blocked", id=tid))
            unverified_count += 1
            continue
        try:
            results = show_source(
                synced,
                src_local,
                tid,
                transcript_roots=transcript_roots,
                repo_root=repo_root,
                receipt_log=receipt_log,
                state_dir=state_dir,
            )
        except AgentKitMemoryError as exc:
            lines.append(render("memory/wake#unverified", id=tid, error=exc))
            unverified_count += 1
            continue
        if not any(r.verified for r in results):
            is_lost = {r.reason for r in results} == {"source_not_in_store"}
            refs = {r.ref for r in results}
            if should_delete_missing_source(
                state_dir, tid, all_not_in_store=is_lost, refs=refs
            ):
                lines.append(render("memory/wake#not_in_store", id=tid))
            else:
                reasons = ", ".join(r.reason or "unverified" for r in results) or "none"
                lines.append(render("memory/wake#unverified", id=tid, error=reasons))
            unverified_count += 1
            continue
        for r in results:
            if r.verified:
                lines.append(
                    render(
                        "memory/wake#verified",
                        id=tid,
                        ref=r.ref,
                        excerpt=_scrub_secret_text(r.excerpt),
                    )
                )
            else:
                lines.append(
                    render("memory/wake#unchecked", id=tid, ref=r.ref, reason=r.reason)
                )
    return "\n".join(lines), unverified_count


def append_telemetry_event(path: Path, event: Mapping[str, Any]) -> None:
    """Append one JSONL tool telemetry record atomically with private `0600` permissions."""
    ensure_safe_dir(path.parent)
    line = (json.dumps(dict(event), ensure_ascii=False) + "\n").encode("utf-8")
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_APPEND
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    with file_lock(path.with_suffix(path.suffix + ".lock")):
        fd = os.open(path, flags, 0o600)
        try:
            os.write(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)


def record_apply_telemetry_event(
    telemetry_log: Path,
    plan: CompiledCompactorPlan,
    *,
    initial_items: Mapping[str, Any],
    initial_buffer: set[str],
    state_dir: Path,
    pool: Pool,
    changed_paths: Sequence[str],
    deleted_paths: Sequence[str],
    notes: object,
    warnings: Sequence[str],
    patrol_channel_rev: str | None = None,
) -> dict[str, Any]:
    """Fold one committed plan into a telemetry event, persist it, and return tool response data."""
    step_acc = RunAccumulator()
    record_plan_telemetry(
        step_acc,
        plan,
        initial_items=initial_items,
        initial_buffer=initial_buffer,
        state_dir=state_dir,
        pool=pool,
        changed_paths=changed_paths,
        deleted_paths=deleted_paths,
    )
    record_compactor_notes(step_acc, notes)
    step_acc.warnings.extend(warnings)
    append_telemetry_event(
        telemetry_log,
        {
            "kind": "apply",
            "changed_files": step_acc.changed_files,
            "deleted_files": step_acc.deleted_files,
            "created_ids": step_acc.created_ids,
            "deleted_ids": step_acc.deleted_ids,
            "deleted_reasons": [
                [iid, reason] for iid, reason in step_acc.deleted_reasons
            ],
            "filed_ids": step_acc.filed_ids,
            "merged_count": step_acc.merged_count,
            "rediscovery_merges": step_acc.rediscovery_merges,
            "rediscovery_target_ids": step_acc.rediscovery_target_ids,
            "discarded_count": step_acc.discarded_count,
            "buffer_processed": step_acc.buffer_processed,
            "conflicts_resolved": step_acc.conflicts_resolved,
            "notes": step_acc.notes,
            "warnings": step_acc.warnings,
            "channels_deleted": list(plan.channels_deleted),
            "patrol_channel_rev": patrol_channel_rev,
        },
    )
    return {
        "status": "applied",
        "changed_files": step_acc.changed_files,
        "deleted_files": step_acc.deleted_files,
        "created_ids": step_acc.created_ids,
        "deleted_ids": step_acc.deleted_ids,
        "filed_ids": step_acc.filed_ids,
        "conflicts_resolved": step_acc.conflicts_resolved,
    }


def fold_telemetry_events(
    telemetry_log: Path,
    acc: RunAccumulator,
    *,
    secrets: Sequence[str] = (),
) -> ToolTelemetrySummary:
    """Fold all tool telemetry records from `telemetry_log` into `acc`."""
    summary = ToolTelemetrySummary()
    try:
        raw = read_regular_bytes(telemetry_log)
    except OSError:
        return summary
    if raw is None:
        return summary
    seen_del = {iid for iid, _ in acc.deleted_reasons}
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            ev: Any = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        kind = ev.get("kind")
        if kind == "verify":
            unv = ev.get("unverified", 0)
            if isinstance(unv, int) and unv > 0:
                acc.unverified_conflicts += unv
        elif kind == "apply_error":
            summary.last_apply_error_kind = str(ev.get("error_kind") or "gate_error")
            summary.last_apply_error_message = _scrub_secret_text(
                str(ev.get("error_message") or ""), secrets
            )
        elif kind == "apply_noop":
            summary.completed_apply = True
            summary.last_apply_error_kind = None
            summary.last_apply_error_message = ""
            if isinstance(ev.get("patrol_channel_rev"), str):
                summary.patrol_channel_rev = ev["patrol_channel_rev"]
            record_compactor_notes(acc, ev.get("notes"), secrets=secrets)
        elif kind == "apply":
            summary.completed_apply = True
            summary.last_apply_error_kind = None
            summary.last_apply_error_message = ""
            if isinstance(ev.get("patrol_channel_rev"), str):
                summary.patrol_channel_rev = ev["patrol_channel_rev"]
            acc.changed_files.extend(ev.get("changed_files") or ())
            acc.deleted_files.extend(ev.get("deleted_files") or ())
            acc.created_ids.extend(ev.get("created_ids") or ())
            acc.deleted_ids.extend(ev.get("deleted_ids") or ())
            for entry in ev.get("deleted_reasons") or ():
                if isinstance(entry, list) and len(entry) == 2:
                    iid, reason = str(entry[0]), str(entry[1])
                    if iid not in seen_del:
                        seen_del.add(iid)
                        acc.deleted_reasons.append((iid, reason))
            acc.filed_ids.extend(ev.get("filed_ids") or ())
            acc.merged_count += int(ev.get("merged_count") or 0)
            acc.rediscovery_merges += int(ev.get("rediscovery_merges") or 0)
            for tid in ev.get("rediscovery_target_ids") or ():
                if isinstance(tid, str) and tid not in acc.rediscovery_target_ids:
                    acc.rediscovery_target_ids.append(tid)
            acc.discarded_count += int(ev.get("discarded_count") or 0)
            acc.buffer_processed += int(ev.get("buffer_processed") or 0)
            acc.conflicts_resolved += int(ev.get("conflicts_resolved") or 0)
            for note in ev.get("notes") or ():
                record_compactor_notes(acc, note, secrets=secrets)
            for warning in ev.get("warnings") or ():
                if isinstance(warning, str):
                    acc.warnings.append(warning)
            for ch_slug in ev.get("channels_deleted") or ():
                if isinstance(ch_slug, str) and ch_slug not in summary.channels_deleted:
                    summary.channels_deleted.append(ch_slug)
    return summary


__all__ = [
    "CompactorToolContext",
    "ToolTelemetrySummary",
    "append_telemetry_event",
    "fold_telemetry_events",
    "item_to_dict",
    "record_apply_telemetry_event",
    "verify_requested_sources",
]
