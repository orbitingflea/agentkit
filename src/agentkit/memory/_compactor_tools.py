"""Pool-isolated agentic Compactor tool handlers enforcing H1–H7, CAS, WAL, and receipts."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentkit._markdown import render
from agentkit._mcp import McpToolReply
from agentkit.memory import (
    CompactorConfig,
    ConflictError,
    GateError,
    Pool,
    ValidationError,
)
from agentkit.memory._compactor_context import (
    PoolSnapshot,
    item_created_epoch,
    load_pool_snapshot,
)
from agentkit.memory._compactor_ops import compile_compactor_operations
from agentkit.memory._compactor_scheduler import load_compactor_state
from agentkit.memory._compactor_slice import (
    build_channel_signal_lines,
    format_conflict_line,
)
from agentkit.memory._compactor_tool_state import (
    CompactorToolContext,
    append_telemetry_event,
    item_to_dict,
    record_apply_telemetry_event,
    verify_requested_sources,
)
from agentkit.memory._ids import item_sort_key, pool_for_item_id, validate_item_id
from agentkit.memory._locks import sha256_bytes
from agentkit.memory._publish import PublishRequest, publish
from agentkit.memory._routing import channel_sort_key
from agentkit.memory._runners import _scrub_secret_text
from agentkit.memory._session_state import _log_event_safe
from agentkit.memory._stats_signals import compute_channel_signals
from agentkit.memory._store import channel_rel_path, item_rel_path
from agentkit.memory._types import CONFLICTS_FILENAME, REDIRECTS_FILENAME, V3_DIRNAME

_DEFAULT_READ_CHANNEL_LIMIT = 40
_MAX_READ_CHANNEL_LIMIT = 100
_MAX_VERIFY_IDS = 30
_CONFLICTS_REL = f"{V3_DIRNAME}/{CONFLICTS_FILENAME}"
_REDIRECTS_REL = f"{V3_DIRNAME}/{REDIRECTS_FILENAME}"


def _ok_json(payload: dict[str, Any]) -> McpToolReply:
    return McpToolReply(text=json.dumps(payload, ensure_ascii=False), is_error=False)


def _check_keys(tool: str, args: Mapping[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(args) - allowed)
    if unknown:
        raise ValidationError(f"{tool} unsupported argument(s): {', '.join(unknown)}")


class CompactorToolSession:
    """Stateful handler for the 5 pool-isolated Compactor tools."""

    def __init__(self, ctx: CompactorToolContext) -> None:
        self.pool = Pool(ctx.pool)
        self.pool_root = Path(ctx.pool_root)
        self.synced_root = (
            Path(ctx.synced_root) if ctx.synced_root is not None else None
        )
        self.state_dir = Path(ctx.state_dir)
        self.host_tag = ctx.host_tag
        self.transcript_roots = tuple(Path(p) for p in ctx.transcript_roots)
        self.repo_root = Path(ctx.repo_root) if ctx.repo_root is not None else None
        self.receipt_log = Path(ctx.receipt_log)
        self.telemetry_log = Path(ctx.telemetry_log)
        self.policy = CompactorConfig(
            drawer_soft_min=ctx.drawer_soft_min,
            drawer_soft_max=ctx.drawer_soft_max,
        )
        self.now_epoch = ctx.now_epoch
        self.commit_message = ctx.commit_message
        self.seen_revs: dict[str, str] = dict(ctx.initial_seen_revs)
        self.seen_synced_revs: dict[str, str] = {}
        self.patrol_channel_rel = (
            channel_rel_path(ctx.patrol_channel)
            if ctx.patrol_channel is not None
            else None
        )

    def _snapshot(self) -> PoolSnapshot:
        return load_pool_snapshot(
            self.pool_root,
            self.pool,
            synced_root=self.synced_root,
            state_dir=self.state_dir,
        )

    def _record_rev(self, snap: PoolSnapshot, rel: str) -> None:
        raw = snap.before_files.get(rel)
        if raw is None:
            self.seen_revs.pop(rel, None)
        elif (sha := sha256_bytes(raw)) is not None:
            self.seen_revs[rel] = sha

    def _apply_error(self, kind: str, message: str) -> McpToolReply:
        clean = _scrub_secret_text(message)
        append_telemetry_event(
            self.telemetry_log,
            {"kind": "apply_error", "error_kind": kind, "error_message": clean},
        )
        return McpToolReply(text=clean, is_error=True)

    def _paginate_items(
        self,
        snap: PoolSnapshot,
        raw_ids: Sequence[str],
        *,
        item_ch_map: Mapping[str, Sequence[str]],
        cursor: str,
        limit: int,
    ) -> tuple[int, list[dict[str, Any]], bool, str]:
        all_ids = [
            iid for iid in sorted(raw_ids, key=item_sort_key) if iid in snap.items
        ]
        filtered = [
            iid
            for iid in all_ids
            if not cursor or item_sort_key(iid) > item_sort_key(cursor)
        ]
        page_ids = filtered[:limit]
        items_out: list[dict[str, Any]] = []
        for iid in page_ids:
            item = snap.items[iid]
            self.seen_revs[item_rel_path(iid)] = item.revision.sha256
            items_out.append(
                item_to_dict(item, channels=sorted(item_ch_map.get(iid, ())))
            )
        has_more = len(filtered) > limit
        return len(all_ids), items_out, has_more, (page_ids[-1] if has_more else "")

    def list_channels(self, args: Mapping[str, Any]) -> McpToolReply:
        _check_keys("list_channels", args, set())
        snap = self._snapshot()
        state = load_compactor_state(self.state_dir, self.pool)
        rows = [
            {
                "slug": ch.slug,
                "scan": ch.scan,
                "count": len(ch.members),
                "checked": ch.checked,
                "small_streak": (
                    prog.small_streak
                    if (prog := state.channels.get(ch.slug)) is not None
                    else 0
                ),
                "label": ch.label,
            }
            for _, ch in sorted(
                snap.routing.channels.items(), key=lambda kv: channel_sort_key(kv[0])
            )
        ]
        return _ok_json(
            {
                "pool": self.pool.value,
                "buffer_count": len(snap.routing.buffer_ids),
                "open_conflicts": len(snap.routing.conflicts),
                "channels": rows,
            }
        )

    def read_channel(self, args: Mapping[str, Any]) -> McpToolReply:
        _check_keys("read_channel", args, {"slug", "cursor_item_id", "limit"})
        raw_slug = args.get("slug")
        if not isinstance(raw_slug, str) or not raw_slug.strip():
            raise ValidationError("read_channel: 'slug' must be a non-empty string")
        slug = raw_slug.strip()
        raw_cursor = args.get("cursor_item_id", "")
        if not isinstance(raw_cursor, str):
            raise ValidationError("read_channel: 'cursor_item_id' must be a string")
        cursor = raw_cursor.strip()
        raw_limit = args.get("limit", _DEFAULT_READ_CHANNEL_LIMIT)
        if isinstance(raw_limit, bool) or not isinstance(raw_limit, int):
            raise ValidationError("read_channel: 'limit' must be an integer")
        limit = max(1, min(_MAX_READ_CHANNEL_LIMIT, raw_limit))

        snap = self._snapshot()
        self._record_rev(snap, _CONFLICTS_REL)
        item_ch_map: dict[str, list[str]] = {}
        for c_slug, c_obj in snap.routing.channels.items():
            for mid in c_obj.members:
                item_ch_map.setdefault(mid, []).append(c_slug)

        if slug == "__buffer__":
            total, items_out, has_more, next_cursor = self._paginate_items(
                snap,
                snap.routing.buffer_ids,
                item_ch_map={},
                cursor=cursor,
                limit=limit,
            )
            page_set = {it["id"] for it in items_out}
            conflicts = [
                format_conflict_line(rec)
                for rec in snap.routing.conflicts
                if rec.id_a in page_set or rec.id_b in page_set
            ]
            return _ok_json(
                {
                    "slug": "__buffer__",
                    "total_items": total,
                    "returned_count": len(items_out),
                    "has_more": has_more,
                    "next_cursor": next_cursor,
                    "conflicts": conflicts,
                    "items": items_out,
                }
            )

        if slug not in snap.routing.channels:
            raise ValidationError(f"channel not found in {self.pool.value}: {slug!r}")
        ch = snap.routing.channels[slug]
        self._record_rev(snap, channel_rel_path(slug))
        state = load_compactor_state(self.state_dir, self.pool)
        focus_ids = set(ch.members)
        conflicts = [
            format_conflict_line(rec)
            for rec in snap.routing.conflicts
            if rec.id_a in focus_ids
            or rec.id_b in focus_ids
            or any(r in focus_ids for r in rec.resolved_partner_ids)
        ]
        sig = compute_channel_signals(
            self.state_dir,
            snap.routing,
            days=14,
            now=self.now_epoch,
            item_created_epochs={
                iid: item_created_epoch(iid, it) for iid, it in snap.items.items()
            },
        ).get(slug)
        prog = state.channels.get(slug)
        signals = build_channel_signal_lines(
            slug=slug,
            member_count=len(ch.members),
            policy=self.policy,
            small_streak=prog.small_streak if prog is not None else 0,
            miss_count_14d=sig.miss_count_14d if sig is not None else 0,
            zero_read_ids=sig.zero_read_ids if sig is not None else (),
            rediscovery_ids=sig.rediscovery_ids if sig is not None else (),
            telemetry_span_days=sig.telemetry_span_days if sig is not None else 0,
        )
        total, items_out, has_more, next_cursor = self._paginate_items(
            snap,
            ch.members,
            item_ch_map=item_ch_map,
            cursor=cursor,
            limit=limit,
        )
        return _ok_json(
            {
                "slug": ch.slug,
                "label": ch.label,
                "scan": ch.scan,
                "checked": ch.checked,
                "total_items": total,
                "returned_count": len(items_out),
                "has_more": has_more,
                "next_cursor": next_cursor,
                "signals": signals,
                "conflicts": conflicts,
                "items": items_out,
            }
        )

    def read_item(self, args: Mapping[str, Any]) -> McpToolReply:
        _check_keys("read_item", args, {"id"})
        raw_id = args.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValidationError("read_item: 'id' must be a non-empty string")
        iid = validate_item_id(raw_id.strip())
        target_pool = pool_for_item_id(iid)
        if self.pool is Pool.SYNCED and target_pool is Pool.LOCAL:
            raise ValidationError("H5 synced compactor cannot inspect local items")
        snap = self._snapshot()
        self._record_rev(snap, _CONFLICTS_REL)
        self._record_rev(snap, _REDIRECTS_REL)
        if target_pool is self.pool:
            item = snap.items.get(iid)
            if item is None:
                redir = next(
                    (e for e in snap.routing.redirects if e.old_id == iid), None
                )
                if redir is not None:
                    return _ok_json(
                        {
                            "id": iid,
                            "pool": self.pool.value,
                            "state": "redirected",
                            "redirected_to": list(redir.new_ids),
                        }
                    )
                raise ValidationError(f"item not found in {self.pool.value}: {iid}")
            self.seen_revs[item_rel_path(iid)] = item.revision.sha256
            channels = sorted(
                slug for slug, ch in snap.routing.channels.items() if iid in ch.members
            )
            payload = item_to_dict(item, channels=channels)
            payload["conflicts"] = [
                format_conflict_line(rec)
                for rec in snap.routing.conflicts
                if rec.id_a == iid or rec.id_b == iid or iid in rec.resolved_partner_ids
            ]
            return _ok_json(payload)

        s_item = snap.synced_items.get(iid)
        if s_item is not None:
            self.seen_synced_revs[item_rel_path(iid)] = s_item.revision.sha256
            return _ok_json(item_to_dict(s_item, read_only=True))
        for rec in snap.routing.conflicts:
            if rec.id_b == iid and rec.partner_snapshot is not None:
                return _ok_json(
                    {
                        "id": iid,
                        "pool": Pool.SYNCED.value,
                        "state": rec.status,
                        "read_only": True,
                        "partner_snapshot": rec.partner_snapshot.to_dict(),
                    }
                )
        raise ValidationError(f"synced item not found: {iid}")

    def verify_source(self, args: Mapping[str, Any]) -> McpToolReply:
        _check_keys("verify_source", args, {"ids"})
        raw_ids = args.get("ids")
        if (
            not isinstance(raw_ids, list)
            or not raw_ids
            or not all(isinstance(x, str) and x.strip() for x in raw_ids)
        ):
            raise ValidationError(
                "verify_source: 'ids' must be a non-empty list of item IDs"
            )
        if len(raw_ids) > _MAX_VERIFY_IDS:
            raise ValidationError(
                f"verify_source: at most {_MAX_VERIFY_IDS} IDs per call"
            )
        synced_src, local_src = (
            (self.synced_root, self.pool_root)
            if self.pool is Pool.LOCAL
            else (self.pool_root, None)
        )
        excerpts, unv = verify_requested_sources(
            raw_ids,
            pool=self.pool,
            synced=synced_src,
            local=local_src,
            transcript_roots=self.transcript_roots,
            repo_root=self.repo_root,
            receipt_log=self.receipt_log,
            state_dir=self.state_dir,
        )
        if unv > 0:
            _log_event_safe(
                self.state_dir,
                event="unverified_conflict",
                status="preserved",
                detail=f"pool={self.pool.value} unverified_sources={unv}",
            )
            append_telemetry_event(
                self.telemetry_log, {"kind": "verify", "unverified": unv}
            )
        return McpToolReply(text=excerpts or "no sources returned", is_error=False)

    def apply_operations(self, args: Mapping[str, Any]) -> McpToolReply:
        try:
            _check_keys(
                "apply_operations", args, {"operations", "resolved_pairs", "notes"}
            )
            raw_ops = args.get("operations")
            if not isinstance(raw_ops, list):
                raise ValidationError(
                    "apply_operations: 'operations' must be a JSON array"
                )
            raw_resolved = args.get("resolved_pairs", [])
            if not isinstance(raw_resolved, list):
                raise ValidationError(
                    "apply_operations: 'resolved_pairs' must be a JSON array"
                )
            raw_notes = args.get("notes", "")
            if raw_notes is not None and not isinstance(raw_notes, str):
                raise ValidationError("apply_operations: 'notes' must be a string")
            snap = self._snapshot()
            plan = compile_compactor_operations(
                pool=self.pool,
                routing=snap.routing,
                items=snap.items,
                before_files=snap.before_files,
                operations=raw_ops,
                declared_resolved_pairs=raw_resolved,
                synced_items=snap.synced_items,
                host_tag=self.host_tag,
                state_dir=self.state_dir,
                now_epoch=self.now_epoch,
            )
        except ValidationError as exc:
            return self._apply_error("validation_error", str(exc))

        if not plan.ops:
            append_telemetry_event(
                self.telemetry_log,
                {
                    "kind": "apply_noop",
                    "notes": raw_notes or "",
                    "patrol_channel_rev": (
                        self.seen_revs.get(self.patrol_channel_rel)
                        if self.patrol_channel_rel is not None
                        else None
                    ),
                },
            )
            return _ok_json({"status": "noop"})

        read_deps = {
            rel: self.seen_revs.get(rel, sha) for rel, sha in plan.read_deps.items()
        }
        synced_read_deps = {
            rel: self.seen_synced_revs.get(rel, sha)
            for rel, sha in plan.synced_read_deps.items()
        }
        try:
            pub = publish(
                PublishRequest(
                    pool=self.pool,
                    pool_root=self.pool_root,
                    state_dir=self.state_dir,
                    ops=plan.ops,
                    read_deps=read_deps,
                    synced_read_deps=synced_read_deps,
                    synced_root=self.synced_root,
                    receipt_log=self.receipt_log,
                    resolved_pairs=plan.resolved_pairs,
                    commit_message=self.commit_message,
                    allow_legacy_sources=True,
                    auto_commit=False,
                    auto_push=False,
                )
            )
        except GateError as exc:
            return self._apply_error(
                "gate_error", render("memory/wake#gate", error=exc)
            )
        except ConflictError as exc:
            return self._apply_error(
                "conflict",
                f"{exc}. Re-read changed item(s) or channel(s) with read_item / read_channel before retrying.",
            )

        for op in plan.ops:
            if op.content is None:
                self.seen_revs.pop(op.rel_path, None)
            elif (digest := sha256_bytes(op.content)) is not None:
                self.seen_revs[op.rel_path] = digest

        return _ok_json(
            record_apply_telemetry_event(
                self.telemetry_log,
                plan,
                initial_items=snap.items,
                initial_buffer=set(snap.routing.buffer_ids),
                state_dir=self.state_dir,
                pool=self.pool,
                changed_paths=pub.changed_paths,
                deleted_paths=pub.deleted_paths,
                notes=raw_notes,
                warnings=pub.warnings,
                patrol_channel_rev=(
                    self.seen_revs.get(self.patrol_channel_rel)
                    if self.patrol_channel_rel is not None
                    else None
                ),
            )
        )


__all__ = ["CompactorToolSession"]
