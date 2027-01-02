"""Pool-isolated agentic Compactor tool handlers enforcing H1–H7, CAS, WAL, and receipts."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agentkit._markdown import render
from agentkit._mcp import McpToolReply
from agentkit.memory import (
    AgentKitMemoryError,
    CompactorConfig,
    ConflictError,
    GateError,
    Pool,
    ValidationError,
)
from agentkit.memory._compactor_context import (
    PoolSnapshot,
    RunAccumulator,
    channel_sections,
    load_pool_snapshot,
    record_compactor_notes,
    record_plan_telemetry,
)
from agentkit.memory._compactor_ops import compile_compactor_operations
from agentkit.memory._compactor_scheduler import load_compactor_state
from agentkit.memory._compactor_tool_state import (
    CompactorToolContext,
    item_to_dict,
    verify_requested_sources,
)
from agentkit.memory._conflicts import resolve_redirect
from agentkit.memory._ids import item_sort_key, pool_for_item_id, validate_item_id
from agentkit.memory._locks import sha256_bytes
from agentkit.memory._publish import PublishRequest, publish
from agentkit.memory._routing import channel_sort_key
from agentkit.memory._runners import _scrub_secret_text
from agentkit.memory._session_state import _append_jsonl, _log_event_safe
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
        self.seen_synced_revs: dict[str, str] = dict(ctx.initial_seen_synced_revs)
        self.patrol_channel_rel = (
            channel_rel_path(ctx.patrol_channel)
            if ctx.patrol_channel is not None
            else None
        )

    def _snapshot(self, *, include_synced: bool = True) -> PoolSnapshot:
        return load_pool_snapshot(
            self.pool_root,
            self.pool,
            synced_root=self.synced_root if include_synced else None,
            state_dir=self.state_dir,
        )

    def _record_rev(self, snap: PoolSnapshot, rel: str) -> None:
        raw = snap.before_files.get(rel)
        if raw is None:
            self.seen_revs.pop(rel, None)
        elif (sha := sha256_bytes(raw)) is not None:
            self.seen_revs[rel] = sha

    def _log(self, kind: str, record: Mapping[str, Any]) -> None:
        log = self.telemetry_log
        _append_jsonl(log.parent, log.name, {"kind": kind, **record})

    def _apply_error(self, kind: str, message: str) -> McpToolReply:
        clean = _scrub_secret_text(message)
        self._log("apply_error", {"error_kind": kind, "error_message": clean})
        return McpToolReply(text=clean, is_error=True)

    def _item_page(
        self, snap: PoolSnapshot, ids: Sequence[str], *, cursor: str, limit: int
    ) -> dict[str, Any]:
        all_ids = [i for i in sorted(ids, key=item_sort_key) if i in snap.items]
        rest = [
            i for i in all_ids if not cursor or item_sort_key(i) > item_sort_key(cursor)
        ]
        page = rest[:limit]
        for iid in page:
            self.seen_revs[item_rel_path(iid)] = snap.items[iid].revision.sha256
        has_more = len(rest) > limit
        return {
            "total_items": len(all_ids),
            "returned_count": len(page),
            "has_more": has_more,
            "next_cursor": page[-1] if has_more else "",
            "items": [
                item_to_dict(snap.items[iid], channels=snap.channels_of(iid))
                for iid in page
            ],
        }

    def list_channels(self, args: Mapping[str, Any]) -> McpToolReply:
        _check_keys("list_channels", args, set())
        snap = self._snapshot(include_synced=False)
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
        self._record_rev(snap, _REDIRECTS_REL)
        if slug == "__buffer__":
            page = self._item_page(
                snap, snap.routing.buffer_ids, cursor=cursor, limit=limit
            )
            conflicts = snap.conflict_lines({it["id"] for it in page["items"]})
            return _ok_json({"slug": slug, "conflicts": conflicts, **page})

        ch = snap.routing.channels.get(slug)
        if ch is None:
            raise ValidationError(f"channel not found in {self.pool.value}: {slug!r}")
        self._record_rev(snap, channel_rel_path(slug))
        return _ok_json(
            {
                "slug": ch.slug,
                "label": ch.label,
                "scan": ch.scan,
                "checked": ch.checked,
                **channel_sections(
                    snap,
                    slug,
                    state=load_compactor_state(self.state_dir, self.pool),
                    state_dir=self.state_dir,
                    policy=self.policy,
                    now=self.now_epoch,
                ),
                **self._item_page(snap, ch.members, cursor=cursor, limit=limit),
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
            payload = item_to_dict(item, channels=snap.channels_of(iid))
            payload["conflicts"] = snap.conflict_lines({iid})
            return _ok_json(payload)

        s_item = snap.synced_items.get(iid)
        if s_item is not None:
            self.seen_synced_revs[item_rel_path(iid)] = s_item.revision.sha256
            return _ok_json(item_to_dict(s_item, read_only=True))
        try:
            targets = resolve_redirect(iid, snap.synced_redirects)
        except ValidationError:
            targets = ()
        live_targets = [t for t in targets if t in snap.synced_items]
        for rec in snap.routing.conflicts:
            if rec.id_b == iid and rec.partner_snapshot is not None:
                self.seen_synced_revs.pop(item_rel_path(iid), None)
                for target_id in targets:
                    if target_id not in snap.synced_items:
                        self.seen_synced_revs.pop(item_rel_path(target_id), None)
                payload: dict[str, Any] = {
                    "id": iid,
                    "pool": Pool.SYNCED.value,
                    "state": rec.status,
                    "read_only": True,
                    "partner_snapshot": rec.partner_snapshot.to_dict(),
                }
                if live_targets:
                    payload["redirected_to"] = live_targets
                return _ok_json(payload)
        if live_targets:
            self.seen_synced_revs.pop(item_rel_path(iid), None)
            return _ok_json(
                {
                    "id": iid,
                    "pool": Pool.SYNCED.value,
                    "state": "redirected",
                    "read_only": True,
                    "redirected_to": live_targets,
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
            verified_synced_revs=self.seen_synced_revs,
            max_items=_MAX_VERIFY_IDS,
        )
        if unv > 0:
            _log_event_safe(
                self.state_dir,
                event="unverified_conflict",
                status="preserved",
                detail=f"pool={self.pool.value} unverified_sources={unv}",
            )
            self._log("verify", {"unverified_conflicts": unv})
        return McpToolReply(text=excerpts or "no sources returned", is_error=False)

    def apply_operations(self, args: Mapping[str, Any]) -> McpToolReply:
        try:
            return self._apply(args)
        except GateError as exc:
            return self._apply_error(
                "gate_error", render("memory/wake#gate", error=exc)
            )
        except ConflictError as exc:
            return self._apply_error(
                "conflict",
                f"{exc}. Re-read changed item(s) or channel(s) with read_item / read_channel before retrying.",
            )
        except ValidationError as exc:
            return self._apply_error("validation_error", str(exc))
        except (AgentKitMemoryError, OSError, ValueError) as exc:
            return self._apply_error("store_error", str(exc))

    def _apply(self, args: Mapping[str, Any]) -> McpToolReply:
        _check_keys("apply_operations", args, {"operations", "resolved_pairs", "notes"})
        raw_ops = args.get("operations")
        if not isinstance(raw_ops, list):
            raise ValidationError("apply_operations: 'operations' must be a JSON array")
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
            synced_redirects=snap.synced_redirects,
            host_tag=self.host_tag,
            state_dir=self.state_dir,
            now_epoch=self.now_epoch,
        )

        step = RunAccumulator()
        record_compactor_notes(step, raw_notes)
        if not plan.ops:
            self._log_applied(step, ())
            return _ok_json({"status": "noop"})

        read_deps = {
            rel: self.seen_revs.get(rel, sha) for rel, sha in plan.read_deps.items()
        }
        synced_read_deps = (
            {
                rel: self.seen_synced_revs.get(rel, sha)
                for rel, sha in plan.synced_read_deps.items()
            }
            if self.synced_root is not None
            else {}
        )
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

        for op in plan.ops:
            if op.content is None:
                self.seen_revs.pop(op.rel_path, None)
            elif (digest := sha256_bytes(op.content)) is not None:
                self.seen_revs[op.rel_path] = digest

        record_plan_telemetry(
            step, plan, snap=snap, state_dir=self.state_dir, published=pub
        )
        self._log_applied(step, plan.channels_deleted)
        return _ok_json(
            {
                "status": "applied",
                "changed_files": step.changed_files,
                "deleted_files": step.deleted_files,
                "created_ids": step.created_ids,
                "deleted_ids": step.deleted_ids,
                "filed_ids": step.filed_ids,
                "conflicts_resolved": step.conflicts_resolved,
            }
        )

    def _log_applied(
        self, step: RunAccumulator, channels_deleted: Sequence[str]
    ) -> None:
        rel = self.patrol_channel_rel
        self._log(
            "apply",
            {
                **asdict(step),
                "channels_deleted": channels_deleted,
                "patrol_channel_rev": self.seen_revs.get(rel) if rel else None,
            },
        )
