"""Stateful virtual plan compiler and diff builder for Compactor operations."""

from __future__ import annotations

import datetime
import hashlib
import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agentkit.memory import (
    CONFLICTS_FILENAME,
    ITEMS_DIRNAME,
    REDIRECTS_FILENAME,
    V3_DIRNAME,
    Item,
    Pool,
    RevisionMarker,
    ValidationError,
)
from agentkit.memory._conflicts import (
    ConflictRecord,
    RedirectEntry,
    canonical_conflict_pair,
    format_conflicts_json,
    format_redirects,
    partner_snapshot_from_item,
    resolve_redirect,
)
from agentkit.memory._ids import item_sort_key, pool_for_item_id, validate_item_id
from agentkit.memory._publish import FileOp
from agentkit.memory._routing import ChannelScan, PoolRouting, format_channel
from agentkit.memory._store import channel_rel_path, format_item, item_rel_path
from agentkit.memory._yaml import validate_as_of


@dataclass(slots=True)
class MutableChannel:
    """Mutable working copy of one channel during operation compilation."""

    slug: str
    label: str
    scan: ChannelScan
    checked: str
    members: set[str]


@dataclass(frozen=True, slots=True)
class CompiledCompactorPlan:
    """Validated file operations, CAS deps, resolved pairs, and telemetry deltas."""

    ops: tuple[FileOp, ...]
    read_deps: Mapping[str, str | None]
    synced_read_deps: Mapping[str, str | None]
    resolved_pairs: tuple[tuple[str, str], ...]
    created_ids: tuple[str, ...] = ()
    deleted_ids: tuple[str, ...] = ()
    deleted_reasons: tuple[tuple[str, str], ...] = ()
    filed_ids: tuple[str, ...] = ()
    merged_pairs: tuple[tuple[str, str, bool], ...] = ()
    discarded_buffer_ids: tuple[str, ...] = ()
    channels_deleted: tuple[str, ...] = ()
    conflicts_resolved: int = 0


def req_str(obj: Mapping[str, Any], key: str, op: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValidationError(f"{op}: {key!r} must be a non-empty string")
    return val.strip()


def opt_str_list(obj: Mapping[str, Any], key: str, op: str) -> list[str]:
    raw = obj.get(key)
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(
        isinstance(x, str) and x.strip() for x in raw
    ):
        raise ValidationError(f"{op}: {key!r} must be a list of non-empty strings")
    return [x.strip() for x in raw]


def merge_sources(groups: Sequence[Sequence[str]]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for grp in groups:
        for src in grp:
            clean = src.strip()
            if clean and clean not in seen:
                seen.add(clean)
                out.append(clean)
    return tuple(out)


class OpState:
    """Mutable pool state, conflict handlers, and final `FileOp` diff builder."""

    def __init__(
        self,
        *,
        pool: Pool,
        routing: PoolRouting,
        items: Mapping[str, Item],
        before_files: Mapping[str, bytes],
        synced_items: Mapping[str, Item],
        synced_redirects: Mapping[str, RedirectEntry] = {},
        host_tag: str,
        state_dir: Path,
        now_epoch: float | None,
    ) -> None:
        now_dt = (
            datetime.datetime.fromtimestamp(now_epoch, tz=datetime.UTC)
            if now_epoch is not None
            else datetime.datetime.now(datetime.UTC)
        )
        self.pool = pool
        self.today = now_dt.strftime("%Y-%m-%d")
        self.now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        self.now_epoch = now_epoch
        self.host_tag = host_tag
        self.state_dir = state_dir
        self.before_files = before_files
        self.synced_items = synced_items
        self.synced_redirects = synced_redirects
        self.live_items: dict[str, Item] = dict(items)
        self.item_bytes: dict[str, bytes] = {
            iid: before_files[item_rel_path(iid)]
            for iid in items
            if item_rel_path(iid) in before_files
        }
        self.channels: dict[str, MutableChannel] = {
            slug: MutableChannel(
                ch.slug, ch.label, ch.scan, ch.checked, set(ch.members)
            )
            for slug, ch in routing.channels.items()
        }
        self.conflicts: dict[tuple[str, str], ConflictRecord] = {
            (c.id_a, c.id_b): c for c in routing.conflicts
        }
        self.redirects: list[RedirectEntry] = list(routing.redirects)
        self._initial_redirect_count: int = len(self.redirects)
        self.existing_redir_olds: set[str] = {r.old_id for r in self.redirects}
        self.initial_buffer: set[str] = set(routing.buffer_ids)
        self.all_seen_ids: set[str] = set(self.live_items) | self.existing_redir_olds
        self.read_deps: dict[str, str | None] = {}
        self.synced_read_deps: dict[str, str | None] = {}
        self.resolved_pairs: list[tuple[str, str]] = []
        self._seen_resolved: set[tuple[str, str]] = set()
        self._resolved_conflicts: set[tuple[str, str]] = set()
        self.created_ids: list[str] = []
        self.deleted_ids: list[str] = []
        self.deleted_reasons: list[tuple[str, str]] = []
        self.filed_ids: list[str] = []
        self.merged_pairs: list[tuple[str, str, bool]] = []
        self.discarded_buffer: list[str] = []
        self.channels_deleted: list[str] = []
        self.conflicts_resolved = 0

    def track_read(self, rel: str) -> None:
        if rel not in self.read_deps:
            raw = self.before_files.get(rel)
            self.read_deps[rel] = (
                hashlib.sha256(raw).hexdigest() if raw is not None else None
            )

    def owned(self, iid: str) -> Item:
        validate_item_id(iid)
        if pool_for_item_id(iid) is not self.pool:
            raise ValidationError(f"H5 {self.pool.value} compactor cannot mutate {iid}")
        item = self.live_items.get(iid)
        if item is None:
            raise ValidationError(f"item not found in {self.pool.value}: {iid}")
        self.track_read(item_rel_path(iid))
        return item

    def _synced_redirect_targets(self, iid: str) -> tuple[str, ...]:
        try:
            return resolve_redirect(iid, self.synced_redirects)
        except ValidationError:
            return ()

    def _track_synced_partner(self, iid: str) -> None:
        ids = (
            (iid,)
            if iid in self.synced_items
            else (iid, *self._synced_redirect_targets(iid))
        )
        for sid in ids:
            item = self.synced_items.get(sid)
            self.synced_read_deps[item_rel_path(sid)] = (
                item.revision.sha256 if item is not None else None
            )

    def _is_live_winner(self, iid: str) -> bool:
        if pool_for_item_id(iid) is self.pool:
            return iid in self.live_items
        if self.pool is not Pool.LOCAL:
            return False
        return iid in self.synced_items or any(
            t in self.synced_items for t in self._synced_redirect_targets(iid)
        )

    def add_resolved(self, id_x: str, id_y: str) -> None:
        pair = canonical_conflict_pair(id_x, id_y)
        if pair not in self._seen_resolved:
            self._seen_resolved.add(pair)
            self.resolved_pairs.append(pair)
        for pid in pair:
            if pool_for_item_id(pid) is self.pool:
                self.track_read(item_rel_path(pid))
            elif self.pool is Pool.LOCAL:
                self._track_synced_partner(pid)

    def ch_count(self, iid: str) -> int:
        return sum(1 for ch in self.channels.values() if iid in ch.members)

    def write_item(
        self,
        iid: str,
        kw: str,
        summ: str,
        srcs: tuple[str, ...],
        body: str,
        as_of: str,
    ) -> None:
        validate_as_of(as_of)
        raw = format_item(
            iid, kw, summ, srcs, body, as_of=as_of, recorded_at=self.now_iso
        ).encode("utf-8")
        self.item_bytes[iid] = raw
        rev = RevisionMarker(sha256=hashlib.sha256(raw).hexdigest())
        self.live_items[iid] = Item(
            id=iid,
            pool=self.pool,
            keywords=kw,
            summary=summ,
            as_of=as_of,
            recorded_at=self.now_iso,
            sources=srcs,
            body=body,
            path=Path(item_rel_path(iid)),
            revision=rev,
        )

    def remove_item(self, iid: str, *, reason: str) -> None:
        self.live_items.pop(iid, None)
        self.item_bytes.pop(iid, None)
        for ch in self.channels.values():
            ch.members.discard(iid)
        if iid not in self.deleted_ids:
            self.deleted_ids.append(iid)
            self.deleted_reasons.append((iid, reason))

    def apply_record_conflict(self, raw_op: Mapping[str, Any]) -> None:
        id_a, id_b = canonical_conflict_pair(
            validate_item_id(req_str(raw_op, "id_a", "record_conflict")),
            validate_item_id(req_str(raw_op, "id_b", "record_conflict")),
        )
        pool_a, pool_b = pool_for_item_id(id_a), pool_for_item_id(id_b)
        if self.pool is Pool.SYNCED and (
            pool_a is not Pool.SYNCED or pool_b is not Pool.SYNCED
        ):
            raise ValidationError(
                f"H5 synced conflict cannot include local item ({id_a}, {id_b})"
            )
        if self.pool is Pool.LOCAL and pool_a is not Pool.LOCAL:
            raise ValidationError(
                f"local conflict must include a local item ({id_a}, {id_b})"
            )
        self.owned(id_a)
        if pool_b is self.pool:
            self.owned(id_b)
            rev_b = hashlib.sha256(self.item_bytes[id_b]).hexdigest()
            snap = None
        else:
            s_item = self.synced_items.get(id_b)
            if s_item is None:
                raise ValidationError(
                    f"record_conflict: synced partner {id_b} not found"
                )
            self.synced_read_deps[item_rel_path(id_b)] = s_item.revision.sha256
            rev_b = s_item.revision.sha256
            snap = partner_snapshot_from_item(s_item)
        existing = self.conflicts.get((id_a, id_b))
        self._resolved_conflicts.discard((id_a, id_b))
        self.conflicts[(id_a, id_b)] = ConflictRecord(
            id_a=id_a,
            id_b=id_b,
            rev_a=hashlib.sha256(self.item_bytes[id_a]).hexdigest(),
            rev_b=rev_b,
            noted_at=existing.noted_at if existing is not None else self.now_iso,
            recheck_after=existing.recheck_after if existing is not None else None,
            status="open",
            partner_snapshot=snap,
        )

    def apply_resolve_conflict(self, raw_op: Mapping[str, Any]) -> None:
        id_x = validate_item_id(req_str(raw_op, "id_a", "resolve_conflict"))
        id_y = validate_item_id(req_str(raw_op, "id_b", "resolve_conflict"))
        action = req_str(raw_op, "action", "resolve_conflict")
        if action not in {"keep_a", "keep_b", "dismiss"}:
            raise ValidationError(f"resolve_conflict: invalid action {action!r}")
        pair = canonical_conflict_pair(id_x, id_y)
        self.add_resolved(pair[0], pair[1])
        self._resolved_conflicts.add(pair)
        if pair in self.conflicts:
            del self.conflicts[pair]
            self.conflicts_resolved += 1
        winner = id_x if action == "keep_a" else (id_y if action == "keep_b" else "")
        loser = id_y if action == "keep_a" else (id_x if action == "keep_b" else "")
        if loser:
            if pool_for_item_id(loser) is not self.pool:
                raise ValidationError(
                    f"H5 {self.pool.value} compactor cannot delete {loser}"
                )
            if not self._is_live_winner(winner):
                raise ValidationError(f"resolve_conflict: winner {winner} is missing")
            if loser in self.live_items:
                self.remove_item(loser, reason=f"conflict_resolved:{winner}")
                if loser in self.initial_buffer and loser not in self.discarded_buffer:
                    self.discarded_buffer.append(loser)

    def _live_own_rev(self, iid: str, fallback: str) -> str:
        raw = self.item_bytes.get(iid)
        if raw is None or raw == self.before_files.get(item_rel_path(iid)):
            return fallback
        return hashlib.sha256(raw).hexdigest()

    def _reconcile_conflicts(self) -> None:
        batch_redirs = {
            r.old_id: r for r in self.redirects[self._initial_redirect_count :]
        }
        rebuilt: dict[tuple[str, str], ConflictRecord] = {}
        redirected: list[ConflictRecord] = []

        for pair, rec in sorted(
            self.conflicts.items(),
            key=lambda kv: (item_sort_key(kv[0][0]), item_sort_key(kv[0][1])),
        ):
            if rec.id_a in batch_redirs or rec.id_b in batch_redirs:
                redirected.append(rec)
                continue
            rev_a = self._live_own_rev(rec.id_a, rec.rev_a)
            rev_b = (
                self._live_own_rev(rec.id_b, rec.rev_b)
                if pool_for_item_id(rec.id_b) is self.pool
                else rec.rev_b
            )
            rebuilt[pair] = (
                replace(rec, rev_a=rev_a, rev_b=rev_b)
                if (rev_a, rev_b) != (rec.rev_a, rec.rev_b)
                else rec
            )

        for rec in redirected:
            targets_a = (
                resolve_redirect(rec.id_a, batch_redirs)
                if rec.id_a in batch_redirs
                else (rec.id_a,)
            )
            targets_b = (
                resolve_redirect(rec.id_b, batch_redirs)
                if rec.id_b in batch_redirs
                else (rec.id_b,)
            )
            live_a = tuple(t for t in targets_a if t in self.live_items)
            is_cross_pool = pool_for_item_id(rec.id_b) is not self.pool
            live_b = (
                (rec.id_b,)
                if is_cross_pool
                else tuple(t for t in targets_b if t in self.live_items)
            )
            if not live_a or not live_b:
                rebuilt[(rec.id_a, rec.id_b)] = rec
                continue
            if set(live_a) == set(live_b):
                if item_rel_path(rec.id_a) in self.before_files and (
                    is_cross_pool or item_rel_path(rec.id_b) in self.before_files
                ):
                    self.add_resolved(rec.id_a, rec.id_b)
                self.conflicts_resolved += 1
                continue
            if rec.id_a not in batch_redirs:
                self.track_read(item_rel_path(rec.id_a))
            if rec.id_b not in batch_redirs:
                if is_cross_pool:
                    self._track_synced_partner(rec.id_b)
                else:
                    self.track_read(item_rel_path(rec.id_b))
            for xa, xb in itertools.product(live_a, live_b):
                if xa == xb:
                    continue
                new_pair = canonical_conflict_pair(xa, xb)
                if new_pair in self._resolved_conflicts:
                    continue
                if new_pair in rebuilt:
                    if is_cross_pool:
                        live_s = self.synced_items.get(new_pair[1])
                        cur = rebuilt[new_pair]
                        if (
                            live_s is not None
                            and rec.rev_b == live_s.revision.sha256
                            and cur.rev_b != live_s.revision.sha256
                        ):
                            rebuilt[new_pair] = replace(
                                cur,
                                rev_b=rec.rev_b,
                                status=rec.status,
                                partner_snapshot=rec.partner_snapshot,
                            )
                    continue
                rev_a = hashlib.sha256(self.item_bytes[new_pair[0]]).hexdigest()
                if is_cross_pool:
                    rev_b = rec.rev_b
                    snap = rec.partner_snapshot
                else:
                    rev_b = hashlib.sha256(self.item_bytes[new_pair[1]]).hexdigest()
                    snap = None
                rebuilt[new_pair] = ConflictRecord(
                    id_a=new_pair[0],
                    id_b=new_pair[1],
                    rev_a=rev_a,
                    rev_b=rev_b,
                    noted_at=rec.noted_at,
                    recheck_after=rec.recheck_after,
                    status=rec.status,
                    partner_snapshot=snap,
                )

        self.conflicts = rebuilt

    def finalize(self, mark_checked_channel: str | None) -> CompiledCompactorPlan:
        self._reconcile_conflicts()
        if mark_checked_channel is not None and mark_checked_channel in self.channels:
            self.channels[mark_checked_channel].checked = self.today

        after_files: dict[str, bytes] = dict(self.before_files)
        for iid in self.deleted_ids:
            after_files.pop(item_rel_path(iid), None)
        for slug in self.channels_deleted:
            after_files.pop(channel_rel_path(slug), None)
        for iid, raw in self.item_bytes.items():
            after_files[item_rel_path(iid)] = raw
        for slug, ch in sorted(self.channels.items()):
            after_files[channel_rel_path(slug)] = format_channel(
                ch.slug,
                ch.label,
                ch.scan,
                ch.checked,
                sorted(ch.members, key=item_sort_key),
                pool=self.pool,
            ).encode("utf-8")

        c_rel = f"{V3_DIRNAME}/{CONFLICTS_FILENAME}"
        if c_rel in self.before_files or self.conflicts:
            after_files[c_rel] = format_conflicts_json(
                list(self.conflicts.values())
            ).encode("utf-8")
            self.track_read(c_rel)
        r_rel = f"{V3_DIRNAME}/{REDIRECTS_FILENAME}"
        if r_rel in self.before_files or self.redirects:
            after_files[r_rel] = format_redirects(self.redirects).encode("utf-8")
            self.track_read(r_rel)

        file_ops: list[FileOp] = []
        for rel in sorted(set(self.before_files) | set(after_files)):
            old_raw, new_raw = self.before_files.get(rel), after_files.get(rel)
            if old_raw == new_raw:
                continue
            self.track_read(rel)
            file_ops.append(
                FileOp(
                    rel_path=rel,
                    content=new_raw,
                    create_only=(
                        old_raw is None
                        and new_raw is not None
                        and rel.startswith(f"{V3_DIRNAME}/{ITEMS_DIRNAME}/")
                    ),
                )
            )
        return CompiledCompactorPlan(
            ops=tuple(file_ops),
            read_deps=self.read_deps,
            synced_read_deps=self.synced_read_deps,
            resolved_pairs=tuple(self.resolved_pairs),
            created_ids=tuple(self.created_ids),
            deleted_ids=tuple(self.deleted_ids),
            deleted_reasons=tuple(self.deleted_reasons),
            filed_ids=tuple(self.filed_ids),
            merged_pairs=tuple(self.merged_pairs),
            discarded_buffer_ids=tuple(self.discarded_buffer),
            channels_deleted=tuple(self.channels_deleted),
            conflicts_resolved=self.conflicts_resolved,
        )
