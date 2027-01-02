"""Stateful virtual plan compiler and diff builder for Compactor operations."""

from __future__ import annotations

import datetime
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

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


def sha256_raw(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _pair_key(pair: tuple[str, str]) -> tuple[tuple[int, str], tuple[int, str]]:
    return (item_sort_key(pair[0]), item_sort_key(pair[1]))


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
        self._conflict_origins: dict[tuple[str, str], set[tuple[str, str]]] = {
            pair: {pair} for pair in self.conflicts
        }
        self._migrated_aliases: dict[tuple[str, str], set[tuple[str, str]]] = {}
        self.redirects: list[RedirectEntry] = list(routing.redirects)
        self._batch_redirects: dict[str, RedirectEntry] = {}
        self.existing_redir_olds: set[str] = {r.old_id for r in self.redirects}
        self.initial_buffer: set[str] = set(routing.buffer_ids)
        self.all_seen_ids: set[str] = set(self.live_items) | self.existing_redir_olds
        self.read_deps: dict[str, str | None] = {}
        self.synced_read_deps: dict[str, str | None] = {}
        self.resolved_pairs: list[tuple[str, str]] = []
        self._seen_resolved: set[tuple[str, str]] = set()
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
            self.read_deps[rel] = sha256_raw(raw) if raw is not None else None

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

    def _track_pair_reads(self, pair: tuple[str, str]) -> None:
        for pid in pair:
            if pool_for_item_id(pid) is self.pool:
                self.track_read(item_rel_path(pid))
            elif self.pool is Pool.LOCAL:
                self._track_synced_partner(pid)

    def _batch_targets(self, iid: str) -> tuple[str, ...]:
        return resolve_redirect(iid, self._batch_redirects) or (iid,)

    def _pair_exists_pre_op(self, pair: tuple[str, str]) -> bool:
        return item_rel_path(pair[0]) in self.before_files and (
            item_rel_path(pair[1]) in self.before_files
            if pool_for_item_id(pair[1]) is self.pool
            else pair[1] in self.synced_items
        )

    def _count_resolved_origins(self, origins: set[tuple[str, str]]) -> None:
        remaining = {
            orig
            for cur, origs in self._conflict_origins.items()
            if cur in self.conflicts
            for orig in origs
        }
        self.conflicts_resolved += sum(1 for orig in origins if orig not in remaining)

    def add_resolved(self, id_x: str, id_y: str) -> None:
        pair = canonical_conflict_pair(id_x, id_y)
        if pair not in self._seen_resolved:
            self._seen_resolved.add(pair)
            self.resolved_pairs.append(pair)
        self._track_pair_reads(pair)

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
        prev_raw = self.item_bytes.get(iid)
        raw = format_item(
            iid, kw, summ, srcs, body, as_of=as_of, recorded_at=self.now_iso
        ).encode("utf-8")
        self.item_bytes[iid] = raw
        rev = RevisionMarker(sha256=sha256_raw(raw))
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
        if prev_raw is not None and raw != prev_raw:
            for pair, rec in list(self.conflicts.items()):
                if rec.id_a == iid and rec.rev_a != rev.sha256:
                    self.conflicts[pair] = replace(rec, rev_a=rev.sha256)
                    self._track_pair_reads(pair)
                elif rec.id_b == iid and rec.rev_b != rev.sha256:
                    self.conflicts[pair] = replace(rec, rev_b=rev.sha256)
                    self._track_pair_reads(pair)

    def remove_item(self, iid: str, *, reason: str) -> None:
        self.live_items.pop(iid, None)
        self.item_bytes.pop(iid, None)
        for ch in self.channels.values():
            ch.members.discard(iid)
        if iid not in self.deleted_ids:
            self.deleted_ids.append(iid)
            self.deleted_reasons.append((iid, reason))

    def set_conflict(self, pair: tuple[str, str], record: ConflictRecord) -> None:
        is_new = pair not in self.conflicts
        self.conflicts[pair] = record
        if is_new:
            self._conflict_origins[pair] = {pair}

    def redirect_item(self, old_id: str, new_ids: tuple[str, ...]) -> None:
        if old_id not in self.existing_redir_olds:
            entry = RedirectEntry(old_id=old_id, new_ids=new_ids, date=self.today)
            self.redirects.append(entry)
            self._batch_redirects[old_id] = entry
            self.existing_redir_olds.add(old_id)
        for pair in sorted((p for p in self.conflicts if old_id in p), key=_pair_key):
            rec = self.conflicts[pair]
            other = rec.id_b if rec.id_a == old_id else rec.id_a
            is_cross_pool = pool_for_item_id(other) is not self.pool
            del self.conflicts[pair]
            origins = self._conflict_origins.pop(pair, set())
            if is_cross_pool:
                self._track_synced_partner(other)
            else:
                self.track_read(item_rel_path(other))
            if all(nid == other for nid in new_ids):
                for orig in sorted(origins, key=_pair_key):
                    self.add_resolved(orig[0], orig[1])
                if self._pair_exists_pre_op(pair):
                    self.add_resolved(pair[0], pair[1])
                self._count_resolved_origins(origins)
                continue
            self._migrated_aliases.setdefault(pair, set()).update(origins)
            other_raw = None if is_cross_pool else self.item_bytes.get(other)
            other_rev = (
                sha256_raw(other_raw)
                if other_raw is not None
                else (rec.rev_b if rec.id_b == other else rec.rev_a)
            )
            for nid in new_ids:
                if nid == other:
                    continue
                new_pair = canonical_conflict_pair(nid, other)
                existing = self.conflicts.get(new_pair)
                if existing is not None:
                    self._conflict_origins.setdefault(new_pair, set()).update(origins)
                    live_s = (
                        self.synced_items.get(new_pair[1]) if is_cross_pool else None
                    )
                    if (
                        live_s is not None
                        and rec.rev_b == live_s.revision.sha256
                        and existing.rev_b != live_s.revision.sha256
                    ):
                        self.conflicts[new_pair] = replace(
                            existing,
                            rev_b=rec.rev_b,
                            status=rec.status,
                            partner_snapshot=rec.partner_snapshot,
                        )
                    continue
                nid_rev = sha256_raw(self.item_bytes[nid])
                rev_a, rev_b = (
                    (nid_rev, other_rev) if new_pair[0] == nid else (other_rev, nid_rev)
                )
                self.conflicts[new_pair] = ConflictRecord(
                    id_a=new_pair[0],
                    id_b=new_pair[1],
                    rev_a=rev_a,
                    rev_b=rev_b,
                    noted_at=rec.noted_at,
                    recheck_after=rec.recheck_after,
                    status=rec.status,
                    partner_snapshot=rec.partner_snapshot if is_cross_pool else None,
                )
                self._conflict_origins[new_pair] = set(origins)

    def resolve_conflict(self, raw_a: str, raw_b: str, action: str) -> None:
        id_x = validate_item_id(raw_a)
        id_y = validate_item_id(raw_b)
        if action not in {"keep_a", "keep_b", "dismiss"}:
            raise ValidationError(f"resolve_conflict: invalid action {action!r}")
        pair = canonical_conflict_pair(id_x, id_y)
        if pair in self.conflicts:
            del self.conflicts[pair]
            origins = self._conflict_origins.pop(pair, set())
            self._count_resolved_origins(origins)
            self._track_pair_reads(pair)
            if origins:
                for orig in sorted(origins, key=_pair_key):
                    self.add_resolved(orig[0], orig[1])
                if self._pair_exists_pre_op(pair):
                    self.add_resolved(pair[0], pair[1])
            else:
                self.add_resolved(pair[0], pair[1])
        else:
            target_origins = self._migrated_aliases.get(pair) or {pair}
            for orig in sorted(target_origins, key=_pair_key):
                self.add_resolved(orig[0], orig[1])
            target_pairs = {
                canonical_conflict_pair(tx, ty)
                for tx in self._batch_targets(pair[0])
                for ty in self._batch_targets(pair[1])
                if tx != ty
            }
            migrated = [
                cur
                for cur in sorted(target_pairs, key=_pair_key)
                if cur in self.conflicts
                and (self._conflict_origins.get(cur, set()) & target_origins)
            ]
            if migrated:
                removed: set[tuple[str, str]] = set()
                for cur in migrated:
                    hit = self._conflict_origins[cur] & target_origins
                    removed.update(hit)
                    self._conflict_origins[cur] -= hit
                    if not self._conflict_origins[cur]:
                        del self.conflicts[cur]
                        del self._conflict_origins[cur]
                    if self._pair_exists_pre_op(cur):
                        self.add_resolved(cur[0], cur[1])
                self._count_resolved_origins(removed)
        winner = id_x if action == "keep_a" else (id_y if action == "keep_b" else "")
        loser = id_y if action == "keep_a" else (id_x if action == "keep_b" else "")
        if loser:
            if not self._is_live_winner(winner) and winner in self._batch_redirects:
                targets = self._batch_targets(winner)
                if len(targets) == 1 and targets[0] != loser:
                    winner = targets[0]
                    remapped = canonical_conflict_pair(winner, loser)
                    if self._pair_exists_pre_op(remapped):
                        self.add_resolved(remapped[0], remapped[1])
            if pool_for_item_id(loser) is not self.pool:
                raise ValidationError(
                    f"H5 {self.pool.value} compactor cannot delete {loser}"
                )
            if loser in self._batch_redirects and self._batch_targets(loser) != (
                winner,
            ):
                raise ValidationError(
                    f"resolve_conflict: loser {loser} was redirected; "
                    "resolve the migrated conflict or use dismiss"
                )
            if not self._is_live_winner(winner):
                raise ValidationError(f"resolve_conflict: winner {winner} is missing")
            if loser in self.live_items:
                self.remove_item(loser, reason=f"conflict_resolved:{winner}")
                if loser in self.initial_buffer and loser not in self.discarded_buffer:
                    self.discarded_buffer.append(loser)

    def finalize(self, mark_checked_channel: str | None) -> CompiledCompactorPlan:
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
