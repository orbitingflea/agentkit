"""Pre-commit gates for `publish()`: delta H1–H5 lint, append-only redirects, and H7 conflicts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from agentkit.memory._conflicts import (
    ConflictRecord,
    RedirectEntry,
    canonical_conflict_pair,
    parse_conflicts_json,
    parse_redirects_text,
    resolve_redirect,
)
from agentkit.memory._ids import pool_for_item_id
from agentkit.memory._lint import (
    _DEFAULT_FORBIDDEN_PATTERNS,
    _ChannelLintCacheEntry,
    _ItemLintCacheEntry,
    _lint_single_channel,
    _lint_virtual_pool_impl,
    _raw_bytes_may_have_synced_h5,
    snapshot_pool_v3_files,
)
from agentkit.memory._locks import sha256_bytes
from agentkit.memory._source import (
    SourceReceipt,
    find_valid_receipt,
    load_receipts,
    parse_source_ref,
)
from agentkit.memory._store import item_rel_path, parse_item_text, verify_v3_store
from agentkit.memory._types import (
    CHANNELS_DIRNAME,
    CONFLICTS_FILENAME,
    ITEMS_DIRNAME,
    REDIRECTS_FILENAME,
    V3_DIRNAME,
    AgentKitMemoryError,
    GateError,
    LintIssue,
    Pool,
    RevisionMarker,
    ValidationError,
)

_VIRTUAL_PATH: Path = Path()
_VIRTUAL_REVISION: RevisionMarker = RevisionMarker("")


def _is_all_legacy(raw: bytes | None, item_id: str) -> bool:
    """Return True iff `raw` parses as an item whose `sources` are all `legacy:`."""
    if raw is None:
        return False
    try:
        item = parse_item_text(
            raw.decode("utf-8"),
            pool=pool_for_item_id(item_id),
            expected_id=item_id,
            path=_VIRTUAL_PATH,
            revision=_VIRTUAL_REVISION,
        )
        return all(parse_source_ref(src).is_legacy for src in item.sources)
    except (UnicodeDecodeError, ValidationError):
        return False


@dataclass(frozen=True, slots=True)
class _Side:
    """One card of a conflict pair: its bytes around the write, and its source receipt."""

    item_id: str
    rev: str
    before: bytes | None
    after: bytes | None
    receipt: SourceReceipt | None

    def may_retire_for(self, winner: _Side) -> bool:
        """Return True for a legacy card deleted in favor of a card with a real source."""
        return (
            self.after is None
            and _is_all_legacy(self.before, self.item_id)
            and winner.receipt is not None
            and not parse_source_ref(winner.receipt.source_ref).is_legacy
            and winner.after is not None
            and not _is_all_legacy(winner.before, winner.item_id)
            and not _is_all_legacy(winner.after, winner.item_id)
        )


def _require_receipts(card: _Side, partners: Sequence[_Side], reason: str) -> None:
    """Refuse a conflict edit unless each card has a receipt or may retire without one."""
    missing = [p for p in partners if p.receipt is None]
    if card.receipt is None:
        if partners and all(card.may_retire_for(p) for p in partners):
            return
        missing.insert(0, card)
    elif all(p.may_retire_for(card) for p in missing):
        return
    raise GateError(
        f"H7 conflict gate blocked ({reason}): missing tool-issued source receipt(s) "
        f"for {', '.join(f'{m.item_id}@{m.rev[:12]}' for m in missing)}"
    )


def _collect_changed_reference_ids(
    pool: Pool,
    before_files: Mapping[str, bytes],
    after_files: Mapping[str, bytes],
    touched_set: frozenset[str],
    changed_channels: Sequence[str],
    channel_memo: dict[tuple[str, bytes], _ChannelLintCacheEntry],
) -> set[str]:
    needed: set[str] = set()
    prefix_channels_len = len(f"{V3_DIRNAME}/{CHANNELS_DIRNAME}/")
    forbidden = _DEFAULT_FORBIDDEN_PATTERNS if pool is Pool.SYNCED else ()

    for rel in changed_channels:
        sub = rel[prefix_channels_len:]
        if "/" in sub or not sub.endswith(".md"):
            continue
        for snap in (after_files, before_files):
            raw = snap.get(rel)
            if raw is None:
                continue
            key = (rel, raw)
            entry = channel_memo.get(key)
            if entry is None:
                entry = _lint_single_channel(pool, rel, sub, raw, forbidden=forbidden)
                channel_memo[key] = entry
            ch = entry[0]
            if ch is not None:
                needed.update(ch.members)

    conflicts_rel = f"{V3_DIRNAME}/{CONFLICTS_FILENAME}"
    if conflicts_rel in touched_set or before_files.get(
        conflicts_rel
    ) != after_files.get(conflicts_rel):
        for snap in (after_files, before_files):
            raw = snap.get(conflicts_rel)
            if raw is None:
                continue
            try:
                recs = parse_conflicts_json(raw.decode("utf-8"), pool=pool)
            except (UnicodeDecodeError, ValidationError):
                continue
            for rec in recs:
                if pool_for_item_id(rec.id_a) is pool:
                    needed.add(rec.id_a)
                if pool_for_item_id(rec.id_b) is pool:
                    needed.add(rec.id_b)

    redirects_rel = f"{V3_DIRNAME}/{REDIRECTS_FILENAME}"
    if redirects_rel in touched_set or before_files.get(
        redirects_rel
    ) != after_files.get(redirects_rel):
        for snap in (after_files, before_files):
            raw = snap.get(redirects_rel)
            if raw is None:
                continue
            try:
                entries = parse_redirects_text(raw.decode("utf-8"), pool=pool)
            except (UnicodeDecodeError, ValidationError):
                continue
            for entry in entries:
                needed.add(entry.old_id)

    return needed


def select_blocking_lint_issues(
    *,
    pool: Pool,
    before_files: Mapping[str, bytes],
    after_files: Mapping[str, bytes],
    touched_rels: Sequence[str],
    allow_legacy_sources: bool,
) -> list[LintIssue]:
    """Return lint issues on touched files plus any newly introduced pool issues (`after - before`)."""
    touched_set = frozenset(touched_rels)
    item_prefix = f"{V3_DIRNAME}/{ITEMS_DIRNAME}/"
    channel_prefix = f"{V3_DIRNAME}/{CHANNELS_DIRNAME}/"
    item_prefix_len = len(item_prefix)
    check_synced_h5 = pool is Pool.SYNCED
    forbidden_legacy: set[str] | None = (
        None
        if allow_legacy_sources
        else {rel for rel in touched_set if rel.startswith(item_prefix)}
    )
    changed_channels: list[str] = []
    stable_item_rels: list[tuple[str, str | None]] = []

    for rel, raw in after_files.items():
        if rel.startswith(item_prefix):
            unchanged = before_files.get(rel) == raw
            if not unchanged and forbidden_legacy is not None:
                forbidden_legacy.add(rel)
            if unchanged and rel not in touched_set:
                sub = rel[item_prefix_len:]
                if "/" not in sub and sub.endswith(".md"):
                    if check_synced_h5 and _raw_bytes_may_have_synced_h5(raw):
                        continue
                    stable_item_rels.append((rel, sub[:-3]))
                else:
                    stable_item_rels.append((rel, None))
        elif rel.startswith(channel_prefix) and (
            rel in touched_set or before_files.get(rel) != raw
        ):
            changed_channels.append(rel)

    for rel in before_files.keys() - after_files.keys():
        if rel.startswith(channel_prefix):
            changed_channels.append(rel)

    legacy_forbidden_rels = (
        None if forbidden_legacy is None else frozenset(forbidden_legacy)
    )
    item_memo: dict[tuple[str, bytes, bool], _ItemLintCacheEntry] = {}
    channel_memo: dict[tuple[str, bytes], _ChannelLintCacheEntry] = {}
    needed_own_ids = _collect_changed_reference_ids(
        pool, before_files, after_files, touched_set, changed_channels, channel_memo
    )
    skip_item_rels = frozenset(
        rel for rel, iid in stable_item_rels if iid is None or iid not in needed_own_ids
    )

    _, after_issues = _lint_virtual_pool_impl(
        pool,
        after_files,
        allow_legacy_sources=allow_legacy_sources,
        legacy_forbidden_rels=legacy_forbidden_rels,
        skip_item_rels=skip_item_rels,
        item_memo=item_memo,
        channel_memo=channel_memo,
    )
    if not after_issues:
        return []
    touched_labels = {f"{pool.value}/{rel}" for rel in touched_set}
    _, before_issues = _lint_virtual_pool_impl(
        pool,
        before_files,
        allow_legacy_sources=allow_legacy_sources,
        legacy_forbidden_rels=legacy_forbidden_rels,
        skip_item_rels=skip_item_rels,
        item_memo=item_memo,
        channel_memo=channel_memo,
    )
    before_counts = Counter(before_issues)
    blocking: list[LintIssue] = []
    for issue in after_issues:
        if issue.file in touched_labels or (
            pool is Pool.SYNCED and issue.message.startswith("H5 ")
        ):
            blocking.append(issue)
        elif before_counts[issue] > 0:
            before_counts[issue] -= 1
        else:
            blocking.append(issue)
    return blocking


def _extract_valid_before_redirects(
    before_raw: bytes, pool: Pool
) -> tuple[RedirectEntry, ...]:
    valid: list[RedirectEntry] = []
    seen_old: set[str] = set()
    for line in before_raw.decode("utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            entries = parse_redirects_text(line + "\n", pool=pool)
        except ValidationError:
            continue
        for entry in entries:
            if entry.old_id not in seen_old:
                seen_old.add(entry.old_id)
                valid.append(entry)
    return tuple(valid)


def validate_redirects_transition(
    pool: Pool,
    before_files: Mapping[str, bytes],
    after_files: Mapping[str, bytes],
) -> None:
    """Enforce permanent append-only `redirects.tsv` and require live targets for new entries."""
    redir_rel = f"{V3_DIRNAME}/{REDIRECTS_FILENAME}"
    before_raw = before_files.get(redir_rel)
    after_raw = after_files.get(redir_rel)
    if before_raw == after_raw:
        return
    before_entries = (
        _extract_valid_before_redirects(before_raw, pool)
        if before_raw is not None
        else ()
    )
    after_entries = (
        parse_redirects_text(after_raw.decode("utf-8"), pool=pool)
        if after_raw is not None
        else ()
    )
    if (
        len(after_entries) < len(before_entries)
        or after_entries[: len(before_entries)] != before_entries
    ):
        raise GateError(
            "redirects.tsv is permanent and append-only: existing entries cannot be "
            "deleted, modified, or reordered"
        )
    after_by_old = {e.old_id: e for e in after_entries}
    prefix = f"{V3_DIRNAME}/{ITEMS_DIRNAME}/"
    after_item_ids = {
        rel[len(prefix) : -3]
        for rel in after_files
        if rel.startswith(prefix) and rel.endswith(".md")
    }
    for entry in after_entries[len(before_entries) :]:
        targets = resolve_redirect(entry.old_id, after_by_old)
        missing = [t for t in targets if t not in after_item_ids]
        if missing:
            raise GateError(
                f"new redirect for {entry.old_id} targets missing item(s): {', '.join(missing)}"
            )


@dataclass(frozen=True, slots=True)
class _SyncedSnapshot:
    """Lazy per-call synced-pool state loaded only when H7 reads synced data."""

    files: Mapping[str, bytes]
    redirects: Mapping[str, RedirectEntry]
    loaded: bool


def _load_synced_snapshot(synced_root: Path | None) -> _SyncedSnapshot:
    """Load synced pool files and redirects once for cross-pool conflict checks."""
    if synced_root is None:
        return _SyncedSnapshot(files={}, redirects={}, loaded=False)
    s_files, s_fs_issues = snapshot_pool_v3_files(synced_root, Pool.SYNCED)
    try:
        verify_v3_store(synced_root, Pool.SYNCED)
        synced_loaded = not s_fs_issues
    except (AgentKitMemoryError, OSError):
        synced_loaded = False
    synced_redirects: dict[str, RedirectEntry] = {}
    s_redir_raw = s_files.get(f"{V3_DIRNAME}/{REDIRECTS_FILENAME}")
    if s_redir_raw is not None:
        try:
            synced_redirects = {
                e.old_id: e
                for e in parse_redirects_text(
                    s_redir_raw.decode("utf-8"), pool=Pool.SYNCED
                )
            }
        except (UnicodeDecodeError, ValidationError):
            synced_loaded = False
    return _SyncedSnapshot(
        files=s_files, redirects=synced_redirects, loaded=synced_loaded
    )


def evaluate_conflict_gate(
    *,
    pool: Pool,
    before_files: Mapping[str, bytes],
    after_files: Mapping[str, bytes],
    receipt_log: Path | None,
    resolved_pairs: Sequence[tuple[str, str]],
    synced_root: Path | None = None,
) -> None:
    """Enforce H7: a conflict stays as it was, or each of its cards has a receipt."""
    receipts = load_receipts(receipt_log)
    synced_snap: _SyncedSnapshot | None = None

    def get_synced() -> _SyncedSnapshot:
        nonlocal synced_snap
        if synced_snap is None:
            synced_snap = _load_synced_snapshot(
                synced_root if pool is Pool.LOCAL else None
            )
        return synced_snap

    def conflicts(files: Mapping[str, bytes]) -> tuple[ConflictRecord, ...]:
        raw = files.get(f"{V3_DIRNAME}/{CONFLICTS_FILENAME}")
        return () if raw is None else parse_conflicts_json(raw.decode(), pool=pool)

    def side(item_id: str, recorded_rev: str = "") -> _Side:
        """Read one card and match a receipt for its live revision, or recorded when absent."""
        rel = item_rel_path(item_id)
        is_own = pool_for_item_id(item_id) is pool
        before = (before_files if is_own else get_synced().files).get(rel)
        rev = sha256_bytes(before) or recorded_rev
        receipt = (
            find_valid_receipt(receipts, item_id=item_id, item_rev=rev) if rev else None
        )
        return _Side(
            item_id=item_id,
            rev=rev,
            before=before,
            after=after_files.get(rel) if is_own else before,
            receipt=receipt,
        )

    after_by_pair = {(rec.id_a, rec.id_b): rec for rec in conflicts(after_files)}
    checked: set[tuple[str, str]] = set()
    for rec in conflicts(before_files):
        pair = (rec.id_a, rec.id_b)
        after_rec = after_by_pair.get(pair)
        card, partner = side(rec.id_a, rec.rev_a), side(rec.id_b, rec.rev_b)
        is_cross_pool = pool_for_item_id(rec.id_b) is not pool
        if (
            after_rec is not None
            and (after_rec.rev_a, after_rec.rev_b) == (rec.rev_a, rec.rev_b)
            and after_rec.partner_snapshot == rec.partner_snapshot
            and card.before is not None
            and card.before == card.after
            and (is_cross_pool or partner.before is not None)
            and partner.before == partner.after
        ):
            continue
        checked.add(pair)
        partners = [partner]
        if is_cross_pool:
            synced = get_synced()
            try:
                targets = [
                    side(t) for t in resolve_redirect(rec.id_b, synced.redirects)
                ]
                is_resolved = synced.loaded
            except ValidationError:
                targets, is_resolved = [], False
            if targets and all(t.before is not None for t in targets):
                partners = targets
            elif (
                is_resolved
                and after_rec is None
                and partner.before is None
                and not any(t.before is not None for t in targets)
            ):
                # The synced card is gone, so only the local card can have a receipt.
                if card.after in (None, card.before) and _is_all_legacy(
                    card.before, card.item_id
                ):
                    continue
                partners = []
        _require_receipts(
            card, partners, f"unresolved conflict ({rec.id_a}, {rec.id_b})"
        )

    for pair in dict.fromkeys(canonical_conflict_pair(x, y) for x, y in resolved_pairs):
        if pair in checked:
            continue
        if pool_for_item_id(pair[0]) is not pool:
            raise GateError(f"H7 resolved pair {pair} is not in the {pool.value} pool")
        card, partner = side(pair[0]), side(pair[1])
        for s in (card, partner):
            if s.before is None:
                raise GateError(
                    f"H7 resolved_pairs item {s.item_id} missing in pre-op state"
                )
        _require_receipts(
            card, [partner], f"newly discovered conflict ({pair[0]}, {pair[1]})"
        )
