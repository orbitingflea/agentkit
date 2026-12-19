"""Pre-commit gates for `publish()`: delta H1–H5 lint, append-only redirects, and H7 conflicts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from agentkit.memory import (
    CONFLICTS_FILENAME,
    ITEMS_DIRNAME,
    REDIRECTS_FILENAME,
    V3_DIRNAME,
    GateError,
    LintIssue,
    Pool,
    ValidationError,
)
from agentkit.memory._conflicts import (
    ConflictRecord,
    RedirectEntry,
    canonical_conflict_pair,
    parse_conflicts_json,
    parse_redirects_text,
    resolve_redirect,
)
from agentkit.memory._ids import pool_for_item_id
from agentkit.memory._lint import _dummy_rev, lint_virtual_pool
from agentkit.memory._locks import sha256_bytes
from agentkit.memory._source import (
    SourceReceipt,
    find_valid_receipt,
    load_receipts,
    parse_source_ref,
)
from agentkit.memory._store import item_rel_path, parse_item_text


def item_is_all_legacy(raw: bytes | None, *, pool: Pool, item_id: str) -> bool:
    """Return True iff `raw` parses as an item whose `sources` are all `legacy:`."""
    if raw is None:
        return False
    try:
        item = parse_item_text(
            raw.decode("utf-8"),
            pool=pool,
            expected_id=item_id,
            path=Path(item_rel_path(item_id)),
            revision=_dummy_rev(raw),
        )
    except (UnicodeDecodeError, ValidationError):
        return False
    if not item.sources:
        return False
    for src in item.sources:
        try:
            if not parse_source_ref(src).is_legacy:
                return False
        except ValidationError:
            return False
    return True


def _receipt_is_non_legacy(
    rec: SourceReceipt,
    raw: bytes | None,
    *,
    pool: Pool,
    item_id: str,
) -> bool:
    try:
        if parse_source_ref(rec.source_ref).is_legacy:
            return False
    except ValidationError:
        return False
    return raw is None or not item_is_all_legacy(raw, pool=pool, item_id=item_id)


def select_blocking_lint_issues(
    *,
    pool: Pool,
    before_files: Mapping[str, bytes],
    after_files: Mapping[str, bytes],
    touched_rels: Sequence[str],
    allow_legacy_sources: bool,
) -> list[LintIssue]:
    """Return lint issues on touched files plus any newly introduced pool issues (`after - before`)."""
    touched_labels = {f"{pool.value}/{rel}" for rel in touched_rels}
    _, before_issues = lint_virtual_pool(
        pool,
        before_files,
        allow_legacy_sources=allow_legacy_sources,
    )
    _, after_issues = lint_virtual_pool(
        pool,
        after_files,
        allow_legacy_sources=allow_legacy_sources,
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
    try:
        return parse_redirects_text(before_raw.decode("utf-8"), pool=pool)
    except (UnicodeDecodeError, ValidationError):
        pass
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


def evaluate_conflict_gate(
    *,
    pool: Pool,
    before_files: Mapping[str, bytes],
    after_files: Mapping[str, bytes],
    synced_live_revs: Mapping[str, str],
    synced_redirects: Mapping[str, RedirectEntry],
    receipt_log: Path | None,
    resolved_pairs: Sequence[tuple[str, str]],
    synced_files: Mapping[str, bytes],
    synced_loaded: bool,
) -> None:
    """Enforce H7 state-diff conflict gate (Path A unchanged vs Path B verified receipts)."""
    conflicts_rel = f"{V3_DIRNAME}/{CONFLICTS_FILENAME}"
    before_raw = before_files.get(conflicts_rel)
    after_raw = after_files.get(conflicts_rel)
    before_conflicts = (
        parse_conflicts_json(before_raw.decode("utf-8"), pool=pool)
        if before_raw is not None
        else ()
    )
    after_conflicts = (
        parse_conflicts_json(after_raw.decode("utf-8"), pool=pool)
        if after_raw is not None
        else ()
    )
    after_by_pair: dict[tuple[str, str], ConflictRecord] = {
        (rec.id_a, rec.id_b): rec for rec in after_conflicts
    }
    receipts = load_receipts(receipt_log)
    seen_pairs: set[tuple[str, str]] = set()

    def _find_direct_receipt(
        id_y: str,
        revs_y: Sequence[str],
    ) -> SourceReceipt | None:
        for rev in revs_y:
            rec_y = find_valid_receipt(receipts, item_id=id_y, item_rev=rev)
            if rec_y is not None:
                return rec_y
        return None

    def _verify_conflict_receipts(
        id_x: str,
        rev_x: str,
        id_y: str,
        rev_y: str,
        reason: str,
        *,
        x_before_bytes: bytes | None,
        x_after_bytes: bytes | None,
        y_before_bytes: bytes | None,
        y_after_bytes: bytes | None,
        y_survives: bool,
        alt_direct_rev_y: str | None = None,
        redirect_targets_y: Sequence[tuple[str, str]] = (),
        redirect_missing_y: Sequence[str] = (),
        orphaned_synced_partner: bool = False,
        allow_orphaned_closeout: bool = False,
    ) -> None:
        rec_x = find_valid_receipt(receipts, item_id=id_x, item_rev=rev_x)
        x_is_legacy = item_is_all_legacy(x_before_bytes, pool=pool, item_id=id_x)
        if redirect_targets_y and not redirect_missing_y:
            found_targets: list[tuple[str, SourceReceipt]] = []
            missing_targets: list[str] = []
            for tid, trev in redirect_targets_y:
                trec = find_valid_receipt(receipts, item_id=tid, item_rev=trev)
                if trec is None:
                    missing_targets.append(f"{tid}@{trev[:12]}")
                else:
                    found_targets.append((tid, trec))
            if rec_x is not None and not missing_targets:
                return
            if (
                rec_x is None
                and not missing_targets
                and x_after_bytes is None
                and x_is_legacy
                and all(
                    _receipt_is_non_legacy(
                        trec,
                        synced_files.get(item_rel_path(tid)),
                        pool=Pool.SYNCED,
                        item_id=tid,
                    )
                    for tid, trec in found_targets
                )
            ):
                return
            missing: list[str] = []
            if rec_x is None:
                missing.append(f"{id_x}@{rev_x[:12]}")
            missing.extend(missing_targets)
            raise GateError(
                f"H7 conflict gate blocked ({reason}): missing tool-issued source receipt(s) "
                f"for {', '.join(missing)}"
            )

        direct_revs = (
            (rev_y, alt_direct_rev_y)
            if alt_direct_rev_y is not None and alt_direct_rev_y != rev_y
            else (rev_y,)
        )
        rec_y = _find_direct_receipt(id_y, direct_revs)
        if rec_x is not None and rec_y is not None:
            return

        if orphaned_synced_partner and allow_orphaned_closeout:
            if rec_x is not None:
                return
            if x_is_legacy and (
                x_after_bytes is None
                or (x_before_bytes is not None and x_after_bytes == x_before_bytes)
            ):
                return
            raise GateError(
                f"H7 conflict gate blocked ({reason}): missing tool-issued source receipt(s) "
                f"for {id_x}@{rev_x[:12]}"
            )

        pool_y = pool_for_item_id(id_y)
        if (
            rec_x is None
            and rec_y is not None
            and x_after_bytes is None
            and y_survives
            and x_is_legacy
            and _receipt_is_non_legacy(rec_y, y_before_bytes, pool=pool_y, item_id=id_y)
            and not item_is_all_legacy(y_after_bytes, pool=pool_y, item_id=id_y)
        ):
            return
        if (
            rec_x is not None
            and rec_y is None
            and pool_y is pool
            and not y_survives
            and x_after_bytes is not None
            and item_is_all_legacy(y_before_bytes, pool=pool_y, item_id=id_y)
            and _receipt_is_non_legacy(rec_x, x_before_bytes, pool=pool, item_id=id_x)
            and not item_is_all_legacy(x_after_bytes, pool=pool, item_id=id_x)
        ):
            return

        missing = []
        if rec_x is None:
            missing.append(f"{id_x}@{rev_x[:12]}")
        if rec_y is None:
            missing.append(f"{id_y}@{rev_y[:12]}")
        raise GateError(
            f"H7 conflict gate blocked ({reason}): missing tool-issued source receipt(s) "
            f"for {', '.join(missing)}"
        )

    for rec in before_conflicts:
        pair = (rec.id_a, rec.id_b)
        after_rec = after_by_pair.get(pair)
        a_rel = item_rel_path(rec.id_a)
        b_rel = item_rel_path(rec.id_b)
        a_before_bytes = before_files.get(a_rel)
        a_after_bytes = after_files.get(a_rel)
        a_before = sha256_bytes(a_before_bytes)
        a_after = sha256_bytes(a_after_bytes)
        same_pool_b = pool_for_item_id(rec.id_b) is pool
        if same_pool_b:
            b_before_bytes = before_files.get(b_rel)
            b_after_bytes = after_files.get(b_rel)
            b_before = sha256_bytes(b_before_bytes)
            b_after = sha256_bytes(b_after_bytes)
            b_unchanged = b_before is not None and b_before == b_after
            rev_b_check = b_before or rec.rev_b
            b_survives = b_after_bytes is not None
        else:
            b_before_bytes = synced_files.get(b_rel)
            b_after_bytes = b_before_bytes
            b_unchanged = True
            rev_b_check = rec.rev_b
            b_survives = rec.id_b in synced_live_revs

        if (
            after_rec is not None
            and after_rec.rev_a == rec.rev_a
            and after_rec.rev_b == rec.rev_b
            and after_rec.partner_snapshot == rec.partner_snapshot
            and a_before is not None
            and a_before == a_after
            and b_unchanged
        ):
            continue
        rev_a_check = a_before or rec.rev_a
        alt_direct_rev_y: str | None = None
        redirect_targets_y: list[tuple[str, str]] = []
        redirect_missing_y: list[str] = []
        orphaned_synced = False
        if not same_pool_b:
            live_b = synced_live_revs.get(rec.id_b)
            if live_b is not None and live_b != rev_b_check:
                alt_direct_rev_y = live_b
            redir_ok = True
            try:
                redir_targets = resolve_redirect(rec.id_b, synced_redirects)
            except ValidationError:
                redir_targets = ()
                redir_ok = False
            for target_id in redir_targets:
                target_rev = synced_live_revs.get(target_id)
                if target_rev is not None:
                    redirect_targets_y.append((target_id, target_rev))
                else:
                    redirect_missing_y.append(target_id)
            orphaned_synced = (
                synced_loaded and redir_ok and live_b is None and not redirect_targets_y
            )
        _verify_conflict_receipts(
            rec.id_a,
            rev_a_check,
            rec.id_b,
            rev_b_check,
            f"unresolved conflict ({rec.id_a}, {rec.id_b})",
            x_before_bytes=a_before_bytes,
            x_after_bytes=a_after_bytes,
            y_before_bytes=b_before_bytes,
            y_after_bytes=b_after_bytes,
            y_survives=b_survives,
            alt_direct_rev_y=alt_direct_rev_y,
            redirect_targets_y=redirect_targets_y,
            redirect_missing_y=redirect_missing_y,
            orphaned_synced_partner=orphaned_synced,
            allow_orphaned_closeout=(after_rec is None),
        )
        seen_pairs.add(pair)

    for raw_x, raw_y in resolved_pairs:
        id_a, id_b = canonical_conflict_pair(raw_x, raw_y)
        if (id_a, id_b) in seen_pairs:
            continue
        a_rel = item_rel_path(id_a)
        b_rel = item_rel_path(id_b)
        a_before_bytes = before_files.get(a_rel)
        a_after_bytes = after_files.get(a_rel)
        rev_a = sha256_bytes(a_before_bytes)
        if rev_a is None:
            raise GateError(f"H7 resolved_pairs item {id_a} missing in pre-op state")
        same_pool_b = pool_for_item_id(id_b) is pool
        if same_pool_b:
            b_before_bytes = before_files.get(b_rel)
            b_after_bytes = after_files.get(b_rel)
            rev_b = sha256_bytes(b_before_bytes)
            b_survives = b_after_bytes is not None
        else:
            b_before_bytes = synced_files.get(b_rel)
            b_after_bytes = b_before_bytes
            rev_b = synced_live_revs.get(id_b)
            b_survives = rev_b is not None
        if rev_b is None:
            raise GateError(f"H7 resolved_pairs item {id_b} missing in pre-op state")
        _verify_conflict_receipts(
            id_a,
            rev_a,
            id_b,
            rev_b,
            f"newly discovered conflict ({id_a}, {id_b})",
            x_before_bytes=a_before_bytes,
            x_after_bytes=a_after_bytes,
            y_before_bytes=b_before_bytes,
            y_after_bytes=b_after_bytes,
            y_survives=b_survives,
        )
        seen_pairs.add((id_a, id_b))
