"""Two-step L0 buffer Compactor wake: triage to target channels then absorb independently."""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentkit._markdown import render
from agentkit.memory import (
    ConflictError,
    HostConfig,
    Pool,
    RunnerFn,
    SeatProfile,
    ValidationError,
)
from agentkit.memory._compactor_context import (
    RunAccumulator,
    build_pool_routing_lines,
    load_pool_snapshot,
    make_aux_seen,
    paginate_next_channel_slice,
    record_compactor_notes,
    record_plan_telemetry,
    record_shown_aux,
)
from agentkit.memory._compactor_exec import (
    TurnLoopState,
    execute_slice_commit,
    run_verified_compactor_turn,
)
from agentkit.memory._compactor_ops import (
    compile_compactor_operations,
    parse_triage_discard,
    validate_triage_reply,
)
from agentkit.memory._compactor_scheduler import (
    CompactorState,
    CompactorUnit,
    record_buffer_item_failure,
    save_compactor_state,
)
from agentkit.memory._compactor_slice import (
    format_conflict_line,
    format_item_card,
    paginate_compactor_slices,
)
from agentkit.memory._ids import item_sort_key
from agentkit.memory._prompts import COMPACTOR_OPERATING_GUIDE
from agentkit.memory._publish import PublishRequest, publish
from agentkit.memory._quota import is_outage_error_kind
from agentkit.memory._runners import _scrub_secret_text
from agentkit.memory._selector_format import _est_tokens

_MAX_BUFFER_PAGES = 256


def _merge_triage_and_direct_ops(
    create_ch_ops: list[dict[str, Any]],
    direct_ops: list[Any],
    discard_entries: list[tuple[str, str]],
) -> list[Any]:
    seen_ch: set[str] = set()
    merged: list[Any] = []
    for op in create_ch_ops:
        slug = str(op.get("slug") or "").strip()
        if slug and slug not in seen_ch:
            seen_ch.add(slug)
            merged.append(op)
    deleted_by_direct: set[str] = set()
    for op in direct_ops:
        if isinstance(op, Mapping):
            kind = op.get("op")
            if kind == "create_channel":
                slug = str(op.get("slug") or "").strip()
                if slug in seen_ch:
                    continue
                if slug:
                    seen_ch.add(slug)
            elif kind == "delete_item" and isinstance(op.get("id"), str):
                deleted_by_direct.add(op["id"].strip())
            elif kind == "merge" and isinstance(op.get("source_ids"), list):
                for sid in op["source_ids"]:
                    if isinstance(sid, str):
                        deleted_by_direct.add(sid.strip())
        merged.append(op)
    seen_disc: set[str] = set()
    for did, reason in discard_entries:
        if did not in deleted_by_direct and did not in seen_disc:
            seen_disc.add(did)
            merged.append({"op": "delete_item", "id": did, "reason": reason})
    return merged


def _fail_triage_items(
    state_dir: Path,
    pool: Pool,
    state: CompactorState,
    item_ids: Sequence[str],
    now: float,
) -> None:
    for bid in item_ids:
        record_buffer_item_failure(state, bid, now=now)
    state.last_run_at = now
    save_compactor_state(state_dir, pool, state)


def run_buffer_wake(
    *,
    unit: CompactorUnit,
    pool_root: Path,
    synced_root: Path | None,
    state: CompactorState,
    config: HostConfig,
    seat: SeatProfile,
    runner: RunnerFn,
    state_dir: Path,
    now: float,
    max_input_tokens: int | None,
    acc: RunAccumulator,
    repo_root: Path | None = None,
) -> tuple[bool, str | None, str, float | None]:
    """Triage eligible L0 buffered items then absorb each target channel independently."""
    guide_tok = _est_tokens(COMPACTOR_OPERATING_GUIDE) + 64
    snap = load_pool_snapshot(
        pool_root, unit.pool, synced_root=synced_root, state_dir=state_dir
    )
    target_buf_ids = [bid for bid in unit.buffer_ids if bid in snap.items]
    if not target_buf_ids:
        return True, None, "", None

    labels, global_lines = build_pool_routing_lines(snap, state)
    buf_cards = [(bid, format_item_card(snap.items[bid])) for bid in target_buf_ids]
    buf_set = set(target_buf_ids)
    conflict_lines = [
        format_conflict_line(rec)
        for rec in snap.routing.conflicts
        if rec.id_a in buf_set or rec.id_b in buf_set
    ]
    triage_slices = paginate_compactor_slices(
        wake_header=(render("memory/wake#triage", reason=unit.reason)),
        guide_tokens=guide_tok,
        channel_labels=labels,
        global_lines=global_lines,
        conflict_lines=conflict_lines,
        signal_lines=[render("memory/wake#buffer", count=len(target_buf_ids))],
        primary_items=buf_cards,
        max_input_tokens=max_input_tokens,
    )

    assignments: dict[str, list[str]] = {}
    create_ch_ops: list[dict[str, Any]] = []
    discard_entries: list[tuple[str, str]] = []
    direct_ops: list[Any] = []
    direct_resolved: list[Any] = []
    triage_notes: list[object] = []
    triage_secrets: list[str] = []
    backed_off: set[str] = set()

    with tempfile.TemporaryDirectory(prefix="agentkit-memory-triage-") as tmp:
        receipt_log = Path(tmp) / "receipts.jsonl"
        for slc in triage_slices:
            turn_state = TurnLoopState(secrets=list(triage_secrets))
            turn = run_verified_compactor_turn(
                pool=unit.pool,
                pool_root=pool_root,
                synced_root=synced_root,
                slice_text=slc.section_text,
                config=config,
                seat=seat,
                runner=runner,
                state_dir=state_dir,
                receipt_log=receipt_log,
                acc=acc,
                validate_reply=validate_triage_reply,
                turn_state=turn_state,
                max_input_tokens=max_input_tokens,
                repo_root=repo_root,
            )
            if turn.parsed is None:
                if not is_outage_error_kind(turn.error_kind):
                    _fail_triage_items(state_dir, unit.pool, state, slc.item_ids, now)
                return False, turn.error_kind, turn.error_message, turn.retry_after_s
            parsed = turn.parsed
            triage_secrets = turn_state.secrets
            acc.pages_processed += 1
            if isinstance(parsed.get("operations"), list):
                direct_ops.extend(parsed["operations"])
                if isinstance(parsed.get("resolved_pairs"), list):
                    direct_resolved.extend(parsed["resolved_pairs"])
            for nc in parsed.get("new_channels") or []:
                if isinstance(nc, Mapping) and nc.get("slug") and nc.get("label"):
                    create_ch_ops.append(
                        {
                            "op": "create_channel",
                            "slug": nc["slug"],
                            "label": nc["label"],
                            "members": [],
                        }
                    )
            raw_reasons = parsed.get("discard_reasons")
            reason_map = raw_reasons if isinstance(raw_reasons, Mapping) else {}
            for raw_disc in parsed.get("discard_ids") or []:
                item = parse_triage_discard(raw_disc, buf_set, reason_map)
                if item is not None:
                    discard_entries.append(item)
            if parsed.get("notes") is not None:
                triage_notes.append(parsed.get("notes"))
            raw_assign = parsed.get("channel_assignments")
            if isinstance(raw_assign, Mapping):
                for bid, slugs in raw_assign.items():
                    if bid in buf_set and isinstance(slugs, list):
                        clean = list(
                            dict.fromkeys(
                                s.strip()
                                for s in slugs
                                if isinstance(s, str) and s.strip()
                            )
                        )
                        if clean:
                            assignments[bid] = clean[:2]

        combined_ops = _merge_triage_and_direct_ops(
            create_ch_ops, direct_ops, discard_entries
        )
        record_notes = bool(assignments)
        if combined_ops:
            try:
                plan = compile_compactor_operations(
                    pool=unit.pool,
                    routing=snap.routing,
                    items=snap.items,
                    before_files=snap.before_files,
                    operations=combined_ops,
                    declared_resolved_pairs=direct_resolved,
                    synced_items=snap.synced_items,
                    host_tag=config.host.tag,
                    state_dir=state_dir,
                    now_epoch=now,
                )
                if plan.ops:
                    pub = publish(
                        PublishRequest(
                            pool=unit.pool,
                            pool_root=pool_root,
                            state_dir=state_dir,
                            ops=plan.ops,
                            read_deps=plan.read_deps,
                            synced_read_deps=plan.synced_read_deps,
                            synced_root=(
                                synced_root if unit.pool is Pool.LOCAL else None
                            ),
                            receipt_log=receipt_log if receipt_log.exists() else None,
                            resolved_pairs=plan.resolved_pairs,
                            commit_message=f"agentkit-memory: flush {unit.pool.value} L0 buffer",
                            allow_legacy_sources=True,
                            auto_commit=False,
                            auto_push=False,
                        )
                    )
                    record_plan_telemetry(
                        acc,
                        plan,
                        initial_items=snap.items,
                        initial_buffer=set(snap.routing.buffer_ids),
                        state_dir=state_dir,
                        pool=unit.pool,
                        changed_paths=pub.changed_paths,
                        deleted_paths=pub.deleted_paths,
                    )
                record_notes = True
            except (ValidationError, ConflictError) as exc:
                if direct_ops or not assignments:
                    _fail_triage_items(state_dir, unit.pool, state, target_buf_ids, now)
                    kind = (
                        "conflict" if isinstance(exc, ConflictError) else "gate_error"
                    )
                    return (
                        False,
                        kind,
                        _scrub_secret_text(str(exc), triage_secrets),
                        None,
                    )
                record_notes = False
                acc.warnings.append(
                    _scrub_secret_text(f"triage step skipped: {exc}", triage_secrets)
                )
        if record_notes:
            for note in triage_notes:
                record_compactor_notes(acc, note, secrets=triage_secrets)

    by_channel: dict[str, list[str]] = {}
    for bid, slugs in sorted(assignments.items(), key=lambda kv: item_sort_key(kv[0])):
        for slug in slugs:
            bucket = by_channel.setdefault(slug, [])
            if bid not in bucket:
                bucket.append(bid)

    any_failed = False
    last_err_kind: str | None = None
    last_err_msg = ""
    for target_slug in sorted(by_channel):
        assigned_bids = by_channel[target_slug]
        cur_snap = load_pool_snapshot(
            pool_root, unit.pool, synced_root=synced_root, state_dir=state_dir
        )
        if target_slug not in cur_snap.routing.channels:
            for bid in assigned_bids:
                if bid in cur_snap.routing.buffer_ids:
                    record_buffer_item_failure(state, bid, now=now)
                    backed_off.add(bid)
            any_failed = True
            last_err_kind = "validation_error"
            last_err_msg = _scrub_secret_text(
                f"triage assigned unknown channel {target_slug!r}", triage_secrets
            )
            continue
        target_members = set(cur_snap.routing.channels[target_slug].members)
        live_bids = [
            b for b in assigned_bids if b in cur_snap.items and b not in target_members
        ]
        if not live_bids:
            continue
        initial_primary_ids = frozenset(target_members)
        shown_bids: set[str] = set()
        shown_aux = make_aux_seen()
        primary_cursor = ""
        first_page = True
        for _ in range(_MAX_BUFFER_PAGES):
            page_snap = (
                cur_snap
                if first_page
                else load_pool_snapshot(
                    pool_root, unit.pool, synced_root=synced_root, state_dir=state_dir
                )
            )
            first_page = False
            if target_slug not in page_snap.routing.channels:
                break
            p_members = set(page_snap.routing.channels[target_slug].members)
            unabsorbed = [
                b for b in live_bids if b in page_snap.items and b not in p_members
            ]
            if not unabsorbed:
                break
            remaining = [b for b in unabsorbed if b not in shown_bids]
            has_more_primary = any(
                m in page_snap.items
                and (
                    not primary_cursor
                    or item_sort_key(m) > item_sort_key(primary_cursor)
                )
                for m in initial_primary_ids
                if m in p_members
            )
            page_bids = remaining if remaining else unabsorbed
            slc, has_more_aux = paginate_next_channel_slice(
                page_snap,
                slug=target_slug,
                wake_header=(
                    render(
                        "memory/wake#absorb",
                        channel=target_slug,
                        count=len(page_bids),
                        reason=unit.reason,
                    )
                ),
                guide_tokens=guide_tok,
                state=state,
                state_dir=state_dir,
                config=config,
                now=now,
                seen_aux=shown_aux,
                cursor_item_id=primary_cursor,
                max_input_tokens=max_input_tokens,
                extra_buffer_ids=page_bids,
                triage_suggestions=assignments,
            )
            if not remaining and not has_more_primary and not has_more_aux:
                break
            commit_res = execute_slice_commit(
                pool=unit.pool,
                pool_root=pool_root,
                synced_root=synced_root,
                slice_text=slc.section_text,
                snap=page_snap,
                config=config,
                seat=seat,
                runner=runner,
                state_dir=state_dir,
                mark_checked_channel=None,
                commit_message=(
                    f"agentkit-memory: absorb L0 buffer into {unit.pool.value}/{target_slug}"
                ),
                now=now,
                acc=acc,
                max_input_tokens=max_input_tokens,
                repo_root=repo_root,
            )
            if not commit_res.ok:
                any_failed = True
                last_err_kind = commit_res.error_kind
                last_err_msg = commit_res.error_message
                if is_outage_error_kind(commit_res.error_kind):
                    return (
                        False,
                        commit_res.error_kind,
                        commit_res.error_message,
                        commit_res.retry_after_s,
                    )
                for bid in live_bids:
                    if bid not in backed_off:
                        record_buffer_item_failure(state, bid, now=now)
                        backed_off.add(bid)
                break
            acc.pages_processed += 1
            prev_cursor = primary_cursor
            prev_shown = len(shown_bids)
            prev_aux = sum(len(bucket) for bucket in shown_aux)
            record_shown_aux(shown_aux, slc.aux_lines)
            page_bid_set = set(page_bids)
            shown_bids.update(iid for iid in slc.item_ids if iid in page_bid_set)
            if slc.cursor_item_id and (
                not primary_cursor
                or item_sort_key(slc.cursor_item_id) > item_sort_key(primary_cursor)
            ):
                primary_cursor = slc.cursor_item_id
            if (
                primary_cursor == prev_cursor
                and len(shown_bids) == prev_shown
                and sum(len(bucket) for bucket in shown_aux) == prev_aux
            ):
                break

    post_snap = load_pool_snapshot(
        pool_root, unit.pool, synced_root=synced_root, state_dir=state_dir
    )
    post_buffer = set(post_snap.routing.buffer_ids)
    for bid in target_buf_ids:
        if bid not in post_buffer:
            state.buffer_items.pop(bid, None)
        elif bid not in backed_off:
            record_buffer_item_failure(state, bid, now=now)

    state.last_run_at = now
    save_compactor_state(state_dir, unit.pool, state)
    if any_failed and not acc.changed_files and not acc.deleted_files:
        return False, last_err_kind, last_err_msg, None
    return True, None, "", None
