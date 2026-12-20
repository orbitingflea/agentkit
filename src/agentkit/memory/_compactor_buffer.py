"""Agentic L0 buffer flush Compactor wake."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from agentkit._markdown import render
from agentkit.memory import HostConfig, Pool, RunnerFn, SeatProfile
from agentkit.memory._compactor_context import (
    RunAccumulator,
    build_pool_routing_lines,
    load_pool_snapshot,
    make_aux_seen,
    paginate_next_slice,
    record_shown_aux,
)
from agentkit.memory._compactor_exec import run_agentic_compactor_slice
from agentkit.memory._compactor_scheduler import (
    CompactorState,
    CompactorUnit,
    record_buffer_item_failure,
    save_compactor_state,
)
from agentkit.memory._compactor_slice import (
    format_conflict_line,
    format_item_card,
)
from agentkit.memory._prompts import COMPACTOR_OPERATING_GUIDE
from agentkit.memory._quota import is_outage_error_kind
from agentkit.memory._selector_format import _est_tokens

_MAX_BUFFER_PAGES = 256


def _fail_buffer_items(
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
    """Run one agentic L0 buffer flush wake using MCP read/verify/apply tools."""
    guide_tok = _est_tokens(COMPACTOR_OPERATING_GUIDE) + 64
    cur_snap = load_pool_snapshot(
        pool_root, unit.pool, synced_root=synced_root, state_dir=state_dir
    )
    target_buf_ids = [bid for bid in unit.buffer_ids if bid in cur_snap.items]
    if not target_buf_ids:
        return True, None, "", None

    seen_aux = make_aux_seen()
    shown_buf_ids: set[str] = set()
    signal_lines = [render("memory/wake#buffer", count=len(target_buf_ids))]

    for page_offset in range(_MAX_BUFFER_PAGES):
        rem_buf_ids = [
            bid
            for bid in target_buf_ids
            if bid in cur_snap.items and bid not in shown_buf_ids
        ]
        labels, global_lines = build_pool_routing_lines(cur_snap, state)
        buf_cards = [
            (bid, format_item_card(cur_snap.items[bid])) for bid in rem_buf_ids
        ]
        buf_set = set(rem_buf_ids)
        conflict_lines = [
            format_conflict_line(rec)
            for rec in cur_snap.routing.conflicts
            if rec.id_a in buf_set or rec.id_b in buf_set
        ]
        slc = paginate_next_slice(
            wake_header=render("memory/wake#flush", reason=unit.reason),
            guide_tokens=guide_tok,
            channel_labels=labels,
            global_lines=global_lines,
            conflict_lines=conflict_lines,
            signal_lines=signal_lines,
            primary_items=buf_cards,
            seen_aux=seen_aux,
            page_offset=page_offset,
            max_input_tokens=max_input_tokens,
        )
        res = run_agentic_compactor_slice(
            pool=unit.pool,
            pool_root=pool_root,
            synced_root=synced_root,
            slice_text=slc.section_text,
            snap=cur_snap,
            config=config,
            seat=seat,
            runner=runner,
            state_dir=state_dir,
            commit_message=f"agentkit-memory: flush {unit.pool.value} L0 buffer",
            now=now,
            acc=acc,
            repo_root=repo_root,
        )
        if not res.ok:
            if not is_outage_error_kind(res.error_kind):
                post = load_pool_snapshot(
                    pool_root, unit.pool, synced_root=synced_root, state_dir=state_dir
                )
                still_buffered = [
                    bid for bid in slc.item_ids if bid in post.routing.buffer_ids
                ]
                _fail_buffer_items(state_dir, unit.pool, state, still_buffered, now)
            return False, res.error_kind, res.error_message, res.retry_after_s
        acc.pages_processed += 1
        shown_buf_ids.update(slc.item_ids)
        record_shown_aux(seen_aux, slc.aux_lines)
        if slc.is_final_page:
            break
        cur_snap = load_pool_snapshot(
            pool_root, unit.pool, synced_root=synced_root, state_dir=state_dir
        )

    post_snap = load_pool_snapshot(
        pool_root, unit.pool, synced_root=synced_root, state_dir=state_dir
    )
    post_buffer = set(post_snap.routing.buffer_ids)
    for bid in target_buf_ids:
        if bid not in post_buffer:
            state.buffer_items.pop(bid, None)
        else:
            record_buffer_item_failure(state, bid, now=now)

    state.last_run_at = now
    save_compactor_state(state_dir, unit.pool, state)
    return True, None, "", None
