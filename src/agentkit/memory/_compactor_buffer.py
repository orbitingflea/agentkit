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
    paginate_compactor_slices,
)
from agentkit.memory._prompts import COMPACTOR_OPERATING_GUIDE
from agentkit.memory._quota import is_outage_error_kind
from agentkit.memory._selector_format import _est_tokens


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
    flush_slices = paginate_compactor_slices(
        wake_header=render("memory/wake#flush", reason=unit.reason),
        guide_tokens=guide_tok,
        channel_labels=labels,
        global_lines=global_lines,
        conflict_lines=conflict_lines,
        signal_lines=[render("memory/wake#buffer", count=len(target_buf_ids))],
        primary_items=buf_cards,
        max_input_tokens=max_input_tokens,
    )

    for idx, slc in enumerate(flush_slices):
        cur_snap = (
            snap
            if idx == 0
            else load_pool_snapshot(
                pool_root, unit.pool, synced_root=synced_root, state_dir=state_dir
            )
        )
        res = run_agentic_compactor_slice(
            pool=unit.pool,
            pool_root=pool_root,
            synced_root=synced_root,
            slice_text=slc.section_text,
            snap=cur_snap,
            initial_item_ids=slc.item_ids,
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
