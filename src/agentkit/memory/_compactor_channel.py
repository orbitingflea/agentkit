"""Paginated channel patrol and oversized-channel Compactor wake execution."""

from __future__ import annotations

from pathlib import Path

from agentkit._markdown import render
from agentkit.memory import HostConfig, RunnerFn, SeatProfile
from agentkit.memory._compactor_context import (
    RunAccumulator,
    load_pool_snapshot,
    make_aux_seen,
    paginate_next_channel_slice,
    record_shown_aux,
)
from agentkit.memory._compactor_exec import execute_slice_commit
from agentkit.memory._compactor_scheduler import (
    CompactorState,
    CompactorUnit,
    record_channel_completed,
    record_channel_failure,
    record_channel_page_progress,
    save_compactor_state,
)
from agentkit.memory._prompts import COMPACTOR_OPERATING_GUIDE
from agentkit.memory._quota import is_outage_error_kind
from agentkit.memory._selector_format import _est_tokens

_MAX_CHANNEL_PAGES = 256


def run_channel_wake(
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
    """Execute one paginated patrol or oversized-channel Compactor wake."""
    assert unit.channel is not None
    slug = unit.channel
    guide_tok = _est_tokens(COMPACTOR_OPERATING_GUIDE) + 64
    prog = state.channels.get(slug)
    last_cursor = prog.cursor_item_id if prog is not None else ""
    seen_aux = make_aux_seen()
    for page_offset in range(_MAX_CHANNEL_PAGES):
        commit_res = None
        cur_snap = None
        slc = None
        for attempt in range(2):
            cur_snap = load_pool_snapshot(
                pool_root, unit.pool, synced_root=synced_root, state_dir=state_dir
            )
            if slug not in cur_snap.routing.channels:
                return True, None, "", None
            slc, _ = paginate_next_channel_slice(
                cur_snap,
                slug=slug,
                wake_header=render(
                    "memory/wake#patrol",
                    kind=unit.kind,
                    channel=slug,
                    reason=unit.reason,
                ),
                guide_tokens=guide_tok,
                state=state,
                state_dir=state_dir,
                config=config,
                now=now,
                seen_aux=seen_aux,
                cursor_item_id=last_cursor,
                page_offset=page_offset,
                max_input_tokens=max_input_tokens,
            )
            commit_res = execute_slice_commit(
                pool=unit.pool,
                pool_root=pool_root,
                synced_root=synced_root,
                slice_text=slc.section_text,
                snap=cur_snap,
                config=config,
                seat=seat,
                runner=runner,
                state_dir=state_dir,
                mark_checked_channel=slug if slc.is_final_page else None,
                commit_message=f"agentkit-memory: compact {unit.pool.value}/{slug} ({unit.kind})",
                now=now,
                acc=acc,
                max_input_tokens=max_input_tokens,
                repo_root=repo_root,
            )
            if commit_res.ok or commit_res.error_kind != "conflict" or attempt == 1:
                break
        assert commit_res is not None and cur_snap is not None and slc is not None
        if not commit_res.ok:
            if not is_outage_error_kind(commit_res.error_kind):
                record_channel_failure(state, slug, now=now, cursor_item_id=last_cursor)
                save_compactor_state(state_dir, unit.pool, state)
            return (
                False,
                commit_res.error_kind,
                commit_res.error_message,
                commit_res.retry_after_s,
            )

        assert commit_res.plan is not None
        acc.pages_processed += 1
        last_cursor = slc.cursor_item_id
        record_shown_aux(seen_aux, slc.aux_lines)
        if slc.is_final_page or slug in commit_res.plan.channels_deleted:
            post_count = commit_res.plan.post_channel_counts.get(slug, 0)
            record_channel_completed(
                state,
                slug,
                member_count=post_count,
                policy=config.compactor,
                now=now,
                was_patrol=(unit.kind == "patrol"),
                was_oversized=(unit.kind == "oversized"),
            )
            save_compactor_state(state_dir, unit.pool, state)
            return True, None, "", None
        record_channel_page_progress(state, slug, cursor_item_id=last_cursor, now=now)
        save_compactor_state(state_dir, unit.pool, state)
    return True, None, "", None


__all__ = ["run_channel_wake"]
