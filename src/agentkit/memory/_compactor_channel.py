"""Paginated channel patrol and oversized-channel agentic Compactor wake execution."""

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
from agentkit.memory._compactor_exec import (
    mark_channel_checked,
    run_agentic_compactor_slice,
)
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
from agentkit.memory._store import channel_rel_path, item_rel_path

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
    """Execute one paginated agentic patrol or oversized-channel Compactor wake."""
    assert unit.channel is not None
    slug = unit.channel
    guide_tok = _est_tokens(COMPACTOR_OPERATING_GUIDE) + 64
    prog = state.channels.get(slug)
    last_cursor = prog.cursor_item_id if prog is not None else ""
    seen_aux = make_aux_seen()
    commit_msg = f"agentkit-memory: compact {unit.pool.value}/{slug} ({unit.kind})"

    for page_offset in range(_MAX_CHANNEL_PAGES):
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
        res = run_agentic_compactor_slice(
            pool=unit.pool,
            pool_root=pool_root,
            synced_root=synced_root,
            slice_text=slc.section_text,
            snap=cur_snap,
            initial_rel_paths=[
                channel_rel_path(slug),
                *(item_rel_path(iid) for iid in slc.item_ids),
            ],
            config=config,
            seat=seat,
            runner=runner,
            state_dir=state_dir,
            commit_message=commit_msg,
            now=now,
            acc=acc,
            repo_root=repo_root,
            patrol_channel=slug,
        )
        if not res.ok:
            if not is_outage_error_kind(res.error_kind):
                record_channel_failure(state, slug, now=now, cursor_item_id=last_cursor)
                save_compactor_state(state_dir, unit.pool, state)
            return False, res.error_kind, res.error_message, res.retry_after_s

        acc.pages_processed += 1
        last_cursor = slc.cursor_item_id
        record_shown_aux(seen_aux, slc.aux_lines)
        deleted_channel = slug in res.channels_deleted
        if slc.is_final_page or deleted_channel:
            if not deleted_channel:
                assert res.patrol_channel_rev is not None
                chk_ok, chk_kind, chk_msg = mark_channel_checked(
                    pool=unit.pool,
                    pool_root=pool_root,
                    synced_root=synced_root,
                    slug=slug,
                    config=config,
                    state_dir=state_dir,
                    commit_message=commit_msg,
                    now=now,
                    acc=acc,
                    expected_channel_rev=res.patrol_channel_rev,
                )
                if not chk_ok:
                    record_channel_failure(
                        state, slug, now=now, cursor_item_id=last_cursor
                    )
                    save_compactor_state(state_dir, unit.pool, state)
                    return False, chk_kind, chk_msg, None
            post_snap = load_pool_snapshot(
                pool_root, unit.pool, synced_root=synced_root, state_dir=state_dir
            )
            post_ch = post_snap.routing.channels.get(slug)
            post_count = len(post_ch.members) if post_ch is not None else 0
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
