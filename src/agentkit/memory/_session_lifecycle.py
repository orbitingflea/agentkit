"""v3 session lifecycle: bounded `PromptSubmit` freshness and 3-tier `PostCompact` replay."""

from __future__ import annotations

import datetime
import hashlib
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentkit.memory import (
    AgentKitMemoryError,
    CatalogEntry,
    Pool,
    ReadFreshness,
    StoreLayout,
    ValidationError,
)
from agentkit.memory._ids import item_sort_key, pool_for_item_id
from agentkit.memory._journal import read_locked_pools
from agentkit.memory._overflow import save_overflow_batch
from agentkit.memory._replay import ReplayPlan, plan_replay
from agentkit.memory._routing import RoutingSnapshot, load_pool_redirect_targets
from agentkit.memory._selector_format import _MAX_INBOX_CHARS
from agentkit.memory._selector_snapshot import (
    _load_snapshot_unlocked,
    _resolve_target_ids,
)
from agentkit.memory._session_state import (
    _load_entry,
    _locked_session,
    _ordered_seq_ids,
    _validate_session_id,
    format_read_cmd,
)
from agentkit.memory._store import (
    pool_items_dir,
    resolve_target_pools,
    validate_pool_roots,
)


def _resolve_transcript(transcript: Path | None) -> str | None:
    if transcript is None:
        return None
    return os.path.realpath(transcript.expanduser())


def _freshness_sections(
    session: str,
    updated_read: Sequence[CatalogEntry],
    redirected_read: Sequence[tuple[str, tuple[str, ...]]],
    deleted_read: Sequence[str],
    *,
    host_config: Path | None = None,
) -> tuple[
    tuple[str, list[tuple[CatalogEntry, str]]],
    tuple[str, list[tuple[tuple[str, tuple[str, ...]], str]]],
    tuple[str, list[tuple[str, str]]],
]:
    read_cmd = format_read_cmd(session, host_config=host_config)
    return (
        (
            (
                "[agentkit-memory] Previously read items changed "
                f"(prior in-context copy is superseded; re-read via `{read_cmd}` if still needed):"
            ),
            [(e, f"- {e.id}: {e.catalog_line}") for e in updated_read],
        ),
        (
            (
                "[agentkit-memory] Previously read items were redirected "
                f"(re-read target via `{read_cmd}` if still needed):"
            ),
            [
                ((oid, tgts), f"- {oid} -> {', '.join(tgts)}")
                for oid, tgts in redirected_read
            ],
        ),
        (
            (
                "[agentkit-memory] Previously read items were deleted "
                "(prior in-context copy no longer applies):"
            ),
            [(iid, f"- {iid}") for iid in deleted_read],
        ),
    )


def check_read_freshness(
    synced: Path | None,
    local: Path | None,
    *,
    session: str,
    state_dir: Path,
    transcript: Path | None = None,
    max_chars: int = _MAX_INBOX_CHARS,
    host_config: Path | None = None,
) -> ReadFreshness:
    """Check previously read items within `max_chars`; unshown notices stay unacknowledged."""
    _validate_session_id(session)
    layout = validate_pool_roots(synced, local)
    resolved_transcript = _resolve_transcript(transcript)

    with (
        read_locked_pools(
            state_dir,
            synced=(layout.synced is not None),
            local=(layout.local is not None),
        ),
        _locked_session(state_dir, session) as state,
    ):
        warnings = list(state.warnings)
        if resolved_transcript is not None:
            state.transcript = resolved_transcript

        redir_cache: dict[Pool, dict[str, tuple[str, ...]]] = {}
        upd_cand: list[CatalogEntry] = []
        red_cand: list[tuple[str, tuple[str, ...]]] = []
        del_cand: list[str] = []

        for item_id in sorted(state.read, key=item_sort_key):
            try:
                pool = pool_for_item_id(item_id)
            except ValidationError:
                del state.read[item_id]
                continue
            root = layout.pool_root(pool)
            if root is None:
                continue
            path = pool_items_dir(root, pool) / f"{item_id}.md"
            if not (path.exists() or path.is_symlink()):
                if pool not in redir_cache:
                    redir_cache[pool] = {
                        old_id: live
                        for old_id, (_, live) in load_pool_redirect_targets(
                            root, pool
                        ).items()
                        if live
                    }
                targets = redir_cache[pool].get(item_id)
                if targets:
                    red_cand.append((item_id, targets))
                else:
                    del_cand.append(item_id)
                continue
            entry = _load_entry(path, pool, warnings)
            if entry is None:
                continue
            if entry.revision.sha256 != state.read[item_id]["sha256"]:
                upd_cand.append(entry)

        (upd_hdr, upd_rows), (red_hdr, red_rows), (del_hdr, del_rows) = (
            _freshness_sections(
                session, upd_cand, red_cand, del_cand, host_config=host_config
            )
        )
        used = 0

        def _fit_section(hdr: str, rows: Sequence[tuple[Any, str]]) -> list[Any]:
            nonlocal used
            kept: list[Any] = []
            for item_obj, line in rows:
                extra = (
                    (1 if used else 0) + len(hdr) + 1 + len(line)
                    if not kept
                    else 1 + len(line)
                )
                if used + extra > max_chars:
                    continue
                used += extra
                kept.append(item_obj)
            return kept

        updated_read: list[CatalogEntry] = _fit_section(upd_hdr, upd_rows)
        redirected_read: list[tuple[str, tuple[str, ...]]] = _fit_section(
            red_hdr, red_rows
        )
        deleted_read: list[str] = _fit_section(del_hdr, del_rows)

        for entry in updated_read:
            state.read.pop(entry.id, None)
        for old_id, _ in redirected_read:
            state.read.pop(old_id, None)
            state.injected.pop(old_id, None)
        for item_id in deleted_read:
            state.read.pop(item_id, None)
            state.injected.pop(item_id, None)

    return ReadFreshness(
        session=session,
        updated_read=tuple(updated_read),
        deleted_read=tuple(deleted_read),
        warnings=tuple(warnings),
        redirected_read=tuple(redirected_read),
    )


def format_read_freshness(
    freshness: ReadFreshness, *, host_config: Path | None = None
) -> str:
    """Format one-shot stale, redirected, or deleted read notices, or `''` if unchanged."""
    if not freshness.has_changes:
        return ""
    sections = _freshness_sections(
        freshness.session,
        freshness.updated_read,
        freshness.redirected_read,
        freshness.deleted_read,
        host_config=host_config,
    )
    lines: list[str] = []
    for hdr, rows in sections:
        if rows:
            lines.append(hdr)
            lines.extend(line for _, line in rows)
    return "\n".join(lines)


def replay_session(
    synced: Path | None,
    local: Path | None,
    *,
    session: str,
    state_dir: Path,
    transcript: Path | None = None,
    host_config: Path | None = None,
    max_chars: int = _MAX_INBOX_CHARS,
) -> ReplayPlan:
    """Run bounded 3-tier conflict-aware `PostCompact` replay and update session state."""
    _validate_session_id(session)
    layout = StoreLayout(synced=synced, local=local)
    target_pools = resolve_target_pools(layout)
    resolved_t = _resolve_transcript(transcript)

    with (
        read_locked_pools(
            state_dir,
            synced=(layout.synced is not None),
            local=(layout.local is not None),
        ),
        _locked_session(state_dir, session) as state,
    ):
        if resolved_t is not None:
            state.transcript = resolved_t
        raw_ids: list[str] = sorted(state.read) + list(
            _ordered_seq_ids(state.injected, "seq")
        )
        for pending in state.pending_deliveries.values():
            for it in pending.get("items", ()):
                if isinstance(it, Mapping) and isinstance(iid := it.get("id"), str):
                    raw_ids.append(iid)
        if not raw_ids:
            state.reset_after_replay()
            return ReplayPlan(
                text="",
                replayed_items=(),
                replayed_conflicts={},
                overflow_groups=(),
                overflow_items=(),
                overflow_token=None,
            )

        def _select(routing: RoutingSnapshot) -> set[str]:
            return _resolve_target_ids(routing, raw_ids)

        snapshot = _load_snapshot_unlocked(layout, target_pools, select_wanted=_select)
        now_s = datetime.datetime.now(datetime.UTC).isoformat()
        ovf_token = hashlib.sha256(
            f"replay:{session}:{state.round}:{len(raw_ids)}:{now_s}".encode()
        ).hexdigest()[:8]
        plan = plan_replay(
            snapshot,
            session_id=session,
            injected=state.injected,
            read_map=state.read,
            pending_deliveries=state.pending_deliveries,
            overflow_token=ovf_token,
            host_config=host_config,
            max_chars=max_chars,
        )
        if plan.overflow_token is not None:
            try:
                save_overflow_batch(
                    state_dir,
                    plan.overflow_token,
                    session=session,
                    conflict_groups=plan.overflow_groups,
                    items=plan.overflow_items,
                )
            except (AgentKitMemoryError, OSError):
                plan = plan_replay(
                    snapshot,
                    session_id=session,
                    injected=state.injected,
                    read_map=state.read,
                    pending_deliveries=state.pending_deliveries,
                    overflow_token=None,
                    host_config=host_config,
                    max_chars=max_chars,
                )
        state.reset_after_replay(plan.replayed_items, plan.replayed_conflicts)
        return plan
