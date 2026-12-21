"""v3 session lifecycle: `PromptSubmit` freshness and 3-tier `PostCompact` replay."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from agentkit._markdown import render
from agentkit.agent import SessionTarget
from agentkit.memory import (
    CatalogEntry,
    Pool,
    ReadFreshness,
    StoreLayout,
    ValidationError,
)
from agentkit.memory._ids import item_sort_key, pool_for_item_id
from agentkit.memory._journal import read_locked_pools
from agentkit.memory._replay import ReplayPlan, plan_replay
from agentkit.memory._routing import RoutingSnapshot, load_pool_redirect_targets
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
            render("memory/freshness#updated", command=read_cmd),
            [
                (e, render("memory/selector#entry", id=e.id, line=e.catalog_line))
                for e in updated_read
            ],
        ),
        (
            render("memory/freshness#redirected", command=read_cmd),
            [
                (
                    (oid, tgts),
                    render(
                        "memory/freshness#redirect", id=oid, targets=", ".join(tgts)
                    ),
                )
                for oid, tgts in redirected_read
            ],
        ),
        (
            render("memory/freshness#deleted"),
            [(iid, render("memory/selector#bullet", text=iid)) for iid in deleted_read],
        ),
    )


def check_read_freshness(
    synced: Path | None,
    local: Path | None,
    *,
    session: str,
    state_dir: Path,
    target: SessionTarget | None = None,
    host_config: Path | None = None,
) -> ReadFreshness:
    """Check previously read items for updates, redirects, or deletions."""
    del host_config
    _validate_session_id(session)
    layout = validate_pool_roots(synced, local)
    resolved_target = target.to_dict() if target is not None else None

    with (
        read_locked_pools(
            state_dir,
            synced=(layout.synced is not None),
            local=(layout.local is not None),
        ),
        _locked_session(state_dir, session) as state,
    ):
        warnings = list(state.warnings)
        if resolved_target is not None:
            state.target = resolved_target

        redir_cache: dict[Pool, dict[str, tuple[str, ...]]] = {}
        updated_read: list[CatalogEntry] = []
        redirected_read: list[tuple[str, tuple[str, ...]]] = []
        deleted_read: list[str] = []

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
                    redirected_read.append((item_id, targets))
                else:
                    deleted_read.append(item_id)
                continue
            entry = _load_entry(path, pool, warnings)
            if entry is None:
                continue
            if entry.revision.sha256 != state.read[item_id]["sha256"]:
                updated_read.append(entry)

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
    target: SessionTarget | None = None,
    host_config: Path | None = None,
) -> ReplayPlan:
    """Run 3-tier conflict-aware `PostCompact` replay and update session state."""
    _validate_session_id(session)
    layout = StoreLayout(synced=synced, local=local)
    target_pools = resolve_target_pools(layout)
    resolved_target = target.to_dict() if target is not None else None

    with (
        read_locked_pools(
            state_dir,
            synced=(layout.synced is not None),
            local=(layout.local is not None),
        ),
        _locked_session(state_dir, session) as state,
    ):
        if resolved_target is not None:
            state.target = resolved_target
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
            )

        def _select(routing: RoutingSnapshot) -> set[str]:
            return _resolve_target_ids(routing, raw_ids)

        snapshot = _load_snapshot_unlocked(layout, target_pools, select_wanted=_select)
        plan = plan_replay(
            snapshot,
            session_id=session,
            injected=state.injected,
            read_map=state.read,
            pending_deliveries=state.pending_deliveries,
            host_config=host_config,
        )
        state.reset_after_replay(plan.replayed_items, plan.replayed_conflicts)
        return plan
