"""v3 session lifecycle: `PromptSubmit` freshness and 3-tier `PostCompact` replay."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import replace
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
from agentkit.memory._delivery_state import pending_posts, settle_posts
from agentkit.memory._ids import item_sort_key, pool_for_item_id
from agentkit.memory._journal import read_locked_pools
from agentkit.memory._replay import ReplayPlan, fits_hook_reply, plan_replay
from agentkit.memory._routing import RoutingSnapshot, resolve_pool_redirect
from agentkit.memory._selector_snapshot import (
    _load_snapshot_unlocked,
    _record_node_ids,
    _resolve_target_ids,
)
from agentkit.memory._session_state import (
    PendingPost,
    SessionDelivery,
    _load_entry,
    _locked_session,
    _validate_session_id,
    format_read_cmd,
)
from agentkit.memory._store import (
    initialized_pools,
    pool_items_dir,
    resolve_target_pools,
    validate_pool_roots,
)


def check_read_freshness(
    synced: Path | None,
    local: Path | None,
    *,
    session: str,
    state_dir: Path,
    target: SessionTarget | None = None,
) -> ReadFreshness:
    """Check previously read items for updates, redirects, or deletions.

    Changes that do not fit in one hook reply stay unreported until the next check.
    """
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

        pools = initialized_pools(layout)
        updated_read: list[CatalogEntry] = []
        redirected_read: list[tuple[str, tuple[str, ...]]] = []
        deleted_read: list[str] = []

        for item_id in sorted(state.read, key=item_sort_key):
            pool = pool_for_item_id(item_id)
            root = layout.pool_root(pool)
            # The cards of a missing pool are not deleted; check them when it is back.
            if root is None or pool not in pools:
                continue
            path = pool_items_dir(root, pool) / f"{item_id}.md"
            if not (path.exists() or path.is_symlink()):
                try:
                    _, targets = resolve_pool_redirect(root, pool, item_id)
                except ValidationError as exc:
                    if (warning := f"{pool.value}: {exc}") not in warnings:
                        warnings.append(warning)
                    continue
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

        freshness = ReadFreshness(
            session=session,
            updated_read=tuple(updated_read),
            deleted_read=tuple(deleted_read),
            warnings=tuple(warnings),
            redirected_read=tuple(redirected_read),
        )
        while not fits_hook_reply(format_read_freshness(freshness)):
            freshness = replace(
                freshness,
                updated_read=freshness.updated_read[: len(freshness.updated_read) // 2],
                deleted_read=freshness.deleted_read[: len(freshness.deleted_read) // 2],
                redirected_read=freshness.redirected_read[
                    : len(freshness.redirected_read) // 2
                ],
            )

        for entry in freshness.updated_read:
            state.read.pop(entry.id, None)
        for old_id, _ in freshness.redirected_read:
            state.read.pop(old_id, None)
            state.injected.pop(old_id, None)
        for item_id in freshness.deleted_read:
            state.read.pop(item_id, None)
            state.injected.pop(item_id, None)

    return freshness


def format_read_freshness(
    freshness: ReadFreshness, *, host_config: Path | None = None
) -> str:
    """Format one-shot stale, redirected, or deleted read notices, or `''` if unchanged."""
    if not freshness.has_changes:
        return ""
    read_cmd = format_read_cmd(freshness.session, host_config=host_config)
    lines: list[str] = []
    if freshness.updated_read:
        lines.append(render("memory/freshness#updated", command=read_cmd))
        lines.extend(
            render("memory/selector#entry", id=e.id, line=e.catalog_line)
            for e in freshness.updated_read
        )
    if freshness.redirected_read:
        lines.append(render("memory/freshness#redirected", command=read_cmd))
        lines.extend(
            render("memory/freshness#redirect", id=old_id, targets=", ".join(targets))
            for old_id, targets in freshness.redirected_read
        )
    if freshness.deleted_read:
        lines.append(render("memory/freshness#deleted"))
        lines.extend(
            render("memory/selector#bullet", text=iid) for iid in freshness.deleted_read
        )
    return "\n".join(lines)


def _member_available(
    member: str,
    loaded_pools: Collection[Pool],
    conflict_members: Collection[str],
) -> bool:
    if member in conflict_members:
        return True
    if member.startswith("s-"):
        return Pool.SYNCED in loaded_pools
    if member.startswith("l-"):
        return Pool.LOCAL in loaded_pools
    return True


def _post_available(
    post: PendingPost,
    loaded_pools: Collection[Pool],
    conflict_members: Collection[str],
) -> bool:
    if post.items:
        return all(
            _member_available(item["id"], loaded_pools, conflict_members)
            for item in post.items
        )
    return all(
        _member_available(member, loaded_pools, conflict_members)
        for group_key in post.seen_conflicts
        if group_key.startswith("conflict:")
        for member in group_key.removeprefix("conflict:").split(",")
    )


def replay_session(
    synced: Path | None,
    local: Path | None,
    *,
    session: str,
    state_dir: Path,
    target: SessionTarget | None = None,
    host_config: Path | None = None,
) -> ReplayPlan:
    """Run 3-tier conflict-aware `PostCompact` replay and update session state.

    The replay shows the cards of all unsent posts from readable pools and removes
    them from the plan. Unsent posts from unavailable pools stay pending, and
    overflow cards become new unsent posts.
    """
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
        unsent = state.delivery.posts if state.delivery is not None else []
        raw_ids: list[str] = [
            *state.read,
            *state.injected,
            *(item["id"] for post in unsent for item in post.items),
        ]
        if not raw_ids and not unsent:
            state.reset_after_replay()
            return ReplayPlan(
                text="",
                replayed_items=(),
                replayed_conflicts={},
            )

        def _select(routing: RoutingSnapshot) -> set[str]:
            return _resolve_target_ids(routing, raw_ids)

        snapshot = _load_snapshot_unlocked(layout, target_pools, select_wanted=_select)
        loaded_pools = frozenset(snapshot.routing.pools)
        conflict_members = {
            node for rec in snapshot.routing.conflicts for node in _record_node_ids(rec)
        }
        settleable = [
            post
            for post in unsent
            if _post_available(post, loaded_pools, conflict_members)
        ]
        if settleable:
            settle_posts(state, state_dir, settleable)
        replay_injected = dict(state.injected)
        for post in state.delivery.posts if state.delivery is not None else ():
            for item in post.items:
                item_id = item["id"]
                if item_id in conflict_members and item_id not in replay_injected:
                    replay_injected[item_id] = {
                        "round": state.round,
                        "line_hash": item["line_hash"],
                        "grade": item["grade"],
                    }
        plan = plan_replay(
            snapshot,
            session_id=session,
            injected=replay_injected,
            read_map=state.read,
            host_config=host_config,
        )
        state.reset_after_replay(plan.replayed_items, plan.replayed_conflicts)
        if plan.overflow:
            prev = state.delivery
            kept_posts = list(prev.posts) if prev is not None else []
            batch = prev.batch if prev is not None else ""
            delivery_round = (
                max(state.round, prev.round)
                if kept_posts and prev is not None
                else state.round
            )
            log = {"session": session, "event": "PostCompact"}
            state.delivery = SessionDelivery(
                batch,
                delivery_round,
                log,
                kept_posts + pending_posts(plan.overflow),
            )
        return plan
