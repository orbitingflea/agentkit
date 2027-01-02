"""v3 session lifecycle: `PromptSubmit` freshness and `PostCompact` replay."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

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
from agentkit.memory._session_state import (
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

if TYPE_CHECKING:
    from agentkit.memory._replay import ReplayPlan
    from agentkit.memory._routing import RoutingSnapshot


def check_read_freshness(
    synced: Path | None,
    local: Path | None,
    *,
    session: str,
    state_dir: Path,
    target: SessionTarget | None = None,
    host_config: Path | None = None,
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

        items_dirs: dict[Pool, Path] = {}
        for item_id in sorted(state.read, key=item_sort_key):
            pool = pool_for_item_id(item_id)
            root = layout.pool_root(pool)
            # The cards of a missing pool are not deleted; check them when it is back.
            if root is None or pool not in pools:
                continue
            items_dir = items_dirs.get(pool)
            if items_dir is None:
                items_dir = pool_items_dir(root, pool)
                items_dirs[pool] = items_dir
            path = items_dir / f"{item_id}.md"
            if not (path.exists() or path.is_symlink()):
                from agentkit.memory._routing import resolve_pool_redirect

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
            if state.read[item_id]["sha256"] not in ("", entry.revision.sha256):
                updated_read.append(entry)

        freshness = ReadFreshness(
            session=session,
            updated_read=tuple(updated_read),
            deleted_read=tuple(deleted_read),
            warnings=tuple(warnings),
            redirected_read=tuple(redirected_read),
        )
        if freshness.has_changes:
            from agentkit.memory._replay import fits_hook_reply

            while not fits_hook_reply(
                format_read_freshness(freshness, host_config=host_config)
            ):
                freshness = replace(
                    freshness,
                    updated_read=freshness.updated_read[
                        : len(freshness.updated_read) // 2
                    ],
                    deleted_read=freshness.deleted_read[
                        : len(freshness.deleted_read) // 2
                    ],
                    redirected_read=freshness.redirected_read[
                        : len(freshness.redirected_read) // 2
                    ],
                )

        # An empty hash stops a second notice but keeps the card in the next replay.
        for entry in freshness.updated_read:
            state.read[entry.id]["sha256"] = ""
        state.drop_items(
            [
                *(old_id for old_id, _ in freshness.redirected_read),
                *freshness.deleted_read,
            ]
        )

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


def replay_session(
    synced: Path | None,
    local: Path | None,
    *,
    session: str,
    state_dir: Path,
    target: SessionTarget | None = None,
    host_config: Path | None = None,
) -> ReplayPlan:
    """Replay the cards that the session read since the last replay, and update its state.

    A card that was shown but not read leaves the injected list, so the selector can pick
    it again. The replay also shows the cards of all unsent posts, because the session has
    not seen them, and removes these posts from the plan.
    Cards that do not fit in one hook reply become the new unsent posts. Raises
    `ValidationError` without mutating session state if a configured pool referenced by
    the session is unavailable.
    """
    from agentkit.memory._delivery_state import (
        log_delivery,
        pending_posts,
        settle_replayed_posts,
    )
    from agentkit.memory._replay import ReplayPlan, plan_replay
    from agentkit.memory._selector_snapshot import (
        _load_snapshot_unlocked,
        _resolve_target_ids,
    )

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
        unsent_grades = {
            item["id"]: item["grade"] for post in unsent for item in post.items
        }
        raw_ids = [*state.read, *unsent_grades]
        if not raw_ids:
            if unsent:
                settle_replayed_posts(state, state_dir, unsent, ())
            state.reset_after_replay()
            return ReplayPlan(
                text="",
                replayed_items=(),
                replayed_conflicts={},
            )

        def _select(routing: RoutingSnapshot) -> set[str]:
            return _resolve_target_ids(routing, raw_ids)

        snapshot = _load_snapshot_unlocked(layout, target_pools, select_wanted=_select)
        shown_ids = {*unsent_grades, *state.delivered()}
        missing_pools = [
            pool
            for pool in target_pools
            if pool not in snapshot.routing.pools
            and any(pool_for_item_id(item_id) is pool for item_id in shown_ids)
        ]
        if missing_pools:
            names = ", ".join(pool.value for pool in missing_pools)
            raise ValidationError(
                f"cannot replay session while {names} pool is unavailable"
            )
        plan = plan_replay(
            snapshot,
            session_id=session,
            read_map=state.read,
            unsent=unsent_grades,
            host_config=host_config,
        )
        replayed_ids = {m.id for m in plan.replayed_items}
        logged_ids = (
            settle_replayed_posts(state, state_dir, unsent, replayed_ids)
            if unsent
            else set()
        )
        direct_replayed = [
            m.id
            for m in plan.replayed_items
            if m.id not in logged_ids and m.id not in state.read
        ]
        if direct_replayed:
            log_delivery(
                state_dir, {"session": session, "event": "PostCompact"}, direct_replayed
            )
        state.reset_after_replay(plan.replayed_items, plan.replayed_conflicts)
        if plan.overflow:
            batch = state.delivery.batch if state.delivery is not None else ""
            log = {"session": session, "event": "PostCompact"}
            state.delivery = SessionDelivery(
                batch, state.round, log, pending_posts(plan.overflow)
            )
        return plan
