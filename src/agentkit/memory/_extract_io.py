"""Store, session, and git-commit I/O helpers for the v3 Extractor."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentkit.agent import SessionTarget
from agentkit.memory import (
    AgentKitMemoryError,
    ConflictError,
    HostConfig,
    Pool,
    StoreLayout,
    ValidationError,
)
from agentkit.memory._bookmarks import TranscriptBatch, append_review_needed
from agentkit.memory._extract_validate import _ValidatedDraft
from agentkit.memory._git_commit import commit_v3_snapshot, has_v3_git_changes
from agentkit.memory._journal import is_pool_copy, read_locked_pools
from agentkit.memory._lint import lint_store
from agentkit.memory._ops import append_item
from agentkit.memory._pool_sync import queue_card, sync_shared_pool
from agentkit.memory._publish import PublishResult
from agentkit.memory._selector_format import format_catalog_line
from agentkit.memory._session import list_catalog
from agentkit.memory._session_state import load_session_context
from agentkit.memory._store import verify_v3_store
from agentkit.memory._transcript_window import TranscriptWindow

_MAX_DELIVERED_CATALOG_LINES = 100


def append_window_review_needed(
    state_dir: Path,
    window: TranscriptWindow,
    *,
    session: str | None,
    raw_draft: Any,
    error: str,
) -> None:
    """Persist one failed window draft alongside its raw transcript window slice."""
    append_review_needed(
        state_dir,
        session=session,
        file_hash8=window.stream.source_id,
        orig_path=window.stream.target.origin,
        chunk_start_line=window.chunk_start_line,
        chunk_end_line=window.new_end_line,
        raw_draft=raw_draft,
        error=error,
        chunk_text=window.combined_chunk_text,
    )


def _load_delivered_catalog_lines(
    layout: StoreLayout,
    *,
    session: str | None,
    state_dir: Path,
) -> tuple[tuple[str, ...], frozenset[str]]:
    if session is None:
        return (), frozenset()
    ctx = load_session_context(session, state_dir=state_dir)
    # The transcript to extract can start before the latest compaction.
    groups = (ctx.before_replay, ctx.injected, ctx.read)
    newest_first = dict.fromkeys(i for ids in reversed(groups) for i in reversed(ids))
    ordered_ids = tuple(reversed(newest_first))
    if not ordered_ids:
        return (), frozenset()
    try:
        snap = list_catalog(layout, state_dir=state_dir)
    except (ValidationError, OSError):
        return (), frozenset(ordered_ids[-_MAX_DELIVERED_CATALOG_LINES:])
    by_id = {e.id: e for e in snap.entries}
    live_ids = [iid for iid in ordered_ids if iid in by_id]
    recent_ids = live_ids[-_MAX_DELIVERED_CATALOG_LINES:]
    lines = tuple(
        format_catalog_line(
            by_id[iid].id, by_id[iid].as_of, by_id[iid].keywords, by_id[iid].summary
        )
        for iid in recent_ids
    )
    return lines, frozenset(recent_ids)


def write_draft(
    draft: _ValidatedDraft,
    root: Path,
    *,
    layout: StoreLayout,
    config: HostConfig,
    state_dir: Path,
    target: SessionTarget,
    session: str | None,
) -> tuple[str, PublishResult | None]:
    """Add one card to its pool, or queue it if `root` is a copy, and return its new ID."""
    if draft.pool is Pool.SYNCED and is_pool_copy(root):
        new_id = queue_card(
            state_dir,
            host_tag=config.host.tag,
            keywords=draft.keywords,
            summary=draft.summary,
            sources=draft.sources,
            body=draft.body,
            as_of=draft.as_of,
            revises=draft.revises,
            target=target,
            session=session,
        )
        return new_id, None
    attempts_left = 3
    while True:
        attempts_left -= 1
        try:
            return append_item(
                root,
                draft.pool,
                state_dir=state_dir,
                host_tag=config.host.tag,
                keywords=draft.keywords,
                summary=draft.summary,
                sources=draft.sources,
                body=draft.body,
                as_of=draft.as_of,
                revises=draft.revises,
                synced_root=layout.synced if draft.pool is Pool.LOCAL else None,
                allow_legacy_sources=False,
                auto_commit=False,
                auto_push=False,
            )
        except ConflictError:
            if not attempts_left:
                raise


def _commit_window_drafts(
    drafts: Sequence[_ValidatedDraft],
    *,
    layout: StoreLayout,
    config: HostConfig,
    state_dir: Path,
    batch: TranscriptBatch,
    through_line: int,
    window: TranscriptWindow,
    session: str | None,
    created_ids: list[str],
    changed_files: list[str],
    modified_pools: set[Pool],
    warnings: list[str],
) -> tuple[int, str | None]:
    """Write the cards of one window, and record each one before the next is written."""
    review_added = 0
    has_queued = False
    for draft in drafts:
        root = layout.pool_root(draft.pool)
        if root is None:
            continue
        try:
            new_id, pub_res = write_draft(
                draft,
                root,
                layout=layout,
                config=config,
                state_dir=state_dir,
                target=window.stream.target,
                session=session,
            )
        except ValidationError as exc:
            append_window_review_needed(
                state_dir,
                window,
                session=session,
                raw_draft=draft.raw_dict,
                error=str(exc),
            )
            review_added += 1
            continue
        except (AgentKitMemoryError, OSError) as exc:
            return review_added, str(exc)
        created_ids.append(new_id)
        if pub_res is None:
            has_queued = True
        else:
            changed_files.extend(
                f"{draft.pool.value}/{p}" for p in pub_res.changed_paths
            )
            modified_pools.add(draft.pool)
            warnings.extend(pub_res.warnings)
        # If this run stops here, the next one reads the window again and knows the card.
        batch.publish(through_line, [{"id": new_id, "summary": draft.summary}])
    if has_queued:
        synced = sync_shared_pool(config.paths, state_dir)
        warnings.extend(synced.warnings)
        refused = synced.refused_ids.intersection(created_ids)
        review_added += len(refused)
        created_ids[:] = [i for i in created_ids if i not in refused]
        if refused:
            batch.publish(through_line, drop_ids=refused)
    return review_added, None


def commit_validated_pool_snapshot(
    layout: StoreLayout,
    pool: Pool,
    *,
    state_dir: Path,
    message: str = "",
    warnings: list[str],
) -> None:
    """Commit a pool's dirty `v3/` snapshot only after `verify_v3_store` and H1–H5 lint pass."""
    root = layout.pool_root(pool)
    if root is None or is_pool_copy(root):
        return
    try:
        with read_locked_pools(
            state_dir,
            synced=(pool is Pool.SYNCED),
            local=(pool is Pool.LOCAL),
        ):
            verify_v3_store(root, pool)
            if not has_v3_git_changes(root):
                return
        report = lint_store(
            layout.synced, layout.local, pools=(pool,), state_dir=state_dir
        )
    except (AgentKitMemoryError, OSError) as exc:
        warnings.append(
            f"skipped git snapshot commit for {pool.value}: store validation failed ({exc})"
        )
        return
    if not report.ok:
        first = report.issues[0]
        warnings.append(
            f"skipped git snapshot commit for {pool.value}: lint failed "
            f"({len(report.issues)} issue(s), e.g. {first.file}: {first.message})"
        )
        return
    git_res = commit_v3_snapshot(
        root, pool, state_dir=state_dir, message=message, auto_push=False
    )
    warnings.extend(git_res.warnings)
