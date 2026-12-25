"""Store, session, and git-commit I/O helpers for the v3 Extractor."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentkit.memory import (
    AgentKitMemoryError,
    ConflictError,
    HostConfig,
    Pool,
    StoreLayout,
    ValidationError,
)
from agentkit.memory._bookmarks import append_review_needed
from agentkit.memory._extract_validate import _ValidatedDraft
from agentkit.memory._git_commit import commit_v3_snapshot
from agentkit.memory._journal import is_pool_copy
from agentkit.memory._lint import lint_store
from agentkit.memory._ops import append_item
from agentkit.memory._pool_core import decide_access, resolve_synced_url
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
    read_set = frozenset(ctx.read)
    ordered_ids = tuple(
        dict.fromkeys([*(i for i in ctx.injected if i not in read_set), *ctx.read])
    )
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


def _commit_window_drafts(
    drafts: Sequence[_ValidatedDraft],
    *,
    layout: StoreLayout,
    config: HostConfig,
    state_dir: Path,
    window: TranscriptWindow,
    session: str | None,
    created_ids: list[str],
    changed_files: list[str],
    modified_pools: set[Pool],
    warnings: list[str],
) -> tuple[int, list[dict[str, str]], str | None]:
    review_added = 0
    new_summaries: list[dict[str, str]] = []
    has_queued = False
    for draft in drafts:
        root = layout.pool_root(draft.pool)
        if root is None:
            continue
        published: tuple[str, PublishResult | None] | None = None
        for attempt in range(3):
            try:
                if draft.pool is Pool.SYNCED:
                    effective_url = resolve_synced_url(
                        root,
                        config.paths.layout.synced,
                        config.paths.synced_url,
                    )
                    access = decide_access(
                        root,
                        has_url=effective_url is not None,
                        action="extract_synced",
                    )
                    if access == "deny_copy_without_url":
                        return (
                            review_added,
                            new_summaries,
                            f"{root} is a read-only copy without paths.synced_url configured",
                        )
                    if access == "queue_and_sync":
                        new_id = queue_card(
                            state_dir,
                            host_tag=config.host.tag,
                            keywords=draft.keywords,
                            summary=draft.summary,
                            sources=draft.sources,
                            body=draft.body,
                            as_of=draft.as_of,
                            revises=draft.revises,
                            target=window.stream.target,
                            session=session,
                        )
                        published = new_id, None
                        has_queued = True
                        break
                    if access not in {"append_local", "deny_not_initialized"}:
                        return (
                            review_added,
                            new_summaries,
                            f"unexpected access decision for synced pool: {access}",
                        )
                published = append_item(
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
                break
            except ConflictError as exc:
                if attempt < 2:
                    continue
                return review_added, new_summaries, str(exc)
            except ValidationError as exc:
                append_window_review_needed(
                    state_dir,
                    window,
                    session=session,
                    raw_draft=draft.raw_dict,
                    error=str(exc),
                )
                review_added += 1
                break
            except (AgentKitMemoryError, OSError) as exc:
                return review_added, new_summaries, str(exc)
        if published is None:
            continue
        new_id, pub_res = published
        created_ids.append(new_id)
        new_summaries.append({"id": new_id, "summary": draft.summary})
        if pub_res is None:
            continue
        changed_files.extend(f"{draft.pool.value}/{p}" for p in pub_res.changed_paths)
        modified_pools.add(draft.pool)
        warnings.extend(pub_res.warnings)
    if has_queued:
        synced = sync_shared_pool(config.paths, state_dir)
        warnings.extend(synced.warnings)
        refused = synced.refused_ids.intersection(created_ids)
        review_added += len(refused)
        created_ids[:] = [i for i in created_ids if i not in refused]
        new_summaries = [s for s in new_summaries if s["id"] not in refused]
    return review_added, new_summaries, None


def commit_validated_pool_snapshot(
    layout: StoreLayout,
    pool: Pool,
    *,
    state_dir: Path,
    message: str = "",
    warnings: list[str] | None = None,
) -> None:
    """Commit a pool's `v3/` snapshot only after `verify_v3_store` and H1–H5 lint pass."""
    root = layout.pool_root(pool)
    if root is None or is_pool_copy(root):
        return
    try:
        verify_v3_store(root, pool)
        report = lint_store(
            layout.synced, layout.local, pools=(pool,), state_dir=state_dir
        )
    except (AgentKitMemoryError, OSError) as exc:
        if warnings is not None:
            warnings.append(
                f"skipped git snapshot commit for {pool.value}: store validation failed ({exc})"
            )
        return
    if not report.ok:
        if warnings is not None:
            first = report.issues[0]
            warnings.append(
                f"skipped git snapshot commit for {pool.value}: lint failed "
                f"({len(report.issues)} issue(s), e.g. {first.file}: {first.message})"
            )
        return
    git_res = commit_v3_snapshot(
        root, pool, state_dir=state_dir, message=message, auto_push=False
    )
    if warnings is not None:
        warnings.extend(git_res.warnings)
