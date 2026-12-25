"""Add one item that the working agent wrote, under the same checks as an Extractor item."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from agentkit._source_hash import normalize_excerpt
from agentkit.agent import AgentKitAgentError, SessionStreamBatch, SessionTarget
from agentkit.memory import (
    AgentKitMemoryError,
    HostConfig,
    Pool,
    StoreLayout,
    ValidationError,
)
from agentkit.memory._bookmarks import (
    bookmark_path,
    load_bookmark,
    record_request,
    target_key,
)
from agentkit.memory._extract_io import (
    _load_delivered_catalog_lines,
    commit_validated_pool_snapshot,
    write_draft,
)
from agentkit.memory._extract_validate import _validate_single_draft, _ValidatedDraft
from agentkit.memory._journal import recover_pending_tx
from agentkit.memory._locks import ensure_real_state_dir
from agentkit.memory._pool_sync import check_copy_has_owner, sync_shared_pool
from agentkit.memory._session_state import load_session_context
from agentkit.memory._store import initialized_pools, validate_pool_roots
from agentkit.memory._transcript_window import build_next_window
from agentkit.memory._write_lint import evaluate_soft_write_lint, log_write_lint_event

_COMMAND = "agentkit memory write"


@dataclass(frozen=True, slots=True)
class NewItem:
    """What the agent wants to remember, and the words of the conversation that show it."""

    pool: Pool
    keywords: str
    summary: str
    body: str
    quotes: tuple[str, ...]
    revises: tuple[str, ...] = ()
    force_reason: str = ""


def _find_quote(stream: SessionStreamBatch, quote: str) -> int:
    """Return the first message or tool call that holds `quote`, except calls of this command."""
    wanted = normalize_excerpt(quote)
    if not wanted:
        raise ValidationError("evidence quote cannot be empty")
    for event in stream.events:
        text = normalize_excerpt(event.text)
        is_own_call = event.kind == "tool_call" and _COMMAND in text
        if wanted in text and not is_own_call:
            return event.seq
    raise ValidationError(
        f"quote not found verbatim in one message of this session: {quote!r}"
    )


def _check_evidence(
    item: NewItem,
    *,
    target: SessionTarget,
    pools: Sequence[Pool],
    session: str,
    delivered_ids: frozenset[str],
) -> _ValidatedDraft:
    try:
        stream = target.read(cursor=target.initial_cursor())
    except AgentKitAgentError as exc:
        raise AgentKitMemoryError(str(exc)) from exc
    window = stream and build_next_window(
        stream, through_line=0, step_tokens=sys.maxsize, overlap_tokens=0
    )
    if not stream or not window:
        raise ValidationError(f"session has no messages: {session!r}")
    evidence = []
    for quote in item.quotes:
        line = _find_quote(stream, quote)
        evidence.append({"line_start": line, "line_end": line, "quote": quote})
    draft, error = _validate_single_draft(
        {
            "pool": item.pool.value,
            "keywords": item.keywords,
            "summary": item.summary,
            "body": item.body,
            "evidence": evidence,
            "revises": list(item.revises),
        },
        window=window,
        session=session,
        available_pools=pools,
        delivered_ids=delivered_ids,
    )
    if draft is None:
        raise ValidationError(error)
    return draft


def _check_wording(
    draft: _ValidatedDraft,
    *,
    force_reason: str,
    session: str,
    session_summaries: Sequence[Mapping[str, str]],
    config: HostConfig,
    state_dir: Path,
) -> None:
    if not config.write_lint.enabled:
        return
    found = evaluate_soft_write_lint(
        keywords=draft.keywords,
        summary=draft.summary,
        body=draft.body,
        config=config,
        state_dir=state_dir,
        pool=draft.pool,
        session=session,
        session_summaries=session_summaries,
    ).warnings
    outcome = "pass" if not found else "force" if force_reason else "warn"
    log_write_lint_event(
        state_dir,
        outcome=outcome,
        pool=draft.pool,
        session=session,
        rules=[warning.rule for warning in found],
        force_reason=force_reason if found else "",
    )
    if outcome == "warn":
        reasons = "; ".join(f"{w.rule}: {w.reason}" for w in found)
        raise ValidationError(
            f"{reasons}. Revise the item, or pass --force-reason if it is right"
        )


def write_item(
    layout: StoreLayout,
    item: NewItem,
    *,
    session: str,
    config: HostConfig,
    state_dir: Path,
    host_config: Path | None = None,
) -> tuple[str, list[str]]:
    """Add `item` to the L0 buffer, and return its ID and the warnings."""
    layout = validate_pool_roots(layout.synced, layout.local)
    real_state = ensure_real_state_dir(state_dir)
    pools = initialized_pools(layout)
    root = layout.pool_root(item.pool)
    if root is None or item.pool not in pools:
        raise ValidationError(f"{item.pool.value} pool is not configured/initialized")
    if item.pool is Pool.SYNCED:
        check_copy_has_owner(root, config.paths)
    target = load_session_context(session, state_dir=real_state).target
    if target is None or target.check() != "live":
        raise ValidationError(f"session has no readable transcript: {session!r}")
    for pool in pools:
        recover_pending_tx(real_state, pool)

    _, delivered_ids = _load_delivered_catalog_lines(
        layout, session=session, state_dir=real_state
    )
    draft = _check_evidence(
        item,
        target=target,
        pools=pools,
        session=session,
        delivered_ids=delivered_ids,
    )
    bookmark = bookmark_path(real_state, target_key(layout, target))
    known = load_bookmark(bookmark)
    _check_wording(
        draft,
        force_reason=item.force_reason.strip(),
        session=session,
        session_summaries=known.extracted_summaries if known else (),
        config=config,
        state_dir=real_state,
    )

    item_id, published = write_draft(
        draft,
        root,
        layout=layout,
        config=config,
        state_dir=real_state,
        target=target,
        session=session,
    )
    if published is None:
        synced = sync_shared_pool(config.paths, real_state)
        warnings = list(synced.warnings)
        if item_id in synced.refused_ids:
            raise ValidationError("; ".join(warnings))
    else:
        warnings = list(published.warnings)
    record_request(
        bookmark,
        layout,
        target,
        session=session,
        host_config=host_config,
        reason="",
        force_extract=False,
        summaries=[{"id": item_id, "summary": draft.summary}],
    )
    commit_validated_pool_snapshot(
        layout,
        draft.pool,
        state_dir=real_state,
        message=f"agentkit-memory: write {item_id}",
        warnings=warnings,
    )
    return item_id, warnings
