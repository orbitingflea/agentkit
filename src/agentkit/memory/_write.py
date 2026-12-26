"""Add one item that the working agent wrote, under the same checks as an Extractor item."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agentkit._source_hash import normalize_excerpt
from agentkit.agent import (
    AgentKitAgentError,
    SessionEvent,
    SessionStreamBatch,
    SessionTarget,
    render_session_view,
)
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
    record_written_item,
    target_key,
)
from agentkit.memory._extract_io import (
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

_MESSAGE_KINDS = frozenset({"user", "agent_message", "assistant"})
_SHELL_TOOL_FIELDS: Mapping[str, str] = {
    "bash": "command",
    "command_execution": "command",
    "shell_command": "command",
    "shell": "command",
    "local_shell_call": "command",
    "exec": "command",
    "exec_command": "cmd",
    "run_command": "CommandLine",
}
_WRITE_CMD_RE = re.compile(
    r"(?:^|&&|\|\||[;|\n])[ \t]*"
    r"(?:[A-Za-z_][A-Za-z0-9_]*=\S+[ \t]+)*"
    r"(?:\S+/)?agentkit[ \t]+memory[ \t]+write(?=[ \t\r\n;|&]|$)"
)
_SHELL_WRAP_RE = re.compile(
    r"^(?:\S+/)?(?:bash|sh|zsh)[ \t]+-(?:c|lc)[ \t]+(['\"])(.*)\1$",
    re.DOTALL,
)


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


def _shell_command(event: SessionEvent) -> str | Sequence[str] | None:
    if not event.tool_name:
        return None
    low = event.tool_name.strip().lower()
    field = (
        "command"
        if low.endswith(("_bash", ".bash", "/bash", ":bash"))
        else _SHELL_TOOL_FIELDS.get(low)
    )
    if field is None:
        return None
    if isinstance(event.args, str):
        return event.args
    if not isinstance(event.args, Mapping):
        return None
    val = event.args.get(field)
    if val is None:
        target = field.lower()
        val = next(
            (
                v
                for k, v in event.args.items()
                if isinstance(k, str) and k.lower() == target
            ),
            None,
        )
    if isinstance(val, str) or (
        isinstance(val, Sequence) and all(isinstance(part, str) for part in val)
    ):
        return val
    return None


def _is_write_command(event: SessionEvent) -> bool:
    command = _shell_command(event)
    if command is None:
        return False
    if isinstance(command, str):
        if _WRITE_CMD_RE.search(command):
            return True
        wrapped = _SHELL_WRAP_RE.match(command.strip())
        return (
            wrapped is not None and _WRITE_CMD_RE.search(wrapped.group(2)) is not None
        )
    words = list(command)
    if (
        len(words) == 3
        and os.path.basename(words[0]) in {"bash", "sh", "zsh"}
        and words[1] in {"-c", "-lc"}
    ):
        return _WRITE_CMD_RE.search(words[2]) is not None
    while words and "=" in words[0] and words[0].partition("=")[0].isidentifier():
        words.pop(0)
    return (
        len(words) >= 3
        and os.path.basename(words[0]) == "agentkit"
        and words[1] == "memory"
        and words[2] == "write"
    )


def _iter_arg_values(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        if value.strip():
            yield value
    elif isinstance(value, (bool, int, float)):
        yield str(value)
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _iter_arg_values(item)
    elif isinstance(value, list):
        if value and all(isinstance(item, str) for item in value):
            joined = " ".join(item.strip() for item in value if item.strip())
            if joined:
                yield joined
        else:
            for item in value:
                yield from _iter_arg_values(item)


def _event_holds_quote(event: SessionEvent, wanted: str) -> bool:
    if event.kind in _MESSAGE_KINDS:
        return wanted in normalize_excerpt(event.text)
    if event.kind != "tool_call" or _is_write_command(event):
        return False
    call_only = render_session_view(
        (replace(event, is_error=False, output=None, text=""),)
    ).removeprefix("Tool: ")
    if wanted not in normalize_excerpt(call_only):
        return False
    return any(
        wanted in normalize_excerpt(part) for part in _iter_arg_values(event.args)
    )


def _find_quote(stream: SessionStreamBatch, quote: str) -> int | None:
    """Return the latest user message that holds `quote`, else the latest other place.

    A call of this command does not count.
    """
    wanted = normalize_excerpt(quote)
    if not wanted:
        return None
    found = [
        (raw.kind == "user", event.seq)
        for event in stream.events
        if (raw := event.event) is not None and _event_holds_quote(raw, wanted)
    ]
    return max(found)[1] if found else None


def _check_evidence(
    item: NewItem,
    *,
    target: SessionTarget,
    pools: Sequence[Pool],
    session: str,
    delivered_ids: frozenset[str],
) -> _ValidatedDraft:
    """Check `item` as an Extractor draft.

    The transcript can keep an error message, so an error does not repeat the quote.
    """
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
    for number, quote in enumerate(item.quotes, 1):
        line = _find_quote(stream, quote)
        if line is None:
            raise ValidationError(
                f"quote {number} is not verbatim text of one message or tool call "
                "of this session"
            )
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
    ctx = load_session_context(session, state_dir=real_state)
    target = ctx.target
    if target is None or target.check() != "live":
        raise ValidationError(f"session has no readable transcript: {session!r}")
    for pool in pools:
        recover_pending_tx(real_state, pool)

    delivered_ids = frozenset((*ctx.injected, *ctx.read))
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
    record_written_item(bookmark, target, item_id=item_id, summary=draft.summary)
    commit_validated_pool_snapshot(
        layout,
        draft.pool,
        state_dir=real_state,
        message=f"agentkit-memory: write {item_id}",
        warnings=warnings,
    )
    return item_id, warnings
