"""Check wave of the selector: one call grades every candidate against the rules and the session."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from agentkit._markdown import render
from agentkit.memory._delivery import undelivered_ids
from agentkit.memory._delivery_state import state_with_unsent
from agentkit.memory._hook_policy import worktree_root
from agentkit.memory._selector_format import PageSpec
from agentkit.memory._selector_snapshot import SelectorSnapshot
from agentkit.memory._session_state import SessionTask

CHECK_KEY = "check"


def read_rules(options: Mapping[str, Any], raw_cwd: str) -> str:
    """Join the `rules_files`; a relative path is a file of the repository of the session."""
    root = worktree_root(raw_cwd)
    texts: list[str] = []
    for raw in options.get("rules_files", ()):
        path = Path(raw).expanduser()
        if not path.is_absolute():
            if root is None or not (root / path).is_file():
                continue
            path = root / path
        try:
            texts.append(path.read_text(encoding="utf-8", errors="replace").strip())
        except OSError as exc:
            logging.getLogger(__name__).warning("cannot read a rules file: %s", exc)
    return "\n\n".join(texts)


def format_session(turn_header: str, task: SessionTask) -> str:
    parts = [turn_header]
    if task.first_request:
        parts.append(render("memory/selector#first_request", text=task.first_request))
    if task.latest_request != task.first_request:
        parts.append(render("memory/selector#latest_request", text=task.latest_request))
    if task.activity:
        parts.append(render("memory/selector#latest_activity", text=task.activity))
    return "\n".join(parts)


def build_check_spec(
    candidates: Sequence[str],
    snapshot: SelectorSnapshot,
    *,
    state_dir: Path,
    session_id: str,
    session: str,
    rules: str,
) -> PageSpec | None:
    """Build the check request for the candidates that the session does not have yet."""
    state = state_with_unsent(state_dir, session_id)
    ids = sorted(
        undelivered_ids(
            candidates,
            snapshot,
            session_round=state.round,
            injected=state.injected,
            read_map=state.read,
            seen_conflicts=state.seen_conflicts,
        )
    )
    if not ids:
        return None
    system_prompt = render("memory/selector#check")
    if rules:
        system_prompt += render("memory/selector#rules", text=rules)
    notes = "\n".join(
        render(
            "memory/selector#note",
            id=item.id,
            date=item.as_of,
            summary=item.summary,
            body=item.body.strip(),
        )
        for item in map(snapshot.items.__getitem__, ids)
    )
    return PageSpec(
        CHECK_KEY,
        system_prompt,
        render("memory/selector#session_so_far", text=session, notes=notes),
        frozenset(ids),
    )
