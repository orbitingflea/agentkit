"""Public reader for the agent sessions that helpers used recently."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from agentkit.helper._active import RESERVED, ActiveRoots, subdirs
from agentkit.helper._config import ACTIVE_S, FULL_SWEEP_S
from agentkit.helper._fs import finite_nonneg, home, read_regular_text


def _roots(state_root: Path, since: float) -> Iterator[Path | str]:
    index = ActiveRoots(state_root)
    if index.is_complete(time.time(), 2 * FULL_SWEEP_S):
        roots = index.roots()
        listed_at = time.time()
        if since >= listed_at - ACTIVE_S:
            yield from roots
            return
    for session in subdirs(state_root, RESERVED):
        yield from subdirs(session)


def _resume_ids(state: Any, since: float) -> Iterator[str]:
    if not isinstance(state, dict):
        return
    for turn in (state, state.get("partial_turn")):
        talk = turn.get("talk") if isinstance(turn, dict) else None
        if not isinstance(talk, dict):
            continue
        resume_id = talk.get("resume_id")
        at = finite_nonneg(talk.get("at"))
        if isinstance(resume_id, str) and resume_id and (at is None or at >= since):
            yield resume_id


def recent_resume_ids(since: float, *, state_root: Path | None = None) -> set[str]:
    """Return the agent session IDs of the helper talks used at or after `since`.

    Raises OSError or ValueError when any candidate state is unreadable, so a
    caller that deletes transcripts must then delete nothing.
    """
    base = home("XDG_STATE_HOME", ".local/state") if state_root is None else state_root
    found: set[str] = set()
    for root in _roots(base, since):
        path = f"{root}/state.json"
        try:
            if os.lstat(path).st_mtime < since:
                continue
            text = read_regular_text(Path(path))
        except FileNotFoundError:
            continue
        found.update(_resume_ids(json.loads(text), since))
    return found
