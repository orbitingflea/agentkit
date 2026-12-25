"""Ledger of the posts that the selector still has to deliver to a session.

A plan is saved before its first post is sent. A post stays in the plan with the same key
and text until it has a receipt, also when a later batch replaces the plan.
"""

from __future__ import annotations

import contextlib
import datetime
from collections.abc import Collection
from pathlib import Path

from agentkit.agent import SessionTarget
from agentkit.memory import AgentKitMemoryError
from agentkit.memory._session_state import (
    _SELECTOR_LOG_FILENAME,
    SessionDelivery,
    _append_jsonl,
    _load_session_state,
    _locked_session,
    _session_path,
    _validate_session_id,
)


def load_delivery(state_dir: Path, session: str, batch: str) -> SessionDelivery | None:
    """Return the saved plan of `batch`, or None if the session has no such plan."""
    _validate_session_id(session)
    delivery = _load_session_state(_session_path(state_dir, session)).delivery
    return delivery if delivery is not None and delivery.batch == batch else None


def open_delivery(
    state_dir: Path,
    session: str,
    delivery: SessionDelivery,
    *,
    target: SessionTarget | None = None,
) -> None:
    """Save the plan of a new batch, which carries the unsent posts of the earlier plan."""
    _validate_session_id(session)
    with _locked_session(state_dir, session) as state:
        if target is not None:
            state.target = target.to_dict()
        state.delivery = delivery
        if not delivery.posts:
            state.round = delivery.round


def confirm_posts(state_dir: Path, session: str, receipts: Collection[str]) -> None:
    """Record and log each pending post in `receipts`; the last one completes the round."""
    _validate_session_id(session)
    with _locked_session(state_dir, session) as state:
        delivery = state.delivery
        if delivery is None:
            return
        for post in [p for p in delivery.posts if p.key in receipts]:
            state.apply_post(post, delivery.round)
            delivery.posts.remove(post)
            row = {
                **delivery.log,
                "ts": datetime.datetime.now(datetime.UTC).isoformat(),
                "status": "ok",
                "newly_injected": [item["id"] for item in post.items],
            }
            with contextlib.suppress(AgentKitMemoryError, OSError):
                _append_jsonl(state_dir, _SELECTOR_LOG_FILENAME, row)
        if not delivery.posts:
            state.round = delivery.round
