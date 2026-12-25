"""Ledger of the posts that one selector batch still has to deliver to a session.

A batch plan is saved before its first post is sent and never recomputed, so a retry
sends exactly the posts that have no receipt.
"""

from __future__ import annotations

import contextlib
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
    """Save the plan of a new batch, replacing the plan of any earlier batch."""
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
                "status": "ok",
                "newly_injected": [item["id"] for item in post.items],
            }
            with contextlib.suppress(AgentKitMemoryError, OSError):
                _append_jsonl(state_dir, _SELECTOR_LOG_FILENAME, row)
        if not delivery.posts:
            state.round = delivery.round
