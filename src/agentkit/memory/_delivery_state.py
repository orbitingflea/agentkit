"""Ledger of the posts that the selector still has to deliver to a session.

A plan is saved before its first post is sent. A post stays in the plan with the same key
and text until it has a receipt or a compaction replay shows its cards, also when a later
batch replaces the plan.
"""

from __future__ import annotations

import contextlib
import copy
import datetime
import secrets
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agentkit.memory import AgentKitMemoryError
from agentkit.memory._delivery import DeliveryChunk, undelivered_ids
from agentkit.memory._selector_snapshot import SelectorSnapshot
from agentkit.memory._session_state import (
    _SELECTOR_LOG_FILENAME,
    PendingPost,
    SessionDelivery,
    _append_jsonl,
    _load_session_state,
    _locked_session,
    _session_path,
    _SessionState,
    _validate_session_id,
)


def pending_posts(chunks: Sequence[DeliveryChunk]) -> list[PendingPost]:
    """Give the posts of one new plan their keys."""
    # Keys never repeat, so a receipt always names one exact post.
    plan_id = secrets.token_hex(4)
    return [
        PendingPost(
            key=f"{plan_id}-{idx}",
            text=chunk.text,
            items=[asdict(meta) for meta in chunk.delivered_items],
            seen_conflicts=dict(chunk.delivered_conflicts),
        )
        for idx, chunk in enumerate(chunks, start=1)
    ]


def load_delivery(state_dir: Path, session: str) -> SessionDelivery | None:
    """Return the saved plan of the latest batch of `session`, if any."""
    _validate_session_id(session)
    return _load_session_state(_session_path(state_dir, session)).delivery


def with_unsent(state: _SessionState) -> _SessionState:
    """Return a copy of `state` as it will be after the delivery of all unsent posts."""
    planned = copy.deepcopy(state)
    for post in planned.delivery.posts if planned.delivery is not None else ():
        planned.apply_post(post, planned.round + 1)
    return planned


def state_with_unsent(state_dir: Path, session: str) -> _SessionState:
    """Load the state of `session` as it will be after the delivery of all unsent posts."""
    _validate_session_id(session)
    return with_unsent(_load_session_state(_session_path(state_dir, session)))


def session_undelivered(
    item_ids: Sequence[str],
    snapshot: SelectorSnapshot,
    *,
    state_dir: Path,
    session_id: str,
    state: _SessionState | None = None,
) -> tuple[str, ...]:
    """Return the live items of `item_ids` that a delivery to the session would include now."""
    if state is None:
        state = state_with_unsent(state_dir, session_id)
    return undelivered_ids(
        item_ids,
        snapshot,
        session_round=state.round,
        injected=state.injected,
        read_map=state.read,
        seen_conflicts=state.seen_conflicts,
    )


def log_delivery(
    state_dir: Path, log: Mapping[str, Any], item_ids: Sequence[str]
) -> None:
    """Append one confirmed delivery row to the selector log."""
    row = {
        **log,
        "ts": datetime.datetime.now(datetime.UTC).isoformat(),
        "status": "ok",
        "newly_injected": list(item_ids),
    }
    with contextlib.suppress(AgentKitMemoryError, OSError):
        _append_jsonl(state_dir, _SELECTOR_LOG_FILENAME, row)


def settle_posts(
    state: _SessionState, state_dir: Path, posts: Sequence[PendingPost]
) -> None:
    """Record and log unsent `posts` as delivered; the last one completes the round."""
    delivery = state.delivery
    if delivery is None:
        return
    for post in list(posts):
        state.apply_post(post, delivery.round)
        delivery.posts.remove(post)
        log_delivery(state_dir, delivery.log, [item["id"] for item in post.items])
    if not delivery.posts:
        state.round = delivery.round


def settle_replayed_posts(
    state: _SessionState,
    state_dir: Path,
    posts: Sequence[PendingPost],
    replayed_ids: Collection[str],
) -> set[str]:
    """Clear unsent `posts` absorbed by a replay and log only the items it showed."""
    delivery = state.delivery
    if delivery is None:
        return set()
    logged: set[str] = set()
    has_session = isinstance(delivery.log.get("session"), str) and bool(
        delivery.log.get("session")
    )
    for post in list(posts):
        delivery.posts.remove(post)
        shown = [item["id"] for item in post.items if item["id"] in replayed_ids]
        if shown or not post.items:
            log_delivery(state_dir, delivery.log, shown)
            if has_session:
                logged.update(shown)
    if not delivery.posts:
        state.round = delivery.round
    return logged


def confirm_posts(state_dir: Path, session: str, receipts: Collection[str]) -> None:
    """Settle each unsent post that has a receipt in `receipts`."""
    _validate_session_id(session)
    with _locked_session(state_dir, session) as state:
        if state.delivery is not None:
            posts = [p for p in state.delivery.posts if p.key in receipts]
            settle_posts(state, state_dir, posts)
