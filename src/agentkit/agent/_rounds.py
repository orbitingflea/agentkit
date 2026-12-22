"""The proven rule for when a helper moves its bookmark."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from agentkit.agent._session_reader import read_answer


class RoundBatch(NamedTuple):
    """The queued events of one round, and a text that names where its content ends."""

    events: Sequence[str]
    end: str


class RoundOutcome(NamedTuple):
    """What follows a round. `skipped` names the plugins that the bookmark leaves behind."""

    saves: bool
    clears_queue: bool
    skipped: list[str]
    tries: int


def round_covers(old: RoundBatch, new: RoundBatch) -> bool:
    """Return whether a plugin that finished `old` has also finished `new`."""
    request = {"op": "covers", "old": old._asdict(), "new": new._asdict()}
    return read_answer(request)["covers"]


def settle_round(
    plugins: Sequence[str],
    finished: Sequence[str],
    *,
    counts: bool,
    is_hopeless: bool,
    has_more: bool,
    tries: int,
    limit: int,
) -> RoundOutcome:
    """Return whether the bookmark moves after a round that left `finished` plugins done."""
    answer = read_answer(
        {
            "op": "settle",
            "plugins": plugins,
            "finished": finished,
            "counts": counts,
            "is_hopeless": is_hopeless,
            "has_more": has_more,
            "tries": tries,
            "limit": limit,
        }
    )
    return RoundOutcome(**answer)
