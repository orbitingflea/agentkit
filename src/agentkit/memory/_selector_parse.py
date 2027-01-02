"""Selector JSON reply parsing and cross-page channel nomination merging."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# The root prompt asks for more channels than Wave 1 opens: a model that may name fewer
# stops after two or three and leaves out channels with useful notes.
RANKED_CHANNELS = 16
MAX_MATCHED_CHANNELS = 12
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class RootReply:
    """Parsed Wave 0 root reply with nominated channels and buffered item picks."""

    channels: tuple[str, ...]
    picks: tuple[str, ...]


def _names(raw: object) -> tuple[str, ...] | None:
    """Return the distinct names in reply order, or None when `raw` is not a list."""
    if not isinstance(raw, list):
        return None
    heads = (entry[0] if isinstance(entry, list) and entry else entry for entry in raw)
    return tuple(
        dict.fromkeys(
            head.strip() for head in heads if isinstance(head, str) and head.strip()
        )
    )


def _iter_json_objects(reply: str) -> list[Mapping[str, Any]]:
    found: list[Mapping[str, Any]] = []
    for match in _CODE_FENCE_RE.finditer(reply):
        try:
            obj = json.loads(match.group(1).strip())
            if isinstance(obj, Mapping):
                found.append(obj)
        except ValueError:
            continue
    if found:
        return found
    decoder = json.JSONDecoder()
    pos = 0
    while (idx := reply.find("{", pos)) != -1:
        try:
            obj, end = decoder.raw_decode(reply, idx)
        except ValueError:
            pos = idx + 1
            continue
        found.append(obj)
        pos = end
    return found


def parse_root_reply(reply: str) -> RootReply | None:
    """Parse a Wave 0 `root` JSON reply containing `channels` and `picks`."""
    for obj in _iter_json_objects(reply):
        if "channels" not in obj and "picks" not in obj:
            continue
        channels = _names(obj.get("channels", []))
        picks = _names(obj.get("picks", []))
        if channels is not None and picks is not None:
            return RootReply(channels, picks)
    return None


def parse_channel_reply(reply: str) -> tuple[str, ...] | None:
    """Parse the `picks` of a `global` or matched channel JSON reply."""
    for obj in _iter_json_objects(reply):
        picks = _names(obj.get("picks"))
        if picks is not None:
            return picks
    return None


def parse_check_reply(reply: str) -> dict[str, int] | None:
    """Parse the `{id: [step, score]}` JSON reply of the check wave."""
    for obj in _iter_json_objects(reply):
        scores: dict[str, int] = {}
        for item_id, entry in obj.items():
            score = entry[-1] if isinstance(entry, list) and entry else entry
            if (
                isinstance(score, (int, float))
                and not isinstance(score, bool)
                and 0 <= score <= 10
            ):
                scores[item_id] = math.floor(score)
        if scores:
            return scores
    return None


def merge_channel_nominations(
    page_nominations: Sequence[Sequence[str]],
    valid_matched_slugs: set[str] | frozenset[str],
    *,
    limit: int | None = MAX_MATCHED_CHANNELS,
) -> tuple[str, ...]:
    """Merge the channels of the `root` pages, those named first on a page first."""
    ranks: dict[str, list[int]] = {}
    for page in page_nominations:
        named = [slug for slug in page if slug in valid_matched_slugs]
        for rank, slug in enumerate(named):
            ranks.setdefault(slug, []).append(rank)
    ranked = sorted(ranks, key=lambda s: (min(ranks[s]), -len(ranks[s])))
    return tuple(ranked if limit is None else ranked[:limit])
