"""Selector JSON reply parsing and cross-page channel nomination merging."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_MAX_MATCHED_CHANNELS = 2
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class RootReply:
    """Parsed Wave 0 root reply with nominated channels and buffered item picks."""

    channels: dict[str, int]
    picks: dict[str, int]


def _clamp_grade(value: object) -> int:
    if isinstance(value, bool):
        return 2
    if isinstance(value, int):
        return max(1, min(3, value))
    if isinstance(value, float) and math.isfinite(value):
        return max(1, min(3, round(value)))
    return 2


def _graded_names(
    raw: object, key: str, default: Callable[[int], int]
) -> dict[str, int] | None:
    """Return the best grade per name, in reply order, or None when `raw` is not a list."""
    if not isinstance(raw, list):
        return None
    best: dict[str, int] = {}
    for pos, entry in enumerate(raw):
        if isinstance(entry, Mapping):
            entry = [entry.get(key), entry.get("grade", default(pos))]
        elif not isinstance(entry, list):
            entry = [entry]
        name = entry[0] if entry else None
        if not isinstance(name, str) or not name.strip():
            continue
        grade = _clamp_grade(entry[1]) if len(entry) >= 2 else default(pos)
        name = name.strip()
        best[name] = max(grade, best.get(name, 0))
    return best


def _picks(raw: object) -> dict[str, int] | None:
    return _graded_names(raw, "id", lambda _pos: 2)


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
        channels = _graded_names(
            obj.get("channels", []), "slug", lambda pos: max(1, 3 - pos)
        )
        picks = _picks(obj.get("picks", []))
        if channels is not None and picks is not None:
            return RootReply(channels, picks)
    return None


def parse_channel_reply(reply: str) -> dict[str, int] | None:
    """Parse the graded `picks` of a `global` or matched channel JSON reply."""
    for obj in _iter_json_objects(reply):
        picks = _picks(obj.get("picks"))
        if picks is not None:
            return picks
    return None


def merge_channel_nominations(
    page_nominations: Sequence[Mapping[str, int]],
    valid_matched_slugs: set[str] | frozenset[str],
) -> tuple[str, ...]:
    """Merge channel nominations across paginated `root` replies into `<= 2` channels."""
    scores: dict[str, list[int]] = {}
    for page in page_nominations:
        for slug, score in page.items():
            if slug in valid_matched_slugs:
                scores.setdefault(slug, []).append(score)
    ranked = sorted(scores, key=lambda s: (-max(scores[s]), -len(scores[s])))
    return tuple(ranked[:_MAX_MATCHED_CHANNELS])
