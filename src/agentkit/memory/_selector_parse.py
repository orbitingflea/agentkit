"""Selector JSON reply parsing and cross-page channel nomination merging."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from agentkit.memory._session_state import _clamp_grade

_MAX_MATCHED_CHANNELS = 2
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ParsedPick:
    """One parsed `(item_id, grade)` selection from a selector model reply."""

    id: str
    grade: int


@dataclass(frozen=True, slots=True)
class RootReply:
    """Parsed Wave 0 root reply with nominated channels and buffered item picks."""

    channels: tuple[tuple[str, int], ...]
    picks: tuple[ParsedPick, ...]
    parsed: bool


@dataclass(frozen=True, slots=True)
class ChannelReply:
    """Parsed `global` or matched channel reply with graded item picks."""

    picks: tuple[ParsedPick, ...]
    parsed: bool


def _extract_picks_from_obj(obj: Mapping[str, Any]) -> list[ParsedPick] | None:
    if "picks" in obj:
        raw_picks = obj["picks"]
        if not isinstance(raw_picks, list):
            return None
        best: dict[str, int] = {}
        order: list[str] = []
        for entry in raw_picks:
            item_id: str | None = None
            grade = 2
            if isinstance(entry, str) and entry.strip():
                item_id = entry.strip()
            elif (
                isinstance(entry, Sequence)
                and not isinstance(entry, (str, bytes))
                and len(entry) >= 1
                and isinstance(entry[0], str)
                and entry[0].strip()
            ):
                item_id = entry[0].strip()
                if len(entry) >= 2:
                    grade = _clamp_grade(entry[1])
            elif (
                isinstance(entry, Mapping)
                and isinstance(entry.get("id"), str)
                and entry["id"].strip()
            ):
                item_id = entry["id"].strip()
                grade = _clamp_grade(entry.get("grade", 2))
            if item_id is not None:
                if item_id not in best:
                    best[item_id] = grade
                    order.append(item_id)
                elif grade > best[item_id]:
                    best[item_id] = grade
        return [ParsedPick(id=i, grade=best[i]) for i in order]
    if "ids" in obj:
        raw_ids = obj["ids"]
        if not isinstance(raw_ids, list):
            return None
        ids = list(
            dict.fromkeys(
                s.strip() for s in raw_ids if isinstance(s, str) and s.strip()
            )
        )
        return [ParsedPick(id=i, grade=2) for i in ids]
    return None


def _extract_channels_from_obj(
    obj: Mapping[str, Any],
) -> list[tuple[str, int]] | None:
    if "channels" not in obj:
        return None
    raw_ch = obj["channels"]
    if not isinstance(raw_ch, list):
        return None
    seen: dict[str, int] = {}
    order: list[str] = []
    for pos, entry in enumerate(raw_ch):
        slug: str | None = None
        score = max(1, 3 - pos)
        if isinstance(entry, str) and entry.strip():
            slug = entry.strip()
        elif (
            isinstance(entry, Sequence)
            and not isinstance(entry, (str, bytes))
            and len(entry) >= 1
            and isinstance(entry[0], str)
            and entry[0].strip()
        ):
            slug = entry[0].strip()
            if len(entry) >= 2:
                score = _clamp_grade(entry[1])
        elif (
            isinstance(entry, Mapping)
            and isinstance(entry.get("slug"), str)
            and entry["slug"].strip()
        ):
            slug = entry["slug"].strip()
            score = _clamp_grade(entry.get("grade", score))
        if slug is not None:
            if slug not in seen:
                seen[slug] = score
                order.append(slug)
            elif score > seen[slug]:
                seen[slug] = score
    return [(slug, seen[slug]) for slug in order]


def _iter_json_objects(reply: str) -> list[Mapping[str, Any]]:
    stripped = reply.strip()
    if not stripped:
        return []
    found: list[Mapping[str, Any]] = []
    try:
        top = json.loads(stripped)
        if isinstance(top, Mapping):
            return [top]
    except ValueError:
        pass
    for match in _CODE_FENCE_RE.finditer(stripped):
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
    while (idx := stripped.find("{", pos)) != -1:
        try:
            obj, end = decoder.raw_decode(stripped, idx)
        except ValueError:
            pos = idx + 1
            continue
        if isinstance(obj, Mapping):
            found.append(obj)
        pos = max(end, idx + 1)
    return found


def parse_root_reply(reply: str) -> RootReply:
    """Parse a Wave 0 `root` JSON reply containing `channels` and `picks`."""
    for obj in _iter_json_objects(reply):
        has_ch = "channels" in obj
        has_pk = "picks" in obj or "ids" in obj
        if not has_ch and not has_pk:
            continue
        channels = _extract_channels_from_obj(obj) if has_ch else []
        picks = _extract_picks_from_obj(obj) if has_pk else []
        if channels is not None and picks is not None:
            return RootReply(
                channels=tuple(channels),
                picks=tuple(picks),
                parsed=True,
            )
    return RootReply(channels=(), picks=(), parsed=False)


def parse_channel_reply(reply: str) -> ChannelReply:
    """Parse a `global` or matched channel JSON reply containing graded `picks`."""
    for obj in _iter_json_objects(reply):
        picks = _extract_picks_from_obj(obj)
        if picks is not None:
            return ChannelReply(picks=tuple(picks), parsed=True)
    return ChannelReply(picks=(), parsed=False)


def merge_channel_nominations(
    page_nominations: Sequence[Sequence[tuple[str, int]]],
    valid_matched_slugs: set[str] | frozenset[str],
) -> tuple[str, ...]:
    """Merge channel nominations across paginated `root` replies into `<= 2` channels."""
    best_score: dict[str, int] = {}
    counts: dict[str, int] = {}
    first_order: dict[str, int] = {}
    seq = 0
    for page in page_nominations:
        seen_on_page: set[str] = set()
        for slug, score in page:
            if slug not in valid_matched_slugs:
                continue
            if slug not in best_score or score > best_score[slug]:
                best_score[slug] = score
            if slug not in seen_on_page:
                seen_on_page.add(slug)
                counts[slug] = counts.get(slug, 0) + 1
            if slug not in first_order:
                first_order[slug] = seq
                seq += 1
    ranked = sorted(
        best_score,
        key=lambda s: (-best_score[s], -counts[s], first_order[s], s),
    )
    return tuple(ranked[:_MAX_MATCHED_CHANNELS])
