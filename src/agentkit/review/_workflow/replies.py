"""JSON extraction and reply parsers for workflow stages."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from agentkit.review import Finding

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL)
_MAX_LOCATION_CHARS = 500
_MAX_PROBLEM_CHARS = 4000


def _require_text(
    obj: Mapping[str, Any], key: str, label: str, max_chars: int | None = None
) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not (text := val.strip()):
        raise ValueError(f"{label} must be a non-empty string")
    if max_chars is not None and len(text) > max_chars:
        raise ValueError(f"{label} exceeds {max_chars} characters")
    return text


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    matches = _JSON_FENCE_RE.findall(text)
    if matches:
        for candidate in reversed(matches):
            body = candidate.strip()
            if body.startswith("{"):
                try:
                    parsed = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    return parsed
    if not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise TypeError("reply JSON must be an object")
    return parsed


def _parse_find(raw: str) -> list[tuple[str, str]]:
    obj = _extract_json_object(raw)
    issues = obj.get("issues")
    if not isinstance(issues, list):
        raise TypeError("missing list field 'issues'")
    out: list[tuple[str, str]] = []
    for i, item in enumerate(issues):
        if not isinstance(item, dict):
            raise TypeError(f"issues[{i}] must be an object")
        loc = _require_text(
            item, "location", f"issues[{i}].location", _MAX_LOCATION_CHARS
        )
        prob = _require_text(
            item, "problem", f"issues[{i}].problem", _MAX_PROBLEM_CHARS
        )
        out.append((loc, prob))
    return out


def _parse_dedupe(
    raw: str, items_by_id: Mapping[str, Finding]
) -> list[tuple[str, list[str]]]:
    obj = _extract_json_object(raw)
    dups = obj.get("duplicates")
    if not isinstance(dups, list):
        raise TypeError("missing list field 'duplicates'")
    used: set[str] = set()
    groups: list[tuple[str, list[str]]] = []
    for i, entry in enumerate(dups):
        if not isinstance(entry, dict):
            raise TypeError(f"duplicates[{i}] must be an object")
        keep = entry.get("keep")
        drop = entry.get("drop")
        if not isinstance(keep, str) or keep not in items_by_id:
            raise ValueError(f"duplicates[{i}].keep must be a known finding id")
        if (
            not isinstance(drop, list)
            or not drop
            or not all(isinstance(d, str) for d in drop)
        ):
            raise ValueError(f"duplicates[{i}].drop must be a non-empty list of ids")
        if keep in used:
            raise ValueError(f"id {keep!r} listed twice")
        used.add(keep)
        for d in drop:
            if d not in items_by_id:
                raise ValueError(f"duplicates[{i}].drop contains an unknown finding id")
            if d in used:
                raise ValueError(f"id {d!r} listed twice")
            used.add(d)
        groups.append((keep, list(drop)))
    return groups


def _parse_vote(
    raw: str, expected_ids: set[str], allowed_verdicts: set[str]
) -> dict[str, tuple[str, str]]:
    obj = _extract_json_object(raw)
    votes = obj.get("votes")
    if not isinstance(votes, list):
        raise TypeError("missing list field 'votes'")
    result: dict[str, tuple[str, str]] = {}
    for i, entry in enumerate(votes):
        if not isinstance(entry, dict):
            raise TypeError(f"votes[{i}] must be an object")
        fid = entry.get("id")
        verdict = entry.get("verdict")
        if not isinstance(fid, str) or fid not in expected_ids:
            raise ValueError(f"votes[{i}].id must be a known finding id")
        if fid in result:
            raise ValueError(f"duplicate vote for {fid!r}")
        if not isinstance(verdict, str) or verdict not in allowed_verdicts:
            raise ValueError(
                f"votes[{i}].verdict must be one of {sorted(allowed_verdicts)}"
            )
        result[fid] = (verdict, _require_text(entry, "reason", f"votes[{i}].reason"))
    missing = sorted(expected_ids - set(result))
    if missing:
        raise ValueError(f"missing vote(s) for {', '.join(missing)}")
    return result


def _parse_classify(raw: str, allowed_choices: set[str]) -> tuple[str, str]:
    obj = _extract_json_object(raw)
    choice = obj.get("choice")
    if not isinstance(choice, str) or choice not in allowed_choices:
        raise ValueError(f"choice must be one of {sorted(allowed_choices)}")
    return choice, _require_text(obj, "reason", "reason")
