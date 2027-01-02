"""Weighted launch-distribution parsing, sampling, resumption, and telemetry."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from agentkit.helper import Config, Talk
from agentkit.helper._fs import finite_nonneg


@dataclass(frozen=True, slots=True)
class LaunchOption:
    config: dict[str, Any]
    weight: float


LaunchDistribution = tuple[LaunchOption, ...]


def _parse_weight(raw: Any) -> float:
    if (weight := finite_nonneg(raw)) is None:
        raise ValueError("launch weight must be a finite non-negative number")
    return weight


def _parse_entry(entry: Any) -> LaunchOption:
    if not isinstance(entry, Mapping):
        raise TypeError("each launch entry must be a table")
    if not all(isinstance(k, str) for k in entry):
        raise TypeError("launch entry keys must be strings")
    weight = _parse_weight(entry["weight"]) if "weight" in entry else 1.0
    clean = {k: v for k, v in entry.items() if k != "weight"}
    if not clean:
        raise ValueError("launch entry must define launch settings")
    return LaunchOption(config=clean, weight=weight)


def parse_launch_distribution(raw: Any) -> LaunchDistribution:
    if isinstance(raw, Mapping):
        entries: Sequence[Any] = (raw,)
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        if not raw:
            raise ValueError("launch list must not be empty")
        entries = raw
    else:
        raise TypeError("launch must be a table or non-empty list of tables")
    options = tuple(_parse_entry(entry) for entry in entries)
    try:
        total = math.fsum(opt.weight for opt in options)
    except OverflowError as exc:
        raise ValueError("launch weights must have a finite positive total") from exc
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("launch weights must have a finite positive total")
    return options


def parse_request_launches(raw: Any) -> dict[str, LaunchDistribution]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise TypeError("request_launches must be a table")
    out: dict[str, LaunchDistribution] = {}
    for name, entry in raw.items():
        if not isinstance(name, str):
            raise TypeError("request_launches keys must be strings")
        if not name:
            raise ValueError("request_launches keys must not be empty")
        out[name] = parse_launch_distribution(entry)
    return out


def sample_launch(dist: LaunchDistribution) -> dict[str, Any]:
    positive = [opt for opt in dist if opt.weight > 0.0]
    weights = [opt.weight for opt in positive]
    return dict(random.choices(positive, weights=weights, k=1)[0].config)


def _canonical_json(obj: Any) -> str | None:
    try:
        return json.dumps(obj, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return None


def resumed_launch(dist: LaunchDistribution, talk: Talk) -> dict[str, Any] | None:
    if "launch" not in talk:
        return None
    saved_key = _canonical_json(talk["launch"])
    if saved_key is None:
        return None
    for opt in dist:
        if opt.weight > 0.0 and _canonical_json(opt.config) == saved_key:
            return dict(opt.config)
    return None


def launch_telemetry(launch: Mapping[str, Any]) -> dict[str, str]:
    return {
        k: v for k in ("runner", "model") if isinstance(v := launch.get(k), str) and v
    }


def with_launch(helper_cfg: Config, launch: Mapping[str, Any]) -> dict[str, Any]:
    return {**helper_cfg, "launch": dict(launch)}
