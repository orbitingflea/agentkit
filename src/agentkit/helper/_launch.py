"""Weighted launch-distribution parsing, sampling, resumption, and telemetry."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from agentkit.helper import Config, Talk


@dataclass(frozen=True, slots=True)
class LaunchOption:
    config: dict[str, Any]
    weight: float


@dataclass(frozen=True, slots=True)
class LaunchDistribution:
    options: tuple[LaunchOption, ...]


def _parse_weight(raw: Any) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError("launch weight must be a finite non-negative number")
    try:
        weight = float(raw)
    except OverflowError as exc:
        raise ValueError("launch weight must be a finite non-negative number") from exc
    if not math.isfinite(weight) or weight < 0.0:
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
    return LaunchDistribution(options=options)


def sample_launch(
    dist: LaunchDistribution,
    *,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    positive = [opt for opt in dist.options if opt.weight > 0.0]
    if not positive:
        raise ValueError("launch distribution has no positive-weight entries")
    if len(positive) == 1:
        return dict(positive[0].config)
    weights = [opt.weight for opt in positive]
    picker = random if rng is None else rng
    return dict(picker.choices(positive, weights=weights, k=1)[0].config)


def resolve_launch(
    raw: Any,
    *,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    return sample_launch(parse_launch_distribution(raw), rng=rng)


def _canonical_json(obj: Any) -> str | None:
    try:
        return json.dumps(obj, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return None


def resumed_launch(dist: LaunchDistribution, talk: Talk) -> dict[str, Any] | None:
    positive = [opt.config for opt in dist.options if opt.weight > 0.0]
    if "launch" not in talk:
        return dict(positive[0]) if len(positive) == 1 else None
    saved = talk["launch"]
    saved_key = _canonical_json(saved)
    if saved_key is None:
        return None
    for cfg in positive:
        if _canonical_json(cfg) == saved_key:
            return dict(cfg)
    return None


def launch_telemetry(launch: Mapping[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    runner = launch.get("runner")
    if isinstance(runner, str) and runner:
        out["runner"] = runner
    elif runner is not None:
        name = getattr(runner, "name", None)
        if isinstance(name, str) and name:
            out["runner"] = name
    model = launch.get("model")
    if isinstance(model, str) and model:
        out["model"] = model
    return out


def with_launch(helper_cfg: Config, launch: Mapping[str, Any]) -> dict[str, Any]:
    return {**helper_cfg, "launch": dict(launch)}
