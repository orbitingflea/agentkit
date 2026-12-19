"""Temporary Slice 6 v2-to-v3 rebuild and dry-run reporting toolkit."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentkit.memory import (
    HostConfig,
    OrganizerResult,
    Pool,
    RunnerFn,
    SeatProfile,
    ValidationError,
)
from agentkit.memory._locks import read_regular_bytes
from agentkit.memory._routing import ChannelScan
from agentkit.memory._runners import _invoke_runner, _resolve_seat_runner
from agentkit.memory._types import _CatalogLineMixin

DEFAULT_BATCH_SIZE: int = 20
DEFAULT_MAX_ITEMS_PER_PAGE: int = 400
DEFAULT_REPORT_SEED: int = 42
DEFAULT_SAMPLE_SIZE: int = 30
_STATE_DIRNAME = "state"


def rebuild_state_dir(work_dir: Path) -> Path:
    """Return the rebuild toolkit's isolated state directory under `work_dir`."""
    return work_dir / _STATE_DIRNAME


def read_json_dict(path: Path, *, label: str) -> dict[str, Any]:
    """Read a regular non-symlink UTF-8 JSON object file, raising `ValidationError` on failure."""
    if path.is_symlink():
        raise ValidationError(f"{label} cannot be a symlink: {path}")
    raw = read_regular_bytes(path)
    if raw is None:
        raise ValidationError(f"{label} must be a regular file: {path}")
    try:
        data: Any = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"invalid {label} {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError(f"{label} must be a JSON object: {path}")
    return data


@dataclass(frozen=True, slots=True)
class LegacyItem(_CatalogLineMixin):
    """One Flat v2 memory item parsed from `<pool>/items/<id>.md`."""

    id: str
    pool: Pool
    keywords: str
    summary: str
    sources: tuple[str, ...]
    body: str
    path: Path
    sha256: str
    git_recorded_at: str | None = None


@dataclass(frozen=True, slots=True)
class TaxonomyChannel:
    """One seed channel proposed during natural clustering for Human Checkpoint 1."""

    slug: str
    label: str
    scan: ChannelScan
    rationale: str = ""
    sample_legacy_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ChannelTaxonomy:
    """Human-reviewable initial v3 channel taxonomy produced from a legacy catalog."""

    version: int
    generated_at: str
    channels: tuple[TaxonomyChannel, ...]
    pool_counts: Mapping[str, int] = field(default_factory=dict)

    def by_slug(self) -> dict[str, TaxonomyChannel]:
        return {ch.slug: ch for ch in self.channels}


def select_strong_seat(config: HostConfig) -> SeatProfile:
    """Choose the strong rebuild model seat (compactor profile when available, else extractor)."""
    if config.compactor.profile is not None:
        return config.compactor.profile
    return config.extractor.profile


def run_model_prompt(
    prompt: str,
    *,
    seat: SeatProfile,
    config: HostConfig,
    runner_override: Mapping[str, RunnerFn] | None = None,
    call_id: str = "rebuild-v3",
) -> OrganizerResult:
    """Execute one stateless tool-less rebuild prompt against the configured runner."""
    runner = _resolve_seat_runner(seat.runner, config, runner_override, reason=call_id)
    return _invoke_runner(
        prompt=prompt,
        seat=seat,
        timeout_seconds=max(
            config.compactor.timeout_seconds, config.extractor.timeout_seconds
        ),
        runner=runner,
        tmp_prefix="agentkit-memory-rebuild-v3-",
    )


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_MAX_ITEMS_PER_PAGE",
    "DEFAULT_REPORT_SEED",
    "DEFAULT_SAMPLE_SIZE",
    "ChannelTaxonomy",
    "LegacyItem",
    "TaxonomyChannel",
    "read_json_dict",
    "rebuild_state_dir",
    "run_model_prompt",
    "select_strong_seat",
]
