"""Resumable per-channel Compactor patrol consolidation and v3 lint verification."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from agentkit.memory import (
    HostConfig,
    LintReport,
    Pool,
    RunnerFn,
    ValidationError,
    lint_store,
    load_routing,
    run_compactor,
)
from agentkit.memory._locks import atomic_write_json, ensure_safe_dir
from agentkit.memory._routing import channel_sort_key
from tools.rebuild_v3 import read_json_dict, rebuild_state_dir, select_strong_seat

CONSOLIDATE_CHECKPOINT_FILENAME = "consolidate-checkpoint.json"
_MAX_CONSOLIDATE_STEPS = 1024


@dataclass(frozen=True, slots=True)
class ConsolidateResult:
    """Summary of per-channel Compactor consolidation across staged v3 pools."""

    completed_channels: tuple[str, ...]
    failed_channel: str | None
    error_message: str
    lint_report: LintReport

    @property
    def ok(self) -> bool:
        return self.failed_channel is None and self.lint_report.ok


def load_consolidate_checkpoint(path: Path) -> tuple[set[str], set[str]]:
    """Load `(completed_channels, deleted_ids)` from `consolidate-checkpoint.json`."""
    if not path.exists():
        return set(), set()
    data = read_json_dict(path, label="consolidate checkpoint")
    if not isinstance(data.get("completed"), list):
        raise ValidationError(f"corrupt consolidate checkpoint: {path}")
    completed = {c for c in data["completed"] if isinstance(c, str)}
    raw_del = data.get("deleted_ids", [])
    deleted_ids = (
        {d for d in raw_del if isinstance(d, str)}
        if isinstance(raw_del, list)
        else set()
    )
    return completed, deleted_ids


def _save_consolidate_ckpt(
    path: Path, completed: set[str], deleted_ids: set[str]
) -> None:
    atomic_write_json(
        path,
        {
            "version": 1,
            "completed": sorted(completed),
            "deleted_ids": sorted(deleted_ids),
        },
    )


def _effective_compactor_config(config: HostConfig) -> HostConfig:
    if config.compactor.enabled and config.compactor.profile is not None:
        return config
    seat = select_strong_seat(config)
    return dataclasses.replace(
        config,
        compactor=dataclasses.replace(config.compactor, enabled=True, profile=seat),
    )


def run_channel_consolidation(
    *,
    staging_synced: Path | None,
    staging_local: Path | None,
    work_dir: Path,
    config: HostConfig,
    runner_override: Mapping[str, RunnerFn] | None = None,
    repo_root: Path | None = None,
) -> ConsolidateResult:
    """Run one resumable Compactor patrol pass per non-empty staged channel, then lint."""
    ensure_safe_dir(work_dir)
    state_dir = rebuild_state_dir(work_dir)
    ensure_safe_dir(state_dir)
    ckpt_path = work_dir / CONSOLIDATE_CHECKPOINT_FILENAME
    completed, deleted_ids = load_consolidate_checkpoint(ckpt_path)

    effective_cfg = _effective_compactor_config(config)
    failed_channel: str | None = None
    error_message = ""

    for pool, root in ((Pool.SYNCED, staging_synced), (Pool.LOCAL, staging_local)):
        if root is None:
            continue
        for _ in range(_MAX_CONSOLIDATE_STEPS):
            routing = load_routing(
                staging_synced,
                staging_local,
                state_dir=state_dir,
                pools=(pool,),
            )
            pool_routing = routing.pools[pool]
            remaining = sorted(
                (
                    slug
                    for slug, ch in pool_routing.channels.items()
                    if ch.members and f"{pool.value}:{slug}" not in completed
                ),
                key=channel_sort_key,
            )
            if not remaining:
                break
            slug = remaining[0]
            key = f"{pool.value}:{slug}"
            outcome = run_compactor(
                staging_synced,
                staging_local,
                pool=pool,
                config=effective_cfg,
                state_dir=state_dir,
                mode="patrol",
                channel=slug,
                runner_override=runner_override,
                enforce_min_gap=False,
                auto_commit=False,
                auto_push=False,
                repo_root=repo_root,
            )
            if outcome.deleted_ids:
                deleted_ids.update(outcome.deleted_ids)
            if outcome.status in {"applied", "noop"}:
                completed.add(key)
                _save_consolidate_ckpt(ckpt_path, completed, deleted_ids)
            else:
                if outcome.deleted_ids:
                    _save_consolidate_ckpt(ckpt_path, completed, deleted_ids)
                failed_channel = key
                error_message = outcome.error_message or outcome.status
                break
        if failed_channel is not None:
            break

    lint_report = lint_store(
        staging_synced,
        staging_local,
        state_dir=state_dir,
        allow_legacy_sources=True,
    )
    return ConsolidateResult(
        completed_channels=tuple(sorted(completed)),
        failed_channel=failed_channel,
        error_message=error_message,
        lint_report=lint_report,
    )


__all__ = [
    "CONSOLIDATE_CHECKPOINT_FILENAME",
    "ConsolidateResult",
    "load_consolidate_checkpoint",
    "run_channel_consolidation",
]
