"""Per-transcript extraction drainer, concurrency slot enforcement, and periodic sweep."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from agentkit.agent import AgentKitAgentError
from agentkit.memory import (
    AgentKitMemoryError,
    ConfigError,
    HostConfig,
    Pool,
    RunnerFn,
    ValidationError,
)
from agentkit.memory._bookmarks import (
    TranscriptBatch,
    TranscriptBookmark,
    bookmark_path,
    capture_batch,
    iter_bookmarks,
    load_bookmark,
    validate_key,
)
from agentkit.memory._compactor_due import spawn_due_compactors
from agentkit.memory._config import (
    default_host_config_path,
    load_host_config,
    load_host_paths,
)
from agentkit.memory._extract import ExtractOutcome, extract_batches
from agentkit.memory._extract_io import commit_validated_pool_snapshot
from agentkit.memory._locks import (
    _trylock_run,
    _unlock_and_unlink,
    ensure_real_state_dir,
)
from agentkit.memory._pool_sync import sync_shared_pool
from agentkit.memory._quota import (
    clear_profile_quota_backoff,
    is_outage_error_kind,
    load_profile_quota_not_before,
    record_profile_quota_backoff,
)
from agentkit.memory._session_state import _log_organizer_run_safe
from agentkit.memory._slots import acquire_slot_blocking
from agentkit.memory._spawn import (
    _resolve_extractor_policy,
    _run_lock_path,
    _spawn_drainer,
)
from agentkit.memory._store import has_initialized_pool, validate_layout

__all__ = [
    "drain_all",
]


def _due_batch(
    bm: TranscriptBookmark, bm_file: Path, threshold: int, idle_s: float, now: float
) -> TranscriptBatch | None:
    if bm.force_extract or bm.stop_at is not None and now - bm.stop_at >= idle_s:
        threshold = 1
    return capture_batch(bm_file, bm, threshold=max(1, threshold))


def _drain_transcript(
    key: str,
    *,
    state_dir: Path,
    config: HostConfig | None = None,
    host_config: Path | None = None,
    runner_override: Mapping[str, RunnerFn] | None = None,
    now_fn: Callable[[], float] | None = None,
    slot_poll_interval: float = 0.5,
) -> ExtractOutcome:
    """Acquire per-transcript run lock, enforce concurrency slots, and extract if due."""
    t0 = time.monotonic()

    def elapsed_ms() -> int:
        return int((time.monotonic() - t0) * 1000)

    validate_key(key)
    real_state = ensure_real_state_dir(state_dir)
    lock_path = _run_lock_path(real_state, key)
    run_fd = _trylock_run(lock_path)
    if run_fd is None:
        return ExtractOutcome(status="busy", duration_ms=elapsed_ms())

    clock = now_fn or time.time
    warnings: list[str] = []

    try:
        now = clock()
        bm_file = bookmark_path(real_state, key)
        bm = load_bookmark(bm_file)
        if bm is None or bm.is_quiet() or bm.claim(bm_file, now) != "pending":
            return ExtractOutcome(status="noop", duration_ms=elapsed_ms())

        eff_hc = bm.host_config_path or host_config
        try:
            cfg = config if config is not None else load_host_config(eff_hc)
            layout = validate_layout(bm.layout)
            if not has_initialized_pool(layout):
                raise ValidationError("no initialized v3 memory pools found")
        except (ConfigError, ValidationError) as exc:
            return ExtractOutcome(
                status="runner_failed",
                session=bm.session,
                error_message=str(exc),
                duration_ms=elapsed_ms(),
            )

        extractor = cfg.extractor
        profile_name = extractor.profile.name
        slot_cap = extractor.max_concurrency

        def log_run(ext: ExtractOutcome, slot: int = -1, wait_ms: int = 0) -> None:
            _log_organizer_run_safe(
                real_state,
                status=ext.status,
                seat=extractor.profile,
                duration_ms=ext.duration_ms,
                session=bm.session,
                reason=bm.reason,
                changed=ext.changed_files,
                error=ext.error_message,
                slot_wait_ms=wait_ms,
                slot=slot,
                max_concurrency=slot_cap,
            )

        try:
            lease = acquire_slot_blocking(
                real_state / "slots",
                slot_cap,
                poll_interval=slot_poll_interval,
            )
        except Exception as exc:  # noqa: BLE001
            ext = ExtractOutcome(
                status="runner_failed",
                session=bm.session,
                error_message=f"concurrency slot error: {exc}",
                duration_ms=elapsed_ms(),
            )
            log_run(ext)
            return ext

        try:
            if (
                load_profile_quota_not_before(real_state, profile_name, now=clock())
                is not None
            ):
                return ExtractOutcome(
                    status="noop", session=bm.session, duration_ms=elapsed_ms()
                )
            try:
                batch = _due_batch(
                    bm,
                    bm_file,
                    extractor.delta_tokens_threshold,
                    extractor.idle_fallback_seconds,
                    clock(),
                )
                if batch is None:
                    return ExtractOutcome(
                        status="noop", session=bm.session, duration_ms=elapsed_ms()
                    )
                ext = extract_batches(
                    layout,
                    real_state,
                    (batch,),
                    session=bm.session,
                    config=cfg,
                    reason=bm.reason,
                    runner_override=runner_override,
                )
            except Exception as exc:  # noqa: BLE001
                ext = ExtractOutcome(
                    status="runner_failed",
                    session=bm.session,
                    error_kind="runner_error",
                    error_message=str(exc) or "extractor failed",
                )
            run_now = clock()
            if ext.status == "runner_failed" and is_outage_error_kind(ext.error_kind):
                effective_nb = record_profile_quota_backoff(
                    real_state,
                    profile_name,
                    error_kind=ext.error_kind or "quota_exhausted",
                    retry_after_s=ext.retry_after_s,
                    detail=ext.error_message,
                    now=run_now,
                )
                warnings.append(
                    f"pass deferred ({ext.error_kind}) for profile {profile_name}; "
                    f"retrying after {max(0.0, effective_nb - run_now):.0f}s"
                )
            elif ext.status != "runner_failed":
                clear_profile_quota_backoff(real_state, profile_name, now=run_now)
        finally:
            lease.release()

        log_run(ext, lease.slot, lease.wait_ms)
        return replace(
            ext,
            duration_ms=elapsed_ms(),
            warnings=(*warnings, *ext.warnings),
        )
    finally:
        _unlock_and_unlink(lock_path, run_fd)


def drain_all(
    state_dir: Path,
    *,
    host_config: Path | None = None,
    spawn: bool = True,
    now: float | None = None,
) -> dict[str, Any]:
    """Prune missing-transcript bookmarks, commit pools, spawn due extractors, and run compactors."""
    real_state = ensure_real_state_dir(state_dir)
    cur_now = time.time() if now is None else float(now)
    warnings: list[str] = []

    bookmarks = iter_bookmarks(real_state)

    try:
        hp = load_host_paths(host_config)
        warnings.extend(sync_shared_pool(hp, real_state).warnings)
        for pool in (Pool.SYNCED, Pool.LOCAL):
            commit_validated_pool_snapshot(
                hp.layout, pool, state_dir=real_state, warnings=warnings
            )
    except (OSError, AgentKitMemoryError) as exc:
        if host_config is not None or default_host_config_path().is_file():
            warnings.append(f"pools not synced or committed: {exc}")

    spawned: list[str] = []
    cleaned_bookmarks = 0
    for key, bm_file, bm in bookmarks:
        if bm.is_quiet():
            continue
        lock_path = _run_lock_path(real_state, key)
        fd = _trylock_run(lock_path)
        if fd is None:
            continue
        try:
            status = bm.claim(bm_file, cur_now)
            if status != "pending":
                cleaned_bookmarks += status == "removed"
                continue
            eff_hc = bm.host_config_path or host_config
            idle_s, delta_thresh, prof = _resolve_extractor_policy(eff_hc)
            if (
                prof is not None
                and load_profile_quota_not_before(real_state, prof, now=cur_now)
                is not None
            ):
                continue
            if _due_batch(bm, bm_file, delta_thresh, idle_s, cur_now) is None:
                continue
        except (OSError, AgentKitMemoryError, AgentKitAgentError) as exc:
            warnings.append(f"stream read failed for {key}: {exc}")
            continue
        finally:
            _unlock_and_unlink(lock_path, fd)
        if spawn:
            _spawn_drainer(key, real_state, host_config=eff_hc)
        spawned.append(key)

    compactor_summary = spawn_due_compactors(
        real_state,
        host_config=host_config,
        spawn=spawn,
        now=cur_now,
        warnings=warnings,
    )

    out: dict[str, Any] = {
        "spawned": spawned,
        "cleaned_bookmarks": cleaned_bookmarks,
        "compactor": compactor_summary,
    }
    if warnings:
        out["warnings"] = warnings
    return out
