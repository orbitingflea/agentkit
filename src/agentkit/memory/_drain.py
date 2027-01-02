"""Per-transcript extraction drainer, concurrency slot enforcement, and periodic sweep."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from agentkit._slots import acquire_slot_blocking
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
from agentkit.memory._journal import is_pool_copy
from agentkit.memory._locks import (
    _trylock_run,
    _unlock_and_unlink,
    ensure_real_state_dir,
)
from agentkit.memory._quota import (
    clear_profile_quota_backoff,
    is_outage_error_kind,
    load_profile_quota_not_before,
    record_profile_quota_backoff,
)
from agentkit.memory._session_state import _log_organizer_run_safe
from agentkit.memory._spawn import (
    _resolve_extractor_policy,
    _run_lock_path,
    _spawn_drainer,
)
from agentkit.memory._store import initialized_pools, validate_layout

_SWEEP_WINDOW = 8

if TYPE_CHECKING:
    from agentkit.memory import StoreLayout
    from agentkit.memory._extract import ExtractOutcome


def extract_batches(
    layout: StoreLayout,
    real_state: Path,
    batches: Iterable[TranscriptBatch],
    *,
    session: str | None,
    config: HostConfig,
    reason: str,
    runner_override: Mapping[str, RunnerFn] | None,
    auto_commit: bool = True,
) -> ExtractOutcome:
    from agentkit.memory._extract import extract_batches as _extract_batches

    return _extract_batches(
        layout,
        real_state,
        batches,
        session=session,
        config=config,
        reason=reason,
        runner_override=runner_override,
        auto_commit=auto_commit,
    )


def _due_batch(
    bm: TranscriptBookmark, bm_file: Path, threshold: int, idle_s: float, now: float
) -> TranscriptBatch | None:
    if bm.force_extract or bm.stop_at is not None and now - bm.stop_at >= idle_s:
        threshold = 1
    return capture_batch(bm_file, bm, threshold=max(1, threshold))


def _claim_bookmark_locked(
    bm_file: Path, clock: Callable[[], float]
) -> tuple[TranscriptBookmark | None, int | None, bool]:
    """Reload and claim the bookmark while holding its run lock.

    Returns `(bm, last_request_id, removed)`. `bm` is `None` when there is no
    actionable work to run for `last_request_id`.
    """
    while True:
        now = clock()
        bm = load_bookmark(bm_file)
        if bm is None:
            return None, None, False
        if bm.is_quiet():
            return None, bm.request_id, False
        status = bm.claim(bm_file, now)
        if status == "removed":
            return None, None, True
        if status == "pending":
            return bm, bm.request_id, False
        current = load_bookmark(bm_file)
        if current is not None and current != bm:
            continue
        return None, bm.request_id, False


def _has_newer_trigger(bm_file: Path, last_request_id: int | None) -> bool:
    """Return True when an unacknowledged, non-quiet trigger supersedes `last_request_id`."""
    after = load_bookmark(bm_file)
    return (
        after is not None
        and not after.is_quiet()
        and after.request_id != last_request_id
    )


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
    from agentkit.memory._extract import ExtractOutcome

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
    bm_file = bookmark_path(real_state, key)
    created_ids: list[str] = []
    changed_files: set[str] = set()
    windows_processed = 0
    review_needed_count = 0
    warnings: list[str] = []
    last_session: str | None = None
    had_applied = False

    def build_outcome(
        *,
        status: Literal["applied", "noop", "runner_failed"] | None = None,
        session: str | None = None,
        error_kind: str | None = None,
        error_message: str = "",
        retry_after_s: float | None = None,
    ) -> ExtractOutcome:
        eff_status: Literal["applied", "noop", "runner_failed"] = status or (
            "applied" if (had_applied or created_ids) else "noop"
        )
        return ExtractOutcome(
            status=eff_status,
            session=session if session is not None else last_session,
            created_ids=tuple(created_ids),
            changed_files=tuple(sorted(changed_files)),
            windows_processed=windows_processed,
            review_needed_count=review_needed_count,
            error_kind=error_kind,
            error_message=error_message,
            retry_after_s=retry_after_s,
            duration_ms=elapsed_ms(),
            warnings=tuple(warnings),
        )

    while True:
        last_req_id: int | None = None
        should_recheck = True
        try:
            while True:
                bm, last_req_id, _ = _claim_bookmark_locked(bm_file, clock)
                if bm is None:
                    break
                last_session = bm.session

                eff_hc = bm.host_config_path or host_config
                try:
                    cfg = config if config is not None else load_host_config(eff_hc)
                    layout = validate_layout(bm.layout)
                    if not initialized_pools(layout):
                        raise ValidationError("no initialized v3 memory pools found")
                except (ConfigError, ValidationError) as exc:
                    should_recheck = False
                    return build_outcome(
                        status="runner_failed",
                        session=bm.session,
                        error_message=str(exc),
                    )

                extractor = cfg.extractor
                profile_name = extractor.profile.name
                slot_cap = extractor.max_concurrency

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
                    _log_organizer_run_safe(
                        real_state,
                        status=ext.status,
                        seat=extractor.profile,
                        duration_ms=ext.duration_ms,
                        session=bm.session,
                        reason=bm.reason,
                        changed=ext.changed_files,
                        error=ext.error_message,
                        slot_wait_ms=0,
                        slot=-1,
                        max_concurrency=slot_cap,
                    )
                    should_recheck = False
                    return build_outcome(
                        status="runner_failed",
                        session=bm.session,
                        error_message=ext.error_message,
                    )

                retry_outer = False
                done_locked = False
                ext: ExtractOutcome | None = None
                try:
                    if (
                        load_profile_quota_not_before(
                            real_state, profile_name, now=clock()
                        )
                        is not None
                    ):
                        should_recheck = False
                        return build_outcome(session=bm.session)

                    batch: TranscriptBatch | None = None
                    while True:
                        fresh = load_bookmark(bm_file)
                        if fresh is None:
                            last_req_id = None
                            break
                        if fresh.request_id != bm.request_id:
                            if (
                                fresh.host_config_path != bm.host_config_path
                                or fresh.layout != bm.layout
                            ):
                                retry_outer = True
                                break
                            claimed, last_req_id, _ = _claim_bookmark_locked(
                                bm_file, clock
                            )
                            if claimed is None:
                                break
                            if (
                                claimed.host_config_path != bm.host_config_path
                                or claimed.layout != bm.layout
                            ):
                                retry_outer = True
                                break
                            bm = claimed
                            last_session = bm.session

                        try:
                            batch = _due_batch(
                                bm,
                                bm_file,
                                extractor.delta_tokens_threshold,
                                extractor.idle_fallback_seconds,
                                clock(),
                            )
                        except Exception as exc:  # noqa: BLE001
                            ext = ExtractOutcome(
                                status="runner_failed",
                                session=bm.session,
                                error_kind="runner_error",
                                error_message=str(exc) or "extractor failed",
                            )
                            break
                        if batch is not None:
                            break
                        after_capture = load_bookmark(bm_file)
                        if after_capture is None:
                            last_req_id = None
                            break
                        if after_capture.request_id != bm.request_id:
                            continue
                        break

                    if retry_outer:
                        pass
                    elif batch is None and ext is None:
                        done_locked = True
                    else:
                        if batch is not None:
                            try:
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
                        assert ext is not None
                        run_now = clock()
                        if ext.status == "runner_failed" and is_outage_error_kind(
                            ext.error_kind
                        ):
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
                            clear_profile_quota_backoff(
                                real_state, profile_name, now=run_now
                            )
                finally:
                    lease.release()

                if retry_outer:
                    continue
                if done_locked:
                    break

                assert ext is not None
                _log_organizer_run_safe(
                    real_state,
                    status=ext.status,
                    seat=extractor.profile,
                    duration_ms=ext.duration_ms,
                    session=bm.session,
                    reason=bm.reason,
                    changed=ext.changed_files,
                    error=ext.error_message,
                    slot_wait_ms=lease.wait_ms,
                    slot=lease.slot,
                    max_concurrency=slot_cap,
                )
                created_ids.extend(ext.created_ids)
                changed_files.update(ext.changed_files)
                windows_processed += ext.windows_processed
                review_needed_count += ext.review_needed_count
                warnings.extend(ext.warnings)
                if ext.status == "applied":
                    had_applied = True
                if ext.status == "runner_failed":
                    should_recheck = False
                    return build_outcome(
                        status="runner_failed",
                        session=bm.session,
                        error_kind=ext.error_kind,
                        error_message=ext.error_message,
                        retry_after_s=ext.retry_after_s,
                    )

                after_extract = load_bookmark(bm_file)
                if (
                    after_extract is not None
                    and after_extract.request_id != bm.request_id
                ):
                    continue
                break
        finally:
            _unlock_and_unlink(lock_path, run_fd)

        if not should_recheck or not _has_newer_trigger(bm_file, last_req_id):
            break
        run_fd = _trylock_run(lock_path)
        if run_fd is None:
            break

    return build_outcome()


def drain_all(
    state_dir: Path,
    *,
    host_config: Path | None = None,
    spawn: bool = True,
    now: float | None = None,
) -> dict[str, Any]:
    """Commit pools, drain pending bookmarks, recheck a few settled ones, and run compactors."""
    real_state = ensure_real_state_dir(state_dir)
    cur_now = time.time() if now is None else float(now)
    warnings: list[str] = []

    bookmarks = iter_bookmarks(real_state, sweep=_SWEEP_WINDOW)

    try:
        hp = load_host_paths(host_config)
        if hp.layout.synced is not None and (
            hp.synced_url is not None or is_pool_copy(hp.layout.synced)
        ):
            from agentkit.memory._pool_sync import sync_shared_pool

            warnings.extend(sync_shared_pool(hp, real_state).warnings)
        from agentkit.memory._git_commit import commit_pool_if_dirty

        for pool in (Pool.SYNCED, Pool.LOCAL):
            commit_pool_if_dirty(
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
        should_spawn = False
        eff_hc: Path | None = None
        while True:
            fd = _trylock_run(lock_path)
            if fd is None:
                break
            last_req_id: int | None = None
            stop_recheck = False
            try:
                while True:
                    cur_bm, last_req_id, removed = _claim_bookmark_locked(
                        bm_file, lambda: cur_now
                    )
                    if removed:
                        cleaned_bookmarks += 1
                    if cur_bm is None:
                        break
                    eff_hc = cur_bm.host_config_path or host_config
                    idle_s, delta_thresh, prof = _resolve_extractor_policy(eff_hc)
                    if (
                        prof is not None
                        and load_profile_quota_not_before(real_state, prof, now=cur_now)
                        is not None
                    ):
                        stop_recheck = True
                        break
                    if (
                        _due_batch(cur_bm, bm_file, delta_thresh, idle_s, cur_now)
                        is not None
                    ):
                        should_spawn = True
                        break
                    after_due = load_bookmark(bm_file)
                    if after_due is None:
                        last_req_id = None
                        break
                    if after_due.request_id != cur_bm.request_id:
                        continue
                    break
            except (OSError, AgentKitMemoryError, AgentKitAgentError) as exc:
                warnings.append(f"stream read failed for {key}: {exc}")
                stop_recheck = True
            finally:
                _unlock_and_unlink(lock_path, fd)
            if (
                should_spawn
                or stop_recheck
                or not _has_newer_trigger(bm_file, last_req_id)
            ):
                break
        if not should_spawn:
            continue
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
