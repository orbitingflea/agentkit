"""Tool-less sliding-window Extractor orchestrating windowing, publish, and bookmarks."""

from __future__ import annotations

import time
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentkit.agent import AgentKitAgentError, SessionTarget
from agentkit.memory import (
    AgentKitMemoryError,
    HostConfig,
    OrganizerResult,
    Pool,
    RunnerFn,
    StoreLayout,
    ValidationError,
)
from agentkit.memory._bookmarks import (
    TranscriptBatch,
    bookmark_path,
    capture_batch,
    record_request,
    target_key,
)
from agentkit.memory._extract_io import (
    _commit_window_drafts,
    _load_delivered_catalog_lines,
    append_window_review_needed,
    commit_validated_pool_snapshot,
)
from agentkit.memory._extract_validate import (
    _parse_drafts_json,
    _retry_hard_correction,
    _run_hard_validation_loop,
    _run_soft_lint_stage,
)
from agentkit.memory._journal import is_pool_copy, recover_pending_tx
from agentkit.memory._locks import (
    _trylock_run,
    _unlock_and_unlink,
    ensure_real_state_dir,
)
from agentkit.memory._pool_sync import resolve_synced_url
from agentkit.memory._prompts import build_extractor_prompt, build_window_context
from agentkit.memory._runners import (
    _open_runner_session,
    _resolve_seat_runner,
    _scrub_secret_text,
)
from agentkit.memory._spawn import _run_lock_path
from agentkit.memory._store import initialized_pools, validate_pool_roots
from agentkit.memory._transcript_window import build_next_window


@dataclass(frozen=True, slots=True)
class ExtractOutcome:
    """Outcome of running sliding-window extraction over one session's transcripts."""

    status: Literal["applied", "noop", "busy", "runner_failed"]
    session: str | None = None
    created_ids: tuple[str, ...] = ()
    changed_files: tuple[str, ...] = ()
    windows_processed: int = 0
    review_needed_count: int = 0
    error_kind: str | None = None
    error_message: str = ""
    retry_after_s: float | None = None
    duration_ms: int = 0
    warnings: tuple[str, ...] = ()


def extract_session(
    synced: Path | None,
    local: Path | None,
    *,
    targets: Sequence[SessionTarget] = (),
    session: str | None = None,
    config: HostConfig,
    state_dir: Path,
    reason: str = "",
    runner_override: Mapping[str, RunnerFn] | None = None,
    auto_commit: bool = True,
    host_config: Path | None = None,
) -> ExtractOutcome:
    """Run sliding-window extraction over unread session stream windows."""
    layout = validate_pool_roots(synced, local)
    real_state = ensure_real_state_dir(state_dir)

    busy_count = 0

    def capture() -> Generator[TranscriptBatch]:
        nonlocal busy_count
        for target in targets:
            key = target_key(layout, target)
            lock_path = _run_lock_path(real_state, key)
            fd = _trylock_run(lock_path)
            if fd is None:
                busy_count += 1
                continue
            try:
                bm_file = bookmark_path(real_state, key)
                bm = record_request(
                    bm_file,
                    layout,
                    target,
                    session=session,
                    host_config=host_config,
                    reason=reason,
                    force_extract=True,
                )
                if batch := capture_batch(bm_file, bm):
                    yield batch
            finally:
                _unlock_and_unlink(lock_path, fd)

    with closing(capture()) as batches:
        result = extract_batches(
            layout,
            real_state,
            batches,
            session=session,
            config=config,
            reason=reason,
            runner_override=runner_override,
            auto_commit=auto_commit,
        )
    if targets and busy_count == len(targets):
        return ExtractOutcome(
            status="busy", session=session, duration_ms=result.duration_ms
        )
    return result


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
    """Process each captured input while its caller holds the run lock."""
    t0 = time.monotonic()
    warnings: list[str] = []
    created_ids: list[str] = []
    changed_files: list[str] = []
    modified_pools: set[Pool] = set()
    windows_processed = 0
    review_needed_count = 0

    def _commit_modified() -> None:
        if not auto_commit or not modified_pools:
            return
        msg = f"agentkit-memory: extract {len(created_ids)} item(s)"
        for pool in (Pool.SYNCED, Pool.LOCAL):
            if pool in modified_pools:
                commit_validated_pool_snapshot(
                    layout,
                    pool,
                    state_dir=real_state,
                    message=msg,
                    warnings=warnings,
                )

    def _fail(err: OrganizerResult | str, error_message: str = "") -> ExtractOutcome:
        _commit_modified()
        if isinstance(err, OrganizerResult):
            kind = err.error_kind
            raw_msg = err.error_message or ""
            retry_after_s = err.retry_after_s
            secrets: Sequence[str] = err.secrets
        else:
            kind = err
            raw_msg = error_message
            retry_after_s = None
            secrets = ()
        return ExtractOutcome(
            status="runner_failed",
            session=session,
            created_ids=tuple(created_ids),
            changed_files=tuple(changed_files),
            windows_processed=windows_processed,
            review_needed_count=review_needed_count,
            error_kind=kind or "runner_error",
            error_message=(
                _scrub_secret_text(raw_msg, secrets) or "extractor runner failed"
            ),
            retry_after_s=retry_after_s,
            duration_ms=int((time.monotonic() - t0) * 1000),
            warnings=tuple(warnings),
        )

    available_pools = initialized_pools(layout)
    if not available_pools:
        raise ValidationError("no initialized v3 memory pools found")
    if (
        Pool.SYNCED in available_pools
        and layout.synced is not None
        and is_pool_copy(layout.synced)
        and resolve_synced_url(
            layout.synced, config.paths.layout.synced, config.paths.synced_url
        )
        is None
    ):
        return _fail(
            "store_error",
            f"{layout.synced} is a read-only copy without paths.synced_url configured",
        )
    try:
        runner = _resolve_seat_runner(
            config.extractor.profile.runner,
            config,
            runner_override,
            reason=reason or "extract",
            warnings=warnings,
        )
    except Exception as exc:  # noqa: BLE001
        return _fail("setup_failed", str(exc) or "runner setup failed")
    try:
        for pool in available_pools:
            recover_pending_tx(real_state, pool)
    except (AgentKitMemoryError, OSError) as exc:
        return _fail("store_error", str(exc))

    delivered_catalog, delivered_ids = _load_delivered_catalog_lines(
        layout, session=session, state_dir=real_state
    )

    try:
        for batch in batches:
            through_line = batch.stream.through_seq
            while True:
                window = build_next_window(
                    batch.stream,
                    through_line=through_line,
                    step_tokens=config.extractor.chunk_step_tokens,
                    overlap_tokens=config.extractor.chunk_overlap_tokens,
                )
                if window is None:
                    batch.publish()
                    break

                new_summaries: list[dict[str, str]] = []
                context = build_window_context(
                    chunk_text=_scrub_secret_text(window.combined_chunk_text),
                    delivered_catalog=delivered_catalog,
                    extracted_summaries=batch.summaries,
                )
                with _open_runner_session(
                    runner=runner,
                    config=config,
                    session=session,
                    context=context,
                ) as turn:
                    prompt = build_extractor_prompt(
                        available_pools=available_pools, reason=reason
                    )
                    res = turn(prompt)
                    if res.error_kind is not None or res.reply is None:
                        return _fail(res)

                    parsed, parse_err = _parse_drafts_json(res.reply)
                    if parsed is None:
                        parsed2, parse_err2, retry_res = _retry_hard_correction(
                            failed_items=[(res.reply[:1000], parse_err)],
                            available_pools=available_pools,
                            turn=turn,
                        )
                        if retry_res.error_kind is not None or retry_res.reply is None:
                            return _fail(retry_res)
                        if parsed2 is None:
                            append_window_review_needed(
                                real_state,
                                window,
                                session=session,
                                raw_draft=retry_res.reply[:2000],
                                error=parse_err2,
                            )
                            review_needed_count += 1
                        else:
                            parsed = parsed2

                    if parsed is not None:
                        accepted, failed_hard, hard_err = _run_hard_validation_loop(
                            parsed,
                            window=window,
                            session=session,
                            available_pools=available_pools,
                            delivered_ids=delivered_ids,
                            turn=turn,
                        )
                        if hard_err is not None:
                            return _fail(hard_err)

                        final_drafts, failed_soft, soft_err = _run_soft_lint_stage(
                            accepted,
                            window=window,
                            session=session,
                            session_summaries=batch.summaries,
                            available_pools=available_pools,
                            delivered_ids=delivered_ids,
                            config=config,
                            state_dir=real_state,
                            turn=turn,
                            runner_override=runner_override,
                        )
                        if soft_err is not None:
                            return _fail(soft_err)

                        added_reviews, new_summaries, store_err = _commit_window_drafts(
                            final_drafts,
                            layout=layout,
                            config=config,
                            state_dir=real_state,
                            window=window,
                            session=session,
                            created_ids=created_ids,
                            changed_files=changed_files,
                            modified_pools=modified_pools,
                            warnings=warnings,
                        )
                        review_needed_count += added_reviews
                        if store_err is not None:
                            # The next run reads this window again. Tell it what is saved.
                            batch.publish(through_line, new_summaries)
                            return _fail("store_error", store_err)
                        for raw_bad, err_msg in (*failed_hard, *failed_soft):
                            append_window_review_needed(
                                real_state,
                                window,
                                session=session,
                                raw_draft=raw_bad,
                                error=err_msg,
                            )
                            review_needed_count += 1

                through_line = window.new_end_line
                batch.publish(
                    through_line if window.has_more else None,
                    new_summaries,
                )
                windows_processed += 1
                if not window.has_more:
                    break
    except AgentKitAgentError as exc:
        return _fail("stream_error", str(exc))
    except (AgentKitMemoryError, OSError) as exc:
        return _fail("store_error", str(exc))

    _commit_modified()

    return ExtractOutcome(
        status="applied" if created_ids else "noop",
        session=session,
        created_ids=tuple(created_ids),
        changed_files=tuple(sorted(changed_files)),
        windows_processed=windows_processed,
        review_needed_count=review_needed_count,
        duration_ms=int((time.monotonic() - t0) * 1000),
        warnings=tuple(warnings),
    )
