"""Compactor runner invocation, source verification receipts, and transactional slice commits."""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentkit.memory import (
    AgentKitMemoryError,
    ConflictError,
    GateError,
    HostConfig,
    Pool,
    RunnerFn,
    SeatProfile,
    ValidationError,
)
from agentkit.memory._compactor_context import (
    PoolSnapshot,
    RunAccumulator,
    record_compactor_notes,
    record_plan_telemetry,
)
from agentkit.memory._compactor_ops import compile_compactor_operations
from agentkit.memory._compactor_plan import CompiledCompactorPlan
from agentkit.memory._compactor_slice import DEFAULT_COMPACTOR_MAX_INPUT_TOKENS
from agentkit.memory._ids import pool_for_item_id
from agentkit.memory._prompts import build_compactor_prompt
from agentkit.memory._publish import PublishRequest, publish
from agentkit.memory._runners import (
    _invoke_runner,
    _parse_json_reply,
    _scrub_secret_text,
)
from agentkit.memory._selector_format import (
    _est_tokens,
    _truncate_to_tokens,
    available_input_tokens,
)
from agentkit.memory._session import show_source
from agentkit.memory._session_state import _log_event_safe

_MAX_VERIFY_ROUNDS = 2


@dataclass(frozen=True, slots=True)
class SliceCommitResult:
    """Outcome of running one Compactor slice including provider `retry_after_s`."""

    ok: bool
    plan: CompiledCompactorPlan | None = None
    error_kind: str | None = None
    error_message: str = ""
    retry_after_s: float | None = None


def build_bounded_compactor_prompt(
    *,
    pool: Pool,
    slice_text: str,
    verified_sources_text: str = "",
    feedback_error: str = "",
    max_input_tokens: int | None = None,
) -> str:
    """Assemble Compactor prompt with verbatim verified excerpts and bounded feedback."""
    budget = available_input_tokens(
        max_input_tokens
        if max_input_tokens is not None
        else DEFAULT_COMPACTOR_MAX_INPUT_TOKENS
    )
    base_prompt = build_compactor_prompt(pool=pool, slice_text=slice_text)
    rem = max(0, budget - _est_tokens(base_prompt) - 48)
    bounded_fb = (
        _truncate_to_tokens(feedback_error, min(rem, max(64, rem // 3)))
        if feedback_error.strip() and rem > 0
        else ""
    )
    return build_compactor_prompt(
        pool=pool,
        slice_text=slice_text,
        verified_sources_text=verified_sources_text,
        feedback_error=bounded_fb,
    )


def verify_requested_sources(
    targets: Sequence[Any],
    *,
    pool: Pool,
    synced: Path | None,
    local: Path | None,
    config: HostConfig,
    receipt_log: Path,
    state_dir: Path,
    repo_root: Path | None = None,
    secrets: Sequence[str] = (),
) -> tuple[str, int]:
    """Resolve requested item sources via `show_source()`, issuing receipts for verified hits."""
    lines: list[str] = []
    unverified_count = 0
    seen: set[str] = set()
    src_local = local if pool is Pool.LOCAL else None
    eff_repo_root = (
        repo_root if repo_root is not None else config.paths.sources.repo_root
    )
    for raw in targets:
        if not isinstance(raw, str) or not raw.strip():
            continue
        tid = raw.strip()
        if tid in seen:
            continue
        seen.add(tid)
        if pool is Pool.SYNCED:
            try:
                if pool_for_item_id(tid) is Pool.LOCAL:
                    lines.append(
                        f"- {tid}: [blocked: H5 synced compactor cannot inspect local items]"
                    )
                    unverified_count += 1
                    continue
            except ValidationError:
                pass
        try:
            results = show_source(
                synced,
                src_local,
                tid,
                transcript_roots=config.paths.sources.transcript_roots,
                repo_root=eff_repo_root,
                receipt_log=receipt_log,
                state_dir=state_dir,
            )
        except AgentKitMemoryError as exc:
            lines.append(f"- {tid}: [unverified: {exc}]")
            unverified_count += 1
            continue
        if not any(r.verified for r in results):
            reasons = ", ".join(r.reason or "unverified" for r in results) or "none"
            lines.append(f"- {tid}: [unverified: {reasons}]")
            unverified_count += 1
            continue
        for r in results:
            if r.verified:
                lines.append(
                    f"- {tid} ({r.ref}) [verified, receipt issued]:\n"
                    f"{_scrub_secret_text(r.excerpt, secrets)}"
                )
            else:
                lines.append(f"- {tid} ({r.ref}) [unverified: {r.reason}]")
    return "\n".join(lines), unverified_count


@dataclass(frozen=True, slots=True)
class VerifiedTurnResult:
    """Outcome of one Compactor prompt turn including optional `verify_sources` loop."""

    parsed: dict[str, Any] | None = None
    error_kind: str | None = None
    error_message: str = ""
    retry_after_s: float | None = None


@dataclass(slots=True)
class TurnLoopState:
    """Mutable feedback, verification, correction, and secret state across retries."""

    feedback_error: str = ""
    verified_text: str = ""
    verify_rounds: int = 0
    correction_used: bool = False
    secrets: list[str] = field(default_factory=list)


def _merge_secrets(target: list[str], extra: Sequence[str]) -> None:
    for secret in extra:
        if secret and secret not in target:
            target.append(secret)


def run_verified_compactor_turn(
    *,
    pool: Pool,
    pool_root: Path,
    synced_root: Path | None,
    slice_text: str,
    config: HostConfig,
    seat: SeatProfile,
    runner: RunnerFn,
    state_dir: Path,
    receipt_log: Path,
    acc: RunAccumulator,
    validate_reply: Callable[[dict[str, Any]], str | None],
    turn_state: TurnLoopState | None = None,
    max_input_tokens: int | None = None,
    repo_root: Path | None = None,
) -> VerifiedTurnResult:
    """Run model + `verify_sources` receipt loop + 1 schema-correction turn."""
    ts = turn_state if turn_state is not None else TurnLoopState()

    while True:
        prompt = build_bounded_compactor_prompt(
            pool=pool,
            slice_text=slice_text,
            verified_sources_text=ts.verified_text,
            feedback_error=ts.feedback_error,
            max_input_tokens=max_input_tokens,
        )
        res = _invoke_runner(
            prompt=prompt,
            seat=seat,
            timeout_seconds=config.compactor.timeout_seconds,
            runner=runner,
            tmp_prefix="agentkit-memory-cmp-turn-",
        )
        _merge_secrets(ts.secrets, res.secrets)
        if res.error_kind is not None or res.reply is None:
            return VerifiedTurnResult(
                error_kind=res.error_kind or "runner_error",
                error_message=_scrub_secret_text(
                    res.error_message or "compactor runner returned no reply",
                    ts.secrets,
                ),
                retry_after_s=res.retry_after_s,
            )
        parsed, parse_err = _parse_json_reply(
            res.reply,
            expected=dict,
            invalid_prefix="compactor returned invalid JSON",
            wrong_type_msg="compactor reply must be a JSON object",
        )
        if parsed is None:
            if not ts.correction_used:
                ts.correction_used = True
                ts.feedback_error = parse_err
                continue
            return VerifiedTurnResult(
                error_kind="invalid_output",
                error_message=_scrub_secret_text(parse_err, ts.secrets),
            )

        raw_verify = parsed.get("verify_sources")
        if isinstance(raw_verify, list) and raw_verify:
            if ts.verify_rounds < _MAX_VERIFY_ROUNDS:
                ts.verify_rounds += 1
                excerpts, unv = verify_requested_sources(
                    raw_verify,
                    pool=pool,
                    synced=synced_root if pool is Pool.LOCAL else pool_root,
                    local=pool_root if pool is Pool.LOCAL else None,
                    config=config,
                    receipt_log=receipt_log,
                    state_dir=state_dir,
                    repo_root=repo_root,
                    secrets=ts.secrets,
                )
                if unv > 0:
                    acc.unverified_conflicts += unv
                    _log_event_safe(
                        state_dir,
                        event="unverified_conflict",
                        status="preserved",
                        detail=f"pool={pool.value} unverified_sources={unv}",
                    )
                ts.verified_text = (
                    (ts.verified_text + "\n" + excerpts).strip()
                    if ts.verified_text
                    else excerpts
                )
                ts.feedback_error = ""
                continue
            msg = (
                "verify_sources round limit reached; return final JSON without "
                "another `verify_sources` request"
            )
            if not ts.correction_used:
                ts.correction_used = True
                ts.feedback_error = msg
                continue
            return VerifiedTurnResult(
                error_kind="invalid_output",
                error_message=msg,
            )

        schema_err = validate_reply(parsed)
        if schema_err is not None:
            if not ts.correction_used:
                ts.correction_used = True
                ts.feedback_error = schema_err
                continue
            return VerifiedTurnResult(
                error_kind="invalid_output",
                error_message=_scrub_secret_text(schema_err, ts.secrets),
            )
        return VerifiedTurnResult(parsed=parsed)


def _validate_ops_reply(parsed: dict[str, Any]) -> str | None:
    if "operations" not in parsed or not isinstance(parsed["operations"], list):
        return "reply must include an 'operations' JSON array (use {'operations': []} for no-op)"
    return None


def execute_slice_commit(
    *,
    pool: Pool,
    pool_root: Path,
    synced_root: Path | None,
    slice_text: str,
    snap: PoolSnapshot,
    config: HostConfig,
    seat: SeatProfile,
    runner: RunnerFn,
    state_dir: Path,
    mark_checked_channel: str | None,
    commit_message: str,
    now: float,
    acc: RunAccumulator,
    max_input_tokens: int | None = None,
    repo_root: Path | None = None,
) -> SliceCommitResult:
    """Run model + `verify_sources` receipt loop + `publish()` with 1 gate-correction turn."""
    with tempfile.TemporaryDirectory(prefix="agentkit-memory-cmp-") as tmp:
        receipt_log = Path(tmp) / "receipts.jsonl"
        turn_state = TurnLoopState()

        while True:
            turn = run_verified_compactor_turn(
                pool=pool,
                pool_root=pool_root,
                synced_root=synced_root,
                slice_text=slice_text,
                config=config,
                seat=seat,
                runner=runner,
                state_dir=state_dir,
                receipt_log=receipt_log,
                acc=acc,
                validate_reply=_validate_ops_reply,
                turn_state=turn_state,
                max_input_tokens=max_input_tokens,
                repo_root=repo_root,
            )
            if turn.parsed is None:
                return SliceCommitResult(
                    ok=False,
                    error_kind=turn.error_kind,
                    error_message=turn.error_message,
                    retry_after_s=turn.retry_after_s,
                )
            raw_ops = turn.parsed["operations"]
            raw_resolved = turn.parsed.get("resolved_pairs", [])
            if not isinstance(raw_resolved, list):
                raw_resolved = []

            try:
                plan = compile_compactor_operations(
                    pool=pool,
                    routing=snap.routing,
                    items=snap.items,
                    before_files=snap.before_files,
                    operations=raw_ops,
                    declared_resolved_pairs=raw_resolved,
                    synced_items=snap.synced_items,
                    host_tag=config.host.tag,
                    state_dir=state_dir,
                    mark_checked_channel=mark_checked_channel,
                    now_epoch=now,
                )
            except ValidationError as exc:
                if not turn_state.correction_used:
                    turn_state.correction_used = True
                    turn_state.feedback_error = str(exc)
                    continue
                return SliceCommitResult(
                    ok=False,
                    error_kind="validation_error",
                    error_message=_scrub_secret_text(str(exc), turn_state.secrets),
                )

            if not plan.ops:
                record_compactor_notes(
                    acc, turn.parsed.get("notes"), secrets=turn_state.secrets
                )
                return SliceCommitResult(ok=True, plan=plan)

            try:
                pub = publish(
                    PublishRequest(
                        pool=pool,
                        pool_root=pool_root,
                        state_dir=state_dir,
                        ops=plan.ops,
                        read_deps=plan.read_deps,
                        synced_read_deps=plan.synced_read_deps,
                        synced_root=synced_root if pool is Pool.LOCAL else None,
                        receipt_log=receipt_log if receipt_log.exists() else None,
                        resolved_pairs=plan.resolved_pairs,
                        commit_message=commit_message,
                        allow_legacy_sources=True,
                        auto_commit=False,
                        auto_push=False,
                    )
                )
            except GateError as exc:
                if not turn_state.correction_used:
                    turn_state.correction_used = True
                    turn_state.feedback_error = (
                        f"{exc}. Request `verify_sources` for both sides, or keep both "
                        "unmodified in `conflicts.json` (Path A) if a source is unverifiable."
                    )
                    continue
                return SliceCommitResult(
                    ok=False,
                    error_kind="gate_error",
                    error_message=_scrub_secret_text(str(exc), turn_state.secrets),
                )
            except ConflictError as exc:
                return SliceCommitResult(
                    ok=False,
                    error_kind="conflict",
                    error_message=_scrub_secret_text(str(exc), turn_state.secrets),
                )

            record_plan_telemetry(
                acc,
                plan,
                initial_items=snap.items,
                initial_buffer=set(snap.routing.buffer_ids),
                state_dir=state_dir,
                pool=pool,
                changed_paths=pub.changed_paths,
                deleted_paths=pub.deleted_paths,
            )
            record_compactor_notes(
                acc, turn.parsed.get("notes"), secrets=turn_state.secrets
            )
            acc.warnings.extend(pub.warnings)
            return SliceCommitResult(ok=True, plan=plan)


__all__ = [
    "SliceCommitResult",
    "TurnLoopState",
    "VerifiedTurnResult",
    "build_bounded_compactor_prompt",
    "execute_slice_commit",
    "run_verified_compactor_turn",
    "verify_requested_sources",
]
