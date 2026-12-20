"""Agentic Compactor runner execution, MCP tool wiring, and channel check-date publishing."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from agentkit.memory import (
    ConflictError,
    GateError,
    HostConfig,
    Pool,
    RunnerFn,
    SeatProfile,
)
from agentkit.memory._compactor_context import (
    PoolSnapshot,
    RunAccumulator,
    load_pool_snapshot,
    record_plan_telemetry,
)
from agentkit.memory._compactor_mcp import compactor_mcp_server
from agentkit.memory._compactor_ops import compile_compactor_operations
from agentkit.memory._compactor_tool_state import (
    CompactorToolContext,
    fold_telemetry_events,
)
from agentkit.memory._locks import sha256_bytes
from agentkit.memory._prompts import build_compactor_prompt
from agentkit.memory._publish import PublishRequest, publish
from agentkit.memory._runners import _invoke_runner, _scrub_secret_text
from agentkit.memory._store import channel_rel_path


@dataclass(frozen=True, slots=True)
class AgenticSliceResult:
    """Outcome of one multi-step agentic Compactor slice run."""

    ok: bool
    channels_deleted: tuple[str, ...] = ()
    patrol_channel_rev: str | None = None
    error_kind: str | None = None
    error_message: str = ""
    retry_after_s: float | None = None


def _resolve_abs_path(path: Path) -> str:
    return os.path.abspath(path.expanduser())


def run_agentic_compactor_slice(
    *,
    pool: Pool,
    pool_root: Path,
    synced_root: Path | None,
    slice_text: str,
    snap: PoolSnapshot,
    initial_rel_paths: Sequence[str],
    config: HostConfig,
    seat: SeatProfile,
    runner: RunnerFn,
    state_dir: Path,
    commit_message: str,
    now: float,
    acc: RunAccumulator,
    repo_root: Path | None = None,
    patrol_channel: str | None = None,
) -> AgenticSliceResult:
    """Run one multi-step agentic Compactor turn with private MCP tools and fold telemetry."""
    prompt = build_compactor_prompt(pool=pool, slice_text=slice_text)
    eff_repo_root = (
        repo_root if repo_root is not None else config.paths.sources.repo_root
    )
    initial_seen: dict[str, str] = {}
    for rel in initial_rel_paths:
        raw = snap.before_files.get(rel)
        if raw is not None and (digest := sha256_bytes(raw)) is not None:
            initial_seen[rel] = digest

    with tempfile.TemporaryDirectory(prefix="agentkit-memory-cmp-") as tmp:
        tmp_root = Path(os.path.realpath(tmp))
        os.chmod(tmp_root, 0o700)
        receipt_log = tmp_root / "receipts.jsonl"
        telemetry_log = tmp_root / "telemetry.jsonl"
        ctx_path = tmp_root / "context.json"
        ctx = CompactorToolContext(
            pool=pool.value,
            pool_root=_resolve_abs_path(pool_root),
            synced_root=(
                _resolve_abs_path(synced_root) if synced_root is not None else None
            ),
            state_dir=_resolve_abs_path(state_dir),
            host_tag=config.host.tag,
            transcript_roots=[
                _resolve_abs_path(p) for p in config.paths.sources.transcript_roots
            ],
            repo_root=(
                _resolve_abs_path(eff_repo_root) if eff_repo_root is not None else None
            ),
            receipt_log=str(receipt_log),
            telemetry_log=str(telemetry_log),
            drawer_soft_min=config.compactor.drawer_soft_min,
            drawer_soft_max=config.compactor.drawer_soft_max,
            now_epoch=now,
            commit_message=commit_message,
            initial_seen_revs=initial_seen,
            patrol_channel=patrol_channel,
        )
        ctx.write_private(ctx_path)

        res = _invoke_runner(
            prompt=prompt,
            seat=seat,
            timeout_seconds=config.compactor.timeout_seconds,
            runner=runner,
            tmp_prefix="agentkit-memory-cmp-turn-",
            mcp_server=compactor_mcp_server(ctx_path),
        )
        summary = fold_telemetry_events(telemetry_log, acc, secrets=res.secrets)

        if res.error_kind is not None or res.reply is None:
            return AgenticSliceResult(
                ok=False,
                error_kind=res.error_kind or "runner_error",
                error_message=_scrub_secret_text(
                    res.error_message or "compactor runner returned no reply",
                    res.secrets,
                ),
                retry_after_s=res.retry_after_s,
            )

        if summary.last_apply_error_kind is not None:
            return AgenticSliceResult(
                ok=False,
                error_kind=summary.last_apply_error_kind,
                error_message=summary.last_apply_error_message,
            )

        if not summary.completed_apply:
            return AgenticSliceResult(
                ok=False,
                error_kind="protocol_error",
                error_message="compactor finished without calling apply_operations",
            )

        return AgenticSliceResult(
            ok=True,
            channels_deleted=tuple(summary.channels_deleted),
            patrol_channel_rev=summary.patrol_channel_rev,
        )


def mark_channel_checked(
    *,
    pool: Pool,
    pool_root: Path,
    synced_root: Path | None,
    slug: str,
    config: HostConfig,
    state_dir: Path,
    commit_message: str,
    now: float,
    acc: RunAccumulator,
    expected_channel_rev: str,
) -> tuple[bool, str | None, str]:
    """Update `checked: YYYY-MM-DD` on `slug` via `publish()` if it still exists."""
    snap = load_pool_snapshot(
        pool_root, pool, synced_root=synced_root, state_dir=state_dir
    )
    if slug not in snap.routing.channels:
        return True, None, ""
    plan = compile_compactor_operations(
        pool=pool,
        routing=snap.routing,
        items=snap.items,
        before_files=snap.before_files,
        operations=(),
        synced_items=snap.synced_items,
        host_tag=config.host.tag,
        state_dir=state_dir,
        mark_checked_channel=slug,
        now_epoch=now,
    )
    if not plan.ops:
        return True, None, ""
    read_deps = {**plan.read_deps, channel_rel_path(slug): expected_channel_rev}
    try:
        pub = publish(
            PublishRequest(
                pool=pool,
                pool_root=pool_root,
                state_dir=state_dir,
                ops=plan.ops,
                read_deps=read_deps,
                synced_read_deps=plan.synced_read_deps,
                synced_root=synced_root,
                commit_message=commit_message,
                allow_legacy_sources=True,
                auto_commit=False,
                auto_push=False,
            )
        )
    except ConflictError as exc:
        return False, "conflict", str(exc)
    except GateError as exc:
        return False, "gate_error", str(exc)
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
    acc.warnings.extend(pub.warnings)
    return True, None, ""


__all__ = [
    "AgenticSliceResult",
    "mark_channel_checked",
    "run_agentic_compactor_slice",
]
