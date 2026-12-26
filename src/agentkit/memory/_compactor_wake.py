"""Compactor wakes: one agentic model turn per page of a buffer flush or a channel patrol."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from agentkit._markdown import render
from agentkit.memory import (
    AgentKitMemoryError,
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
    channel_sections,
    load_pool_snapshot,
    record_plan_telemetry,
    routing_sections,
)
from agentkit.memory._compactor_mcp import compactor_mcp_server
from agentkit.memory._compactor_ops import compile_compactor_operations
from agentkit.memory._compactor_scheduler import (
    CompactorState,
    CompactorUnit,
    record_buffer_item_failure,
    record_channel_completed,
    record_channel_failure,
    record_channel_page_progress,
    save_compactor_state,
)
from agentkit.memory._compactor_slice import format_item_card, next_slice
from agentkit.memory._compactor_tool_state import (
    CompactorToolContext,
    ToolTelemetrySummary,
    fold_telemetry_events,
)
from agentkit.memory._ids import item_sort_key, pool_for_item_id
from agentkit.memory._locks import sha256_bytes
from agentkit.memory._prompts import COMPACTOR_OPERATING_GUIDE, build_compactor_prompt
from agentkit.memory._publish import PublishRequest, publish
from agentkit.memory._quota import is_outage_error_kind
from agentkit.memory._runners import _invoke_runner, _scrub_secret_text
from agentkit.memory._selector_format import _est_tokens
from agentkit.memory._store import channel_rel_path, item_rel_path
from agentkit.memory._types import REDIRECTS_FILENAME, V3_DIRNAME

_MAX_PAGES = 256
_GUIDE_TOKENS = _est_tokens(COMPACTOR_OPERATING_GUIDE) + 64


class WakeError(AgentKitMemoryError):
    """A wake that stopped before its last page."""

    def __init__(
        self, kind: str, message: str, retry_after_s: float | None = None
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.retry_after_s = retry_after_s


def _abs(path: Path) -> str:
    return os.path.abspath(path.expanduser())


@dataclass(slots=True)
class Wake:
    """One scheduled unit on one pool, with what each of its pages needs."""

    unit: CompactorUnit
    pool_root: Path
    synced_root: Path | None
    state: CompactorState
    config: HostConfig
    seat: SeatProfile
    runner: RunnerFn
    state_dir: Path
    now: float
    acc: RunAccumulator
    repo_root: Path | None = None

    def run(self) -> None:
        """Run all pages of the unit, or raise `WakeError`."""
        if self.unit.channel is None:
            self._flush_buffer()
        else:
            self._patrol(self.unit.channel)

    def _snapshot(self) -> PoolSnapshot:
        return load_pool_snapshot(
            self.pool_root,
            self.unit.pool,
            synced_root=self.synced_root,
            state_dir=self.state_dir,
        )

    def _save(self) -> None:
        self.state.last_run_at = self.now
        save_compactor_state(self.state_dir, self.unit.pool, self.state)

    def _settle_buffer_items(self, item_ids: Iterable[str]) -> None:
        """Delay the next try of each item that is still in the buffer."""
        buffered = self._snapshot().routing.buffer_ids
        for iid in item_ids:
            if iid in buffered:
                record_buffer_item_failure(self.state, iid, now=self.now)
            else:
                self.state.buffer_items.pop(iid, None)
        self._save()

    def _flush_buffer(self) -> None:
        snap = self._snapshot()
        targets = [iid for iid in self.unit.buffer_ids if iid in snap.items]
        if not targets:
            return
        header = render("memory/wake#flush", reason=self.unit.reason)
        signal = render("memory/wake#buffer", count=len(targets))
        waiting, shown = targets, frozenset[str]()
        for page_number in range(1, _MAX_PAGES + 1):
            waiting = [iid for iid in waiting if iid in snap.items]
            page = next_slice(
                wake_header=header,
                guide_tokens=_GUIDE_TOKENS,
                sections={
                    **routing_sections(snap, self.state),
                    "conflicts": snap.conflict_lines(set(waiting)),
                    "signals": [signal],
                },
                cards=[(iid, format_item_card(snap.items[iid])) for iid in waiting],
                shown=shown,
                page_number=page_number,
            )
            try:
                self.run_page(
                    snap,
                    page.section_text,
                    f"agentkit-memory: flush {self.unit.pool.value} L0 buffer",
                )
            except WakeError as exc:
                if not is_outage_error_kind(exc.kind):
                    self._settle_buffer_items(page.item_ids)
                raise
            if page.is_final_page:
                break
            shown |= page.shown_lines
            waiting = [iid for iid in waiting if iid not in page.item_ids]
            snap = self._snapshot()
        self._settle_buffer_items(targets)

    def _patrol(self, slug: str) -> None:
        unit, state, now = self.unit, self.state, self.now
        header = render(
            "memory/wake#patrol", kind=unit.kind, channel=slug, reason=unit.reason
        )
        commit_message = (
            f"agentkit-memory: compact {unit.pool.value}/{slug} ({unit.kind})"
        )
        progress = state.channels.get(slug)
        cursor = progress.cursor_item_id if progress is not None else ""
        shown = frozenset[str]()
        for page_number in range(1, _MAX_PAGES + 1):
            snap = self._snapshot()
            channel = snap.routing.channels.get(slug)
            if channel is None:
                return
            page = next_slice(
                wake_header=header,
                guide_tokens=_GUIDE_TOKENS,
                sections={
                    **routing_sections(snap, state),
                    **channel_sections(
                        snap,
                        slug,
                        state=state,
                        state_dir=self.state_dir,
                        policy=self.config.compactor,
                        now=now,
                    ),
                },
                cards=[
                    (
                        iid,
                        format_item_card(
                            snap.items[iid], channels=snap.channels_of(iid)
                        ),
                    )
                    for iid in sorted(channel.members, key=item_sort_key)
                    if iid in snap.items
                    and (not cursor or item_sort_key(iid) > item_sort_key(cursor))
                ],
                shown=shown,
                page_number=page_number,
            )
            try:
                done = self.run_page(
                    snap, page.section_text, commit_message, patrol_channel=slug
                )
                shown |= page.shown_lines
                cursor = page.item_ids[-1] if page.item_ids else cursor
                is_deleted = slug in done.channels_deleted
                if page.is_final_page and not is_deleted:
                    self._mark_checked(slug, commit_message, done.patrol_channel_rev)
            except WakeError as exc:
                if not is_outage_error_kind(exc.kind):
                    record_channel_failure(state, slug, now=now, cursor_item_id=cursor)
                    self._save()
                raise
            if page.is_final_page or is_deleted:
                left = self._snapshot().routing.channels.get(slug)
                record_channel_completed(
                    state,
                    slug,
                    member_count=len(left.members) if left is not None else 0,
                    policy=self.config.compactor,
                    now=now,
                    was_patrol=(unit.kind == "patrol"),
                    was_oversized=(unit.kind == "oversized"),
                )
                self._save()
                return
            record_channel_page_progress(state, slug, cursor_item_id=cursor, now=now)
            self._save()

    def run_page(
        self,
        snap: PoolSnapshot,
        text: str,
        commit_message: str,
        *,
        patrol_channel: str | None = None,
    ) -> ToolTelemetrySummary:
        """Run one model turn with the private MCP tools and add its telemetry to `acc`."""
        config = self.config
        sources = config.paths.sources
        repo_root = self.repo_root if self.repo_root is not None else sources.repo_root
        synced_root = self.synced_root
        with tempfile.TemporaryDirectory(prefix="agentkit-memory-cmp-") as tmp:
            tmp_root = Path(os.path.realpath(tmp))
            telemetry_log = tmp_root / "telemetry.jsonl"
            ctx_path = tmp_root / "context.json"
            initial_seen_synced_revs: dict[str, str | None] = {
                item_rel_path(iid): item.revision.sha256
                for iid, item in snap.synced_items.items()
            }
            if snap.synced_loaded:
                initial_seen_synced_revs[f"{V3_DIRNAME}/{REDIRECTS_FILENAME}"] = (
                    snap.synced_redirects_rev
                )
                for rec in snap.routing.conflicts:
                    if pool_for_item_id(rec.id_b) is Pool.SYNCED:
                        initial_seen_synced_revs.setdefault(
                            item_rel_path(rec.id_b), None
                        )
            CompactorToolContext(
                pool=self.unit.pool.value,
                pool_root=_abs(self.pool_root),
                synced_root=_abs(synced_root) if synced_root is not None else None,
                state_dir=_abs(self.state_dir),
                host_tag=config.host.tag,
                transcript_roots=[_abs(p) for p in sources.transcript_roots],
                repo_root=_abs(repo_root) if repo_root is not None else None,
                receipt_log=str(tmp_root / "receipts.jsonl"),
                telemetry_log=str(telemetry_log),
                drawer_soft_min=config.compactor.drawer_soft_min,
                drawer_soft_max=config.compactor.drawer_soft_max,
                now_epoch=self.now,
                commit_message=commit_message,
                initial_seen_revs={
                    rel: digest
                    for rel, raw in snap.before_files.items()
                    if (digest := sha256_bytes(raw)) is not None
                },
                initial_seen_synced_revs=initial_seen_synced_revs,
                patrol_channel=patrol_channel,
            ).write_private(ctx_path)
            res = _invoke_runner(
                prompt=build_compactor_prompt(pool=self.unit.pool, slice_text=text),
                seat=self.seat,
                timeout_seconds=config.compactor.timeout_seconds,
                runner=self.runner,
                tmp_prefix="agentkit-memory-cmp-turn-",
                mcp_server=compactor_mcp_server(ctx_path),
            )
            done = fold_telemetry_events(telemetry_log, self.acc, secrets=res.secrets)
        if res.error_kind is not None or res.reply is None:
            message = res.error_message or "compactor runner returned no reply"
            raise WakeError(
                res.error_kind or "runner_error",
                _scrub_secret_text(message, res.secrets),
                res.retry_after_s,
            )
        if done.error is not None:
            raise WakeError(*done.error)
        if not done.is_applied:
            raise WakeError(
                "protocol_error", "compactor finished without calling apply_operations"
            )
        self.acc.pages_processed += 1
        return done

    def _mark_checked(
        self, slug: str, commit_message: str, expected_rev: str | None
    ) -> None:
        """Set today's `checked` date on `slug` via `publish()` if it still exists."""
        snap = self._snapshot()
        if slug not in snap.routing.channels:
            return
        plan = compile_compactor_operations(
            pool=self.unit.pool,
            routing=snap.routing,
            items=snap.items,
            before_files=snap.before_files,
            operations=(),
            synced_items=snap.synced_items,
            host_tag=self.config.host.tag,
            state_dir=self.state_dir,
            mark_checked_channel=slug,
            now_epoch=self.now,
        )
        if not plan.ops:
            return
        try:
            published = publish(
                PublishRequest(
                    pool=self.unit.pool,
                    pool_root=self.pool_root,
                    state_dir=self.state_dir,
                    ops=plan.ops,
                    read_deps={**plan.read_deps, channel_rel_path(slug): expected_rev},
                    synced_read_deps=plan.synced_read_deps,
                    synced_root=self.synced_root,
                    commit_message=commit_message,
                    allow_legacy_sources=True,
                    auto_commit=False,
                    auto_push=False,
                )
            )
        except ConflictError as exc:
            raise WakeError("conflict", str(exc)) from exc
        except GateError as exc:
            raise WakeError("gate_error", str(exc)) from exc
        except (AgentKitMemoryError, OSError) as exc:
            raise WakeError("store_error", str(exc)) from exc
        record_plan_telemetry(
            self.acc, plan, snap=snap, state_dir=self.state_dir, published=published
        )
