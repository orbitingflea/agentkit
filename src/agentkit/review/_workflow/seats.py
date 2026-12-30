"""Lock-free seat execution with cancellation, retries, and ordered report merging."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from types import TracebackType
from typing import Any, Generic, Literal, Self, TypeVar

from agentkit.agent import LedgerError, SecretScrubber, save_call
from agentkit.review import (
    CODE_MOUNT,
    MAX_PROMPT_BYTES,
    AgentKitReviewError,
    RunnerFn,
    SeatProfile,
)
from agentkit.review._config import HostConfig
from agentkit.review._runner import (
    check_prompt_size,
    read_no_content,
    run_attempt,
    runner_mounts_workspace,
)
from agentkit.review._workflow.prompts import _commits_truncated, _with_retry_feedback
from agentkit.review._workspace import FrozenWorkspace, StageBusy

# A retry cannot fix these: missing CLI or login, bad model or option, no bwrap, oversized input.
_NO_RETRY_KINDS: frozenset[str] = frozenset(
    {"setup_failed", "sandbox_failed", "input_too_large"}
)

_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class Ok(Generic[_T]):
    """Parsed seat reply."""

    value: _T


@dataclass(frozen=True, slots=True)
class Failed:
    """Terminal seat failure."""

    error: str


@dataclass(frozen=True, slots=True)
class SeatReport(Generic[_T]):
    """Immutable per-seat outcome merged on the main thread in seat order."""

    seat: SeatProfile
    outcome: Ok[_T] | Failed
    call_ids: tuple[str, ...]
    archive_errors: tuple[str, ...]


class SeatRunner:
    """Run seat stages with one outer retry loop, shared cancel event, and safe drain."""

    def __init__(
        self,
        run_id: str,
        command: str,
        host: HostConfig,
        ws: FrozenWorkspace,
        scrubber: SecretScrubber,
        runner_override: Mapping[str, RunnerFn] | None,
        *,
        tool_free: bool = False,
        max_prompt_bytes: int = MAX_PROMPT_BYTES,
    ) -> None:
        self.run_id = run_id
        self.command = command
        self.host = host
        self.ws = ws
        self.scrubber = scrubber
        self.runner_override = runner_override
        self.tool_free = tool_free
        self.max_prompt_bytes = max_prompt_bytes
        self._cancel = threading.Event()
        self._pool: ThreadPoolExecutor | None = None
        self._started = False
        self.call_ids: list[str] = []
        self.archive_errors: list[str] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        self._cancel.set()
        pool = self._pool
        self._pool = None
        if pool is not None:
            try:
                pool.shutdown(wait=True, cancel_futures=True)
            except KeyboardInterrupt as stop:
                raise StageBusy("interrupted while draining active seats") from stop
        return False

    def _record_reports(self, reports: Sequence[SeatReport[Any]]) -> None:
        for report in reports:
            self.call_ids.extend(report.call_ids)
            self.archive_errors.extend(report.archive_errors)

    def _check_stage_prompt(self, prompt: str) -> str | None:
        try:
            check_prompt_size(prompt, max_bytes=self.max_prompt_bytes)
        except AgentKitReviewError as exc:
            if not self._started:
                raise
            return str(exc)
        return None

    def _masked_prompt(
        self, base_prompt: str, last_reply: str | None, last_error: str
    ) -> str:
        scrub = self.scrubber.scrub_text
        return _with_retry_feedback(
            scrub(base_prompt),
            None if last_reply is None else scrub(last_reply),
            scrub(last_error),
            max_prompt_bytes=self.max_prompt_bytes,
        )

    def _ensure_code_for_seat(self, seat: SeatProfile) -> None:
        if runner_mounts_workspace(
            seat.runner,
            self.host.runners,
            self.runner_override,
            tool_free=self.tool_free,
        ):
            self.ws.ensure_code()

    def _ask_one(
        self,
        stage: str,
        seat: SeatProfile,
        base_prompt: str,
        parser: Callable[[str], _T],
        *,
        must_read: bool,
    ) -> SeatReport[_T]:
        waits = self.host.retry_waits_seconds
        total_attempts = 1 + len(waits)
        last_error = ""
        last_reply: str | None = None
        call_ids: list[str] = []
        archive_errors: list[str] = []

        def _report(out: Ok[_T] | Failed) -> SeatReport[_T]:
            return SeatReport(seat, out, tuple(call_ids), tuple(archive_errors))

        for attempt in range(1, total_attempts + 1):
            if self._cancel.is_set():
                return _report(Failed("cancelled"))
            sent_reply, sent_error = last_reply, last_error
            prompt = self._masked_prompt(base_prompt, sent_reply, sent_error)
            if (err := self._check_stage_prompt(prompt)) is not None:
                return _report(Failed(err))
            self._ensure_code_for_seat(seat)
            call_result = run_attempt(
                seat=seat,
                attempt=attempt,
                mounts=self.ws.mounts,
                cwd=CODE_MOUNT,
                prompt=prompt,
                timeout_seconds=self.host.limits.time_limit_seconds,
                memory_limit_mb=self.host.limits.memory_limit_mb,
                scratch_dir=self.host.limits.scratch_dir,
                custom_runners=self.host.runners,
                runner_override=self.runner_override,
                harness_options=self.host.harnesses,
                tags={
                    "run_id": self.run_id,
                    "command": self.command,
                    "stage": stage,
                    "seat": seat.name,
                    "attempt": str(attempt),
                },
                scrubber=self.scrubber,
                tool_free=self.tool_free,
            )

            rec = call_result.record
            outcome: Ok[_T] | None = None
            ledger_rec = rec

            if rec.ok and must_read and read_no_content(rec):
                last_reply = None
                last_error = "input_unread: no review tool returned file content"
                ledger_rec = replace(
                    rec,
                    status="error",
                    error_kind="invalid_output",
                    error_message=last_error,
                )
            elif rec.ok and rec.reply is not None and rec.reply.strip():
                try:
                    outcome = Ok(parser(rec.reply))
                except (TypeError, ValueError) as exc:
                    last_reply = rec.reply
                    last_error = str(exc)
                    ledger_rec = replace(
                        rec,
                        status="error",
                        error_kind="invalid_output",
                        error_message=self.scrubber.scrub_text(last_error)[:2000],
                    )
            elif rec.ok:
                last_reply = None
                last_error = "empty_reply: runner returned empty reply"
                ledger_rec = replace(
                    rec,
                    status="error",
                    error_kind="invalid_output",
                    error_message=last_error,
                )
            else:
                last_reply = None
                last_error = (
                    f"{rec.error_kind}: {rec.error_message}"
                    if rec.error_message
                    else str(rec.error_kind or "runner_error")
                )

            call_ids.append(rec.call_id)
            if self.host.calls_database is not None:
                archived_rec = replace(
                    ledger_rec,
                    prompt=self._masked_prompt(base_prompt, sent_reply, sent_error),
                )
                try:
                    save_call(
                        archived_rec,
                        ledger_path=self.host.calls_database,
                        scrubber=self.scrubber,
                    )
                except (
                    LedgerError,
                    OSError,
                    RuntimeError,
                    ValueError,
                    sqlite3.Error,
                ) as exc:
                    archive_errors.append(f"calls_database: {exc}")

            if outcome is not None:
                return _report(outcome)
            if rec.error_kind in _NO_RETRY_KINDS:
                break

            if (
                attempt <= len(waits)
                and waits[attempt - 1] > 0
                and self._cancel.wait(waits[attempt - 1])
            ):
                return _report(Failed("cancelled"))

        return _report(Failed(last_error or "exhausted attempts"))

    def _ask_chain(
        self,
        stage: str,
        chain: Sequence[SeatProfile],
        base_prompt: str,
        parser: Callable[[str], _T],
        *,
        must_read: bool,
    ) -> list[SeatReport[_T]]:
        reports: list[SeatReport[_T]] = []
        for seat in chain:
            rep = self._ask_one(stage, seat, base_prompt, parser, must_read=must_read)
            reports.append(rep)
            if isinstance(rep.outcome, Ok) or self._cancel.is_set():
                break
        return reports

    def ask_all(
        self,
        stage: str,
        seats: Sequence[Sequence[SeatProfile]],
        prompt: str,
        parser: Callable[[str], _T],
    ) -> list[list[SeatReport[_T]]]:
        """Run all seat chains in parallel and merge immutable SeatReports in slot order.

        A built-in seat counts only if it read some of the change.
        """
        if (err := self._check_stage_prompt(prompt)) is not None:
            return [[SeatReport(chain[0], Failed(err), (), ())] for chain in seats]

        for chain in seats:
            if chain:
                self._ensure_code_for_seat(chain[0])

        self._started = True
        if self._pool is None:
            self._pool = ThreadPoolExecutor(
                max_workers=max(1, self.host.limits.max_parallel)
            )
        must_read = not self.tool_free and bool(
            self.ws.changed_paths
            or self.ws.inspected_attachments
            or _commits_truncated(self.ws.commits)
        )
        futs: list[Future[list[SeatReport[_T]]]] = [
            self._pool.submit(
                self._ask_chain, stage, chain, prompt, parser, must_read=must_read
            )
            for chain in seats
        ]
        slot_reports: list[list[SeatReport[_T]]] = []
        for fut in futs:
            reps = fut.result()
            self._record_reports(reps)
            slot_reports.append(reps)
        return slot_reports

    def ask_first(
        self,
        stage: str,
        seats: Sequence[SeatProfile],
        prompt: str,
        parser: Callable[[str], _T],
    ) -> list[SeatReport[_T]]:
        """Run seats sequentially on the main thread until one returns Ok."""
        if (err := self._check_stage_prompt(prompt)) is not None:
            return [SeatReport(seat, Failed(err), (), ()) for seat in seats]

        self._started = True
        reports = self._ask_chain(stage, seats, prompt, parser, must_read=False)
        self._record_reports(reports)
        return reports
