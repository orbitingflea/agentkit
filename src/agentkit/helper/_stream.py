"""Unified session stream adapter and work-token cadence for background helpers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

from agentkit.helper import Config, Cursor, HandledTx, HookEvent, Mark
from agentkit.helper._fs import is_int

if TYPE_CHECKING:
    from agentkit.agent import SessionDelta, SessionTarget

DEFAULT_MAX_CHARS = 6000
USER_MAX_CHARS = 800
ASSISTANT_MAX_CHARS = 400


class StreamWait(Enum):
    WAIT = auto()
    EMPTY = auto()


class AfterCommit(Enum):
    UNLINK = auto()
    DRAIN = auto()
    HOLD = auto()


@dataclass(frozen=True, slots=True)
class StreamRead:
    batch: SessionDelta
    continuing: bool
    after_commit: AfterCommit

    @property
    def committed_seen(self) -> int:
        return self.batch.through_seq if self.continuing else 0

    def cursor(self, seen: int = 0, delta: str = "") -> Cursor:
        return Cursor(
            self.batch.target,
            self.batch.end_seq,
            seen,
            self.committed_seen,
            delta,
        )

    def sig(self) -> HandledTx:
        return HandledTx(
            stream_key=self.batch.source_id,
            cursor=self.batch.end_cursor.to_dict(),
            seq=self.batch.end_seq,
        )

    def render_delta(self, seen: int) -> str:
        return self.batch.render_delta(
            after_seq=seen,
            max_chars=DEFAULT_MAX_CHARS,
            user_max_chars=USER_MAX_CHARS,
            assistant_max_chars=ASSISTANT_MAX_CHARS,
            preserve_last_user=True,
        )


def resolve_target(events: tuple[HookEvent, ...]) -> SessionTarget | None:
    """Resolve the authoritative session target for a coalesced batch of hook events."""
    from agentkit.agent import resolve_hook_session_target

    target: SessionTarget | None = None
    for ev in events:
        target = resolve_hook_session_target(ev, fallback_target=target)
    return target


def read_stream(
    target: SessionTarget,
    mark: Mark,
    helper: Config,
    *,
    last_hook: float,
    now: float,
) -> StreamRead | StreamWait:
    """Read finalized stream progress and apply work-token/idle cadence when configured."""
    from agentkit.agent import StreamTail, parse_session_cursor, parse_session_target

    scheduled = "work_tokens" in helper
    limit: int | None = None
    idle: int | None = None
    if scheduled:
        raw_limit = helper["work_tokens"]
        raw_idle = helper.get("idle_s")
        if not (
            is_int(raw_limit) and raw_limit > 0 and is_int(raw_idle) and raw_idle > 0
        ):
            raise ValueError("work_tokens and idle_s must be positive integers")
        limit = raw_limit
        idle = raw_idle

    raw_target = mark.get("target")
    raw_cursor = mark.get("cursor")
    saved_target = (
        parse_session_target(raw_target) if isinstance(raw_target, dict) else None
    )
    saved_cursor = (
        parse_session_cursor(raw_cursor) if isinstance(raw_cursor, dict) else None
    )
    same_target = (
        saved_target == target
        and saved_cursor is not None
        and saved_cursor.kind == target.kind
    )
    read_cursor = saved_cursor if same_target else None

    batch = target.read_delta(cursor=read_cursor, max_work_tokens=limit)
    if batch is None:
        return StreamWait.WAIT

    continuing = same_target and (
        saved_cursor == target.initial_cursor() or batch.through_seq > 0
    )

    if scheduled:
        assert limit is not None and idle is not None
        last_activity = max(last_hook, batch.last_activity_at or 0.0)
        quiet = now - last_activity >= idle
        if batch.unread_work_tokens < limit and not quiet:
            return StreamWait.WAIT
        if batch.unread_work_tokens == 0:
            return (
                StreamWait.WAIT
                if batch.tail is StreamTail.PENDING
                else StreamWait.EMPTY
            )
        if batch.tail is StreamTail.MORE:
            after = AfterCommit.DRAIN
        elif batch.tail is not StreamTail.COMPLETE or not quiet:
            after = AfterCommit.HOLD
        else:
            after = AfterCommit.UNLINK
        return StreamRead(
            batch=batch,
            continuing=continuing,
            after_commit=after,
        )

    if batch.tail is StreamTail.PENDING or (
        target.stream_authoritative and batch.end_seq == 0
    ):
        return StreamWait.WAIT
    return StreamRead(
        batch=batch,
        continuing=continuing,
        after_commit=AfterCommit.UNLINK,
    )
