"""Read one finalized session window for all plugins in a batch."""

from __future__ import annotations

from enum import Enum, auto
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from agentkit.helper import Checkpoint, Config, Cursor, HookEvent, Mark
from agentkit.helper._fs import is_int, parse_timestamp

if TYPE_CHECKING:
    from agentkit.agent import SessionStreamTail, SessionTarget


class Work(Enum):
    WAIT = auto()
    EMPTY = auto()


class StreamSnapshot(NamedTuple):
    source: SessionStreamTail
    read_from: int
    mark_seen: int
    more: bool
    growth_size: int

    def cursor(self, seen: int = 0, delta: str = "") -> Cursor:
        path = self.source.file_path
        req_events = [
            event
            for event in self.source.events
            if event.kind in ("user", "agent_message")
            and event.line is not None
            and event.line > seen
        ]
        return Cursor(
            Path(path) if path else None,
            self.source.end_seq,
            self.source.file_size,
            seen,
            self.read_from,
            delta,
            tuple(event.text for event in req_events),
            tuple(parse_timestamp(event.ts) for event in req_events),
        )

    def checkpoint(self) -> Checkpoint:
        return Checkpoint(
            target=self.source.target,
            cursor=self.source.end_cursor,
            committed_line=self.source.end_seq,
        )

    def delta(self, seen: int) -> str:
        from agentkit.agent import render_session_view

        text = render_session_view(
            [
                event
                for event in self.source.events
                if event.line is not None and event.line > seen
            ],
            view="trace",
            max_chars=6000,
            user_max_chars=800,
            assistant_max_chars=400,
            preserve_last_user=True,
        )
        if self.source.omitted:
            return f"(at least {self.source.omitted} earlier entries are not shown)\n{text}"
        return text


def read_snapshot(
    target: SessionTarget,
    mark: Mark,
    helper: Config,
    last_hook: Path,
    event: HookEvent,
    now: float,
) -> StreamSnapshot | Work:
    limit = helper.get("work_tokens")
    idle = helper.get("idle_s", 0)
    min_work = helper.get("min_work_tokens")
    if "work_tokens" in helper and not (
        is_int(limit) and limit > 0 and is_int(idle) and idle > 0
    ):
        raise ValueError("work_tokens and idle_s must be positive integers")
    if "min_work_tokens" in helper and (
        limit is None or not (is_int(min_work) and 0 < min_work <= limit)
    ):
        raise ValueError("min_work_tokens must be a positive integer <= work_tokens")
    cursor = mark.get("cursor") if mark.get("target") == target else None
    seen = mark.get("line", 0)
    context_after = None
    if not helper.get("stateless"):
        if limit is None:
            from agentkit.agent import DEFAULT_TAIL_MAX_ITEMS

            context_after = max(
                0, mark.get("committed_line", 0) - DEFAULT_TAIL_MAX_ITEMS
            )
        elif cursor is not None and seen < mark.get("committed_line", 0):
            context_after = seen
    path = event.get("transcript_path")
    try:
        size = Path(path).stat().st_size if path else 0
    except OSError:
        size = 0
    tail = target.read_tail(
        cursor=cursor, work_limit=limit, context_after=context_after
    )
    if tail.pending_event:
        return Work.WAIT
    more = tail.has_more
    if limit is not None:
        quiet = now - max(last_hook.stat().st_mtime, tail.modified_at) >= idle
        if tail.work_tokens < limit and not quiet:
            return Work.WAIT
        if not tail.work_tokens or (
            not tail.continued and min_work is not None and tail.work_tokens < min_work
        ):
            if tail.has_pending and not more:
                raise ValueError("transcript ends in an unfinished record")
            return Work.WAIT if more else Work.EMPTY
        more = more or tail.has_pending or not quiet
    read_from = tail.start_seq
    return StreamSnapshot(tail, read_from, min(seen, read_from), more, size)
