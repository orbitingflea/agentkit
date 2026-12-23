"""Live T3 thread session target, snapshot batch, and cold-archive source resolution."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

from agentkit._stream_limits import DEFAULT_TAIL_MAX_ITEMS
from agentkit.agent._errors import ConfigError, SessionViewError, _T3UnavailableError
from agentkit.agent._session_reader import decode_events, read_answer
from agentkit.agent._session_stream_types import (
    ResolvedSessionExcerpt,
    SessionCursor,
    SessionStreamBatch,
    SessionStreamEvent,
    SessionStreamTail,
    SessionTargetStatus,
    T3SessionCursor,
    _clean_nonempty,
    extract_iso_date,
)
from agentkit.agent._view import (
    DEFAULT_T3_TIMEOUT_SECONDS,
    _resolve_t3_base_dir,
    iter_t3_pages,
    make_t3_request,
)
from agentkit.agent._view_archive import resolve_archive_config
from agentkit.agent._view_archive_t3 import read_t3_archive
from agentkit.agent._view_decode import filter_session_events
from agentkit.agent._view_render import render_trace_event
from agentkit.agent._view_types import SessionEvent, check_positive_int


def _follow(
    thread_id: str,
    *,
    base_dir: str | None,
    run_id: str | None = None,
    **options: Any,
) -> tuple[tuple[SessionEvent, ...], Mapping[str, Any]]:
    answer = read_answer(
        make_t3_request(
            "follow", thread_id, base_dir=base_dir, run_id=run_id, **options
        )
    )
    return decode_events(answer), answer


def _read_t3_batch(
    target: T3SessionTarget,
    *,
    context_after: int | None,
    cur_pos: int,
) -> SessionStreamBatch:
    events, answer = _follow(
        target.thread_id,
        base_dir=target.base_dir,
        run_id=target.run_id,
        after_position=cur_pos,
        context_after=context_after,
    )
    events_list: list[SessionStreamEvent] = []
    source_lines: dict[int, str] = {}
    for ev in filter_session_events(events, "trace"):
        text = render_trace_event(ev)
        if not text:
            continue
        assert ev.line is not None
        events_list.append(
            SessionStreamEvent(
                seq=ev.line,
                text=text,
                as_of=extract_iso_date(ev.ts),
                cursor_after=T3SessionCursor(position=ev.line - 1),
                item_id=ev.item_id,
            )
        )
        source_lines[ev.line] = text

    end = answer["position"]
    return SessionStreamBatch(
        target=target,
        events=tuple(events_list),
        through_seq=max(0, cur_pos + 1),
        unread_work_tokens=answer["work"],
        has_pending=answer["has_pending"],
        end_cursor=T3SessionCursor(position=end),
        quiet_stamp=() if answer["has_pending"] else (end,),
        source_id=target.thread_id,
        source_lines=source_lines,
    )


@dataclass(frozen=True, slots=True)
class T3SessionTarget:
    """Canonical address and stream reader for a live T3 thread or single run."""

    thread_id: str
    base_dir: str | None = None
    run_id: str | None = None
    kind: ClassVar[Literal["t3"]] = "t3"

    def __post_init__(self) -> None:
        tid = _clean_nonempty(self.thread_id, "thread_id")
        rid = (
            _clean_nonempty(self.run_id, "run_id") if self.run_id is not None else None
        )
        raw_base = _resolve_t3_base_dir(self.base_dir)
        bdir: str | None = None
        if raw_base is not None:
            resolved = os.path.normpath(os.path.abspath(os.path.expanduser(raw_base)))
            try:
                bdir = str(Path(resolved).resolve(strict=True))
            except OSError:
                bdir = resolved
        object.__setattr__(self, "thread_id", tid)
        object.__setattr__(self, "base_dir", bdir)
        object.__setattr__(self, "run_id", rid)

    @property
    def canonical_key(self) -> str:
        base = f"t3\x00{self.base_dir or ''}\x00{self.thread_id}"
        return f"{base}\x00{self.run_id}" if self.run_id is not None else base

    @property
    def origin(self) -> str:
        return (
            f"t3:{self.thread_id}#{self.run_id}"
            if self.run_id is not None
            else f"t3:{self.thread_id}"
        )

    def initial_cursor(self) -> T3SessionCursor:
        return T3SessionCursor()

    def check(self) -> SessionTargetStatus:
        try:
            next(
                iter_t3_pages(
                    self.thread_id,
                    base_dir=self.base_dir,
                    run_id=self.run_id,
                    limit=0,
                )
            )
            return "live"
        except (ConfigError, SessionViewError):
            return "unreadable"

    def is_quiet(self, quiet_stamp: Sequence[int]) -> bool:
        if len(quiet_stamp) != 1:
            return False
        try:
            pages = iter_t3_pages(
                self.thread_id,
                base_dir=self.base_dir,
                run_id=self.run_id,
                after_position=quiet_stamp[0],
                limit=1,
            )
            return not next(pages)["items"]
        except (ConfigError, SessionViewError):
            return False

    def unread_work(
        self,
        cursor: SessionCursor,
    ) -> int | None:
        if not isinstance(cursor, T3SessionCursor):
            raise ConfigError("t3 session target requires a t3 cursor")
        if cursor.position < 0:
            return None
        return _read_t3_batch(
            self, context_after=None, cur_pos=cursor.position
        ).unread_work_tokens

    def read(
        self,
        *,
        cursor: SessionCursor | None = None,
    ) -> SessionStreamBatch:
        if cursor is not None and not isinstance(cursor, T3SessionCursor):
            raise ConfigError("t3 session target requires a t3 cursor")
        cur_pos = cursor.position if cursor is not None else -1
        if cur_pos >= 0:
            tail_batch = _read_t3_batch(self, context_after=None, cur_pos=cur_pos)
            if not tail_batch.has_unread:
                return tail_batch
        return _read_t3_batch(self, context_after=0, cur_pos=cur_pos)

    def read_tail(
        self,
        *,
        cursor: SessionCursor | None = None,
        work_limit: int | None = None,
        context_after: int | None = None,
        max_items: int = DEFAULT_TAIL_MAX_ITEMS,
    ) -> SessionStreamTail:
        if cursor is not None and not isinstance(cursor, T3SessionCursor):
            raise ConfigError("t3 session target requires a t3 cursor")
        if work_limit is not None:
            check_positive_int(work_limit, "work_limit")
        check_positive_int(max_items, "max_items")

        start = cursor.position if cursor is not None else -1
        events, answer = _follow(
            self.thread_id,
            base_dir=self.base_dir,
            run_id=self.run_id,
            after_position=start,
            work_limit=work_limit,
            context_after=context_after,
            max_items=max_items,
            page_size=max_items,
        )
        end = answer["position"]
        is_open = answer["has_pending"] or answer["has_more"]
        return SessionStreamTail(
            target=self,
            events=events,
            end_cursor=T3SessionCursor(position=end),
            continued=start >= 0,
            end_seq=end + 1,
            has_pending=answer["has_pending"],
            has_more=answer["has_more"],
            omitted=answer["omitted"],
            work_tokens=answer["work"],
            quiet_stamp=() if is_open else (end,),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": "t3", "thread_id": self.thread_id}
        if self.base_dir is not None:
            out["base_dir"] = self.base_dir
        if self.run_id is not None:
            out["run_id"] = self.run_id
        return out


def _resolve_t3_source_excerpt(
    thread_id: str,
    *,
    run_id: str | None = None,
    item_id: str | None = None,
    pos_start: int | None = None,
    pos_end: int | None = None,
    base_dir: Path | str | None = None,
    archive_dir: Path | str | None = None,
    archive_index: Path | str | None = None,
    timeout_seconds: float = DEFAULT_T3_TIMEOUT_SECONDS,
) -> ResolvedSessionExcerpt:
    """Resolve one T3 item or position range from live T3 or cold T3 archive."""
    end = pos_end if pos_end is not None else pos_start
    resolved_base = _resolve_t3_base_dir(base_dir)
    selected: list[SessionEvent] = []
    source_label = (
        f"t3:{thread_id}#{run_id}" if run_id is not None else f"t3:{thread_id}"
    )

    try:
        events, answer = _follow(
            thread_id,
            base_dir=resolved_base,
            run_id=run_id,
            item_id=item_id,
            after_position=(
                pos_start - 1 if item_id is None and pos_start is not None else -1
            ),
            limit=(
                max(1, end - pos_start + 1)
                if item_id is None and pos_start is not None and end is not None
                else None
            ),
            timeout_seconds=timeout_seconds,
        )
        if item_id is not None:
            selected = [ev for ev in events if ev.item_id == item_id]
            is_whole = bool(selected)
        else:
            assert end is not None
            if answer["last"] is not None and answer["last"] < end:
                return ResolvedSessionExcerpt(
                    found=False, reason="line_range_out_of_bounds"
                )
            selected = [
                ev for ev in events if ev.line is not None and ev.line <= end + 1
            ]
            is_whole = answer["position"] >= end
        if answer["has_pending"] and not is_whole:
            return ResolvedSessionExcerpt(found=False, reason="source_unfinalized")
    except _T3UnavailableError:
        selected = []
    except SessionViewError:
        return ResolvedSessionExcerpt(found=False, reason="source_error")

    if not selected:
        try:
            cfg = resolve_archive_config(
                archive_dir=archive_dir, archive_index=archive_index
            )
            archived = (
                read_t3_archive(cfg, thread_id, view="activity", limit=None)
                if cfg.enabled
                else None
            )
        except (ConfigError, SessionViewError):
            return ResolvedSessionExcerpt(found=False, reason="source_not_found")
        if archived is None:
            return ResolvedSessionExcerpt(found=False, reason="source_not_found")
        source_label = (
            f"archive:t3:{thread_id}#{run_id}"
            if run_id is not None
            else f"archive:t3:{thread_id}"
        )
        events = [
            ev
            for ev in archived.view.events
            if ev.item_id is not None and (run_id is None or ev.run_id == run_id)
        ]
        if item_id is not None:
            selected = [ev for ev in events if ev.item_id == item_id]
        elif pos_start is not None and end is not None:
            if end >= len(events):
                return ResolvedSessionExcerpt(
                    found=False, reason="line_range_out_of_bounds"
                )
            selected = events[pos_start : end + 1]
        selected = [ev for ev in selected if ev.kind != "tool_result"]

    if not selected:
        return ResolvedSessionExcerpt(found=False, reason="source_not_found")
    texts = [
        rendered
        for ev in filter_session_events(selected, "trace")
        if (rendered := render_trace_event(ev))
    ]
    if not texts:
        return ResolvedSessionExcerpt(found=False, reason="source_empty")
    return ResolvedSessionExcerpt(
        found=True,
        excerpt="\n".join(texts),
        resolved_path=source_label,
    )
