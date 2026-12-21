"""Live T3 thread session target, snapshot batch, and cold-archive source resolution."""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar, Literal

from agentkit._stream_limits import DEFAULT_TAIL_MAX_ITEMS
from agentkit.agent._errors import ConfigError, SessionViewError
from agentkit.agent._session_stream_types import (
    ResolvedSessionExcerpt,
    SessionCursor,
    SessionStreamBatch,
    SessionStreamEvent,
    SessionStreamTail,
    SessionTargetStatus,
    T3SessionCursor,
    _clean_nonempty,
    _nonneg_int,
    extract_iso_date,
)
from agentkit.agent._view import (
    DEFAULT_T3_TIMEOUT_SECONDS,
    _resolve_t3_base_dir,
    _run_t3_show_json,
    _T3UnavailableError,
)
from agentkit.agent._view_archive import resolve_archive_config
from agentkit.agent._view_archive_t3 import read_t3_archive
from agentkit.agent._view_decode import filter_session_events
from agentkit.agent._view_render import render_session_view
from agentkit.agent._view_snapshot import parse_t3_item
from agentkit.agent._view_types import SessionEvent, check_positive_int
from agentkit.agent._view_work import estimate_event_work_tokens


def _show_t3_items(
    thread_id: str,
    *,
    base_dir: str | None,
    limit: int | None = None,
    after_position: int | None = None,
    page_limit: int | None = None,
    item_id: str | None = None,
    all_items: bool = False,
    timeout_seconds: float = DEFAULT_T3_TIMEOUT_SECONDS,
) -> list[object]:
    payload = _run_t3_show_json(
        thread_id,
        base_dir=base_dir,
        view="trace",
        limit=limit,
        after_position=after_position,
        page_limit=page_limit,
        item_id=item_id,
        all_items=all_items,
        timeout_seconds=timeout_seconds,
    )
    return payload["items"]


def _parse_t3_stream_item(raw: object) -> tuple[SessionEvent, int, bool]:
    event = parse_t3_item(raw)
    assert isinstance(raw, Mapping)
    position = _nonneg_int(raw.get("position"), -1)
    if position < 0:
        raise SessionViewError("t3 item missing required 'position'")
    raw_finalized = raw.get("finalized")
    if not isinstance(raw_finalized, bool):
        raise SessionViewError("t3 item missing required boolean 'finalized'")
    return event, position, raw_finalized


def _build_t3_batch(
    target: T3SessionTarget,
    raw_items: Sequence[object],
    *,
    cur_pos: int,
) -> SessionStreamBatch:
    ordered = sorted(
        (_parse_t3_stream_item(item) for item in raw_items),
        key=lambda entry: entry[1],
    )

    through_seq = max(0, cur_pos + 1)
    events_list: list[SessionStreamEvent] = []
    source_lines: dict[int, str] = {}
    has_pending = False
    last_finalized_pos = cur_pos
    unread_work = 0
    for ev, pos, finalized in ordered:
        if not finalized:
            has_pending = True
            break
        last_finalized_pos = max(last_finalized_pos, pos)
        text = render_session_view((ev,), view="trace")
        if not text:
            continue
        seq = pos + 1
        events_list.append(
            SessionStreamEvent(
                seq=seq,
                text=text,
                as_of=extract_iso_date(ev.ts),
                cursor_after=T3SessionCursor(position=pos),
                item_id=ev.item_id,
            )
        )
        source_lines[seq] = text
        if seq > through_seq:
            unread_work += estimate_event_work_tokens(ev)

    return SessionStreamBatch(
        target=target,
        events=tuple(events_list),
        through_seq=through_seq,
        unread_work_tokens=unread_work,
        has_pending=has_pending,
        end_cursor=T3SessionCursor(position=last_finalized_pos),
        quiet_stamp=(last_finalized_pos,) if not has_pending else (),
        source_id=target.thread_id,
        source_lines=source_lines,
    )


@dataclass(frozen=True, slots=True)
class T3SessionTarget:
    """Canonical address and stream reader for a live T3 thread."""

    thread_id: str
    base_dir: str | None = None
    kind: ClassVar[Literal["t3"]] = "t3"

    def __post_init__(self) -> None:
        tid = _clean_nonempty(self.thread_id, "thread_id")
        raw_base = _resolve_t3_base_dir(self.base_dir)
        bdir = (
            os.path.normpath(os.path.abspath(os.path.expanduser(raw_base)))
            if raw_base is not None
            else None
        )
        object.__setattr__(self, "thread_id", tid)
        object.__setattr__(self, "base_dir", bdir)

    @property
    def canonical_key(self) -> str:
        return f"t3\x00{self.base_dir or ''}\x00{self.thread_id}"

    @property
    def origin(self) -> str:
        return f"t3:{self.thread_id}"

    def initial_cursor(self) -> T3SessionCursor:
        return T3SessionCursor()

    def check(self) -> SessionTargetStatus:
        try:
            _show_t3_items(
                self.thread_id,
                base_dir=self.base_dir,
                limit=0,
            )
            return "live"
        except (ConfigError, SessionViewError):
            return "unreadable"

    def is_quiet(self, quiet_stamp: Sequence[int]) -> bool:
        if len(quiet_stamp) != 1:
            return False
        try:
            items = _show_t3_items(
                self.thread_id,
                base_dir=self.base_dir,
                after_position=quiet_stamp[0],
                page_limit=1,
            )
            return len(items) == 0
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
        raw_items = _show_t3_items(
            self.thread_id,
            base_dir=self.base_dir,
            after_position=cursor.position,
        )
        return _build_t3_batch(
            self, raw_items, cur_pos=cursor.position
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
            tail_batch = _build_t3_batch(
                self,
                _show_t3_items(
                    self.thread_id,
                    base_dir=self.base_dir,
                    after_position=cur_pos,
                ),
                cur_pos=cur_pos,
            )
            if not tail_batch.has_unread:
                return tail_batch
        raw_items = _show_t3_items(
            self.thread_id,
            base_dir=self.base_dir,
            all_items=True,
        )
        return _build_t3_batch(self, raw_items, cur_pos=cur_pos)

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

        continued = cursor is not None and cursor.position >= 0
        last_finalized_pos = cursor.position if continued else -1
        page_after = last_finalized_pos
        if context_after is not None:
            page_after = min(page_after, context_after - 1)
        events: deque[SessionEvent] = deque(maxlen=max_items)
        work_tokens = 0
        has_pending = False
        has_more = False

        while True:
            payload = _run_t3_show_json(
                self.thread_id,
                base_dir=self.base_dir,
                view="trace",
                after_position=page_after,
                page_limit=max_items,
            )
            page_has_more = payload.get("hasMore")
            if not isinstance(page_has_more, bool):
                raise SessionViewError("t3 response missing required boolean 'hasMore'")
            ordered = sorted(
                (_parse_t3_stream_item(item) for item in payload["items"]),
                key=lambda entry: entry[1],
            )
            if ordered and ordered[0][1] <= page_after:
                raise SessionViewError(
                    "t3 paginated stream returned non-advancing position"
                )
            for idx, (ev, pos, finalized) in enumerate(ordered):
                if not finalized:
                    has_pending = True
                    break
                events.append(replace(ev, line=pos + 1))
                if pos <= last_finalized_pos:
                    continue
                last_finalized_pos = pos
                work_tokens += estimate_event_work_tokens(ev)
                if work_limit is not None and work_tokens >= work_limit:
                    has_more = (idx + 1 < len(ordered)) or page_has_more
                    break
            if has_pending or has_more or not page_has_more:
                break
            if not ordered:
                raise SessionViewError(
                    "t3 paginated stream reported hasMore with empty items"
                )
            page_after = ordered[-1][1]

        return SessionStreamTail(
            target=self,
            events=tuple(events),
            end_cursor=T3SessionCursor(position=last_finalized_pos),
            continued=continued,
            end_seq=last_finalized_pos + 1,
            has_pending=has_pending,
            has_more=has_more,
            work_tokens=work_tokens,
            quiet_stamp=(
                (last_finalized_pos,) if not has_pending and not has_more else ()
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": "t3", "thread_id": self.thread_id}
        if self.base_dir is not None:
            out["base_dir"] = self.base_dir
        return out


def _resolve_t3_source_excerpt(
    thread_id: str,
    *,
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
    source_label = f"t3:{thread_id}"

    try:
        raw_items = _show_t3_items(
            thread_id,
            base_dir=resolved_base,
            item_id=item_id,
            after_position=(
                pos_start - 1 if item_id is None and pos_start is not None else None
            ),
            page_limit=(
                max(1, end - pos_start + 1)
                if item_id is None and pos_start is not None and end is not None
                else None
            ),
            timeout_seconds=timeout_seconds,
        )
        parsed = [_parse_t3_stream_item(raw) for raw in raw_items]
        if item_id is not None:
            matched = [entry for entry in parsed if entry[0].item_id == item_id]
        elif pos_start is not None and end is not None:
            matched = [entry for entry in parsed if pos_start <= entry[1] <= end]
            if parsed and (not matched or max(pos for _, pos, _ in matched) < end):
                return ResolvedSessionExcerpt(
                    found=False, reason="line_range_out_of_bounds"
                )
        else:
            matched = []
        if any(not fin for _, _, fin in matched):
            return ResolvedSessionExcerpt(found=False, reason="source_unfinalized")
        selected = [ev for ev, _, _ in sorted(matched, key=lambda entry: entry[1])]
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
        source_label = f"archive:t3:{thread_id}"
        events = [ev for ev in archived.view.events if ev.item_id is not None]
        if item_id is not None:
            selected = [
                ev
                for ev in filter_session_events(events, "trace")
                if ev.item_id == item_id and ev.kind != "tool_result"
            ]
        elif pos_start is not None and end is not None:
            if end >= len(events):
                return ResolvedSessionExcerpt(
                    found=False, reason="line_range_out_of_bounds"
                )
            selected = [
                ev
                for ev in filter_session_events(events[pos_start : end + 1], "trace")
                if ev.kind != "tool_result"
            ]

    if not selected:
        return ResolvedSessionExcerpt(found=False, reason="source_not_found")
    texts = [
        rendered
        for ev in selected
        if (rendered := render_session_view((ev,), view="trace"))
    ]
    if not texts:
        return ResolvedSessionExcerpt(found=False, reason="source_empty")
    return ResolvedSessionExcerpt(
        found=True,
        excerpt="\n".join(texts),
        resolved_path=source_label,
    )
