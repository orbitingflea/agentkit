"""Content-verified subscription read tracking and PostTool nudge handling."""

from __future__ import annotations

import os
import shlex
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from agentkit._markdown import render
from agentkit.agent._errors import SubscriptionError
from agentkit.agent._sub_scope import SubscriptionScope, filter_paths, resolve_home
from agentkit.agent._sub_state import ReadTracker, SubscriptionState
from agentkit.agent._sub_store import (
    log_subscription_error,
    read_subscriptions,
    reconcile_pending_sentinel,
    update_read_tracker,
)
from agentkit.agent._view_decode import decode_tool_outputs

DEFAULT_MAX_NUDGES: Final[int] = 3
_MAX_FINGERPRINT_FILE_BYTES: Final[int] = 262_144
_FINGERPRINT_EDGE_BYTES: Final[int] = 131_072
_MAX_SCAN_BYTES: Final[int] = 32 * 1024 * 1024
_MAX_ANCHOR_CHARS: Final[int] = 96
_MIN_STRONG_LINE_CHARS: Final[int] = 20


def is_regular_file(path: str) -> bool:
    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except OSError:
        return False


def resolve_transcript_path(transcript_path: str | None, *, agent: str) -> str | None:
    """Resolve transcript path, preferring sibling transcript_full.jsonl on agy."""
    if not isinstance(transcript_path, str) or not transcript_path.strip():
        return None
    path = Path(transcript_path)
    if agent == "agy" and path.name == "transcript.jsonl":
        full = path.with_name("transcript_full.jsonl")
        if is_regular_file(str(full)):
            return str(full)
    return transcript_path


def transcript_eof_offset(transcript_path: str | None) -> int:
    if transcript_path is None:
        return 0
    try:
        st = os.stat(transcript_path)
    except OSError:
        return 0
    return st.st_size if stat.S_ISREG(st.st_mode) else 0


def _best_line(lines: Sequence[str], *, min_len: int) -> str | None:
    best: str | None = None
    best_len = -1
    for line in lines:
        n = len(line)
        if n >= min_len and n >= best_len:
            best = line[:_MAX_ANCHOR_CHARS]
            best_len = n
    return best


def file_anchors(path: str) -> tuple[str, ...] | None:
    """Build required verbatim line anchors for a regular file, or None if missing."""
    try:
        st = os.stat(path)
        if not stat.S_ISREG(st.st_mode):
            return None
        with open(path, "rb") as fh:
            if st.st_size <= _MAX_FINGERPRINT_FILE_BYTES:
                raw = fh.read(_MAX_FINGERPRINT_FILE_BYTES)
            else:
                head = fh.read(_FINGERPRINT_EDGE_BYTES)
                fh.seek(max(0, st.st_size - _FINGERPRINT_EDGE_BYTES))
                tail = fh.read(_FINGERPRINT_EDGE_BYTES)
                head_cut = head.rfind(b"\n")
                tail_cut = tail.find(b"\n")
                raw = (
                    (head[:head_cut] if head_cut >= 0 else head)
                    + b"\n"
                    + (tail[tail_cut + 1 :] if tail_cut >= 0 else tail)
                )
    except OSError:
        return None

    lines = [
        ln.strip()
        for ln in raw.decode("utf-8", errors="replace").splitlines()
        if ln.strip()
    ]
    if not lines:
        return ()
    n = len(lines)
    if n >= 20:
        head_start = n // 5
        windows: tuple[Sequence[str], ...] = (
            lines[head_start : max(head_start + 1, (n * 2) // 5)],
            lines[(n * 3) // 4 :],
        )
    elif n >= 2:
        windows = (lines[: n // 2], lines[n // 2 :])
    else:
        windows = (lines,)
    anchors: list[str] = []
    for window in windows:
        picked = _best_line(window, min_len=_MIN_STRONG_LINE_CHARS) or _best_line(
            window, min_len=1
        )
        if picked is not None and picked not in anchors:
            anchors.append(picked)
    return tuple(anchors)


def scan_transcript_for_reads(
    pending: Sequence[str],
    *,
    event_transcript_path: str | None,
    agent: str,
    tracked_path: str | None,
    tracked_offset: int | None,
) -> tuple[set[str], str | None, int | None]:
    """Scan complete transcript lines from the read-window offset and confirm full-body matches."""
    if not pending:
        return set(), tracked_path, tracked_offset

    unmatched: dict[str, set[str]] = {}
    confirmed: set[str] = set()
    skipped = False
    for p in pending:
        anchors = file_anchors(p)
        if anchors is None:
            skipped = True
            continue
        if not anchors:
            confirmed.add(p)
        else:
            unmatched[p] = set(anchors)
    if not unmatched:
        return confirmed, tracked_path, tracked_offset

    current_path = (
        resolve_transcript_path(event_transcript_path, agent=agent) or tracked_path
    )
    if current_path is None:
        return confirmed, tracked_path, tracked_offset
    try:
        st = os.stat(current_path)
    except OSError:
        next_off: int | None = (
            None
            if tracked_offset is None
            else (0 if current_path != tracked_path else tracked_offset)
        )
        return (
            confirmed,
            (tracked_path if tracked_offset is None else current_path),
            next_off,
        )
    if not stat.S_ISREG(st.st_mode):
        return confirmed, tracked_path, tracked_offset

    if tracked_offset is None:
        return confirmed, current_path, st.st_size

    offset = (
        0
        if current_path != tracked_path or st.st_size < tracked_offset
        else tracked_offset
    )
    if st.st_size <= offset:
        return confirmed, current_path, offset

    read_start = max(offset, st.st_size - _MAX_SCAN_BYTES)
    try:
        with open(current_path, "rb") as fh:
            fh.seek(read_start)
            chunk = fh.read(_MAX_SCAN_BYTES)
    except OSError:
        return confirmed, current_path, offset

    chunk_start = read_start
    if read_start > offset:
        first_nl = chunk.find(b"\n")
        if first_nl < 0:
            return confirmed, current_path, offset
        chunk = chunk[first_nl + 1 :]
        chunk_start += first_nl + 1
    last_nl = chunk.rfind(b"\n")
    if last_nl < 0:
        return confirmed, current_path, (offset if skipped else chunk_start)
    scanned_end = chunk_start + last_nl + 1

    raw_lines = chunk[: last_nl + 1].split(b"\n")[:-1]
    first_partial: dict[str, int] = {}
    line_offset = chunk_start
    for raw_line, outputs in zip(
        raw_lines, decode_tool_outputs(raw_lines), strict=True
    ):
        for out in outputs:
            for path, needed in list(unmatched.items()):
                matched = [a for a in needed if a in out]
                if not matched:
                    continue
                needed.difference_update(matched)
                if not needed:
                    confirmed.add(path)
                    del unmatched[path]
                    first_partial.pop(path, None)
                elif path not in first_partial:
                    first_partial[path] = line_offset
            if not unmatched:
                return confirmed, current_path, (offset if skipped else scanned_end)
        line_offset += len(raw_line) + 1

    if skipped:
        return confirmed, current_path, offset
    next_offset = min(first_partial.values()) if first_partial else scanned_end
    return confirmed, current_path, next_offset


def format_entry_line(path: str) -> str:
    try:
        st = os.stat(path)
    except OSError:
        return render("agent/reminder#missing", path=path)
    return (
        render("agent/reminder#entry", path=path, size=st.st_size)
        if stat.S_ISREG(st.st_mode)
        else render("agent/reminder#missing", path=path)
    )


def nudge_text(
    scope: SubscriptionScope,
    pending: Sequence[str],
    *,
    nudge_num: int,
    max_nudges: int,
) -> str:
    q = shlex.quote(scope.token)
    files = "\n".join(format_entry_line(p) for p in pending)
    return render(
        "agent/reminder#reminder",
        number=nudge_num,
        maximum=max_nudges,
        target=q,
        files=files,
    )


def init_read_tracker(
    scope: SubscriptionScope,
    *,
    agent: str,
    transcript_path: str | None,
    max_nudges: int,
    home: Path | None,
    session_id: str,
    post_compact: bool = False,
) -> None:
    """Initialize pending unread entries and transcript EOF offset under flock."""
    resolved_tp = resolve_transcript_path(transcript_path, agent=agent)
    offset: int | None = (
        None
        if (post_compact and resolved_tp is None)
        else transcript_eof_offset(resolved_tp)
    )

    def _init(current: SubscriptionState) -> tuple[ReadTracker | None, None]:
        if max_nudges <= 0:
            return None, None
        readable = tuple(p for p in current.entries if file_anchors(p))
        if not readable:
            return None, None
        eff_tp = resolved_tp
        eff_offset = offset
        if (
            eff_tp is None
            and post_compact
            and current.read_tracker is not None
            and current.read_tracker.session_id == session_id
            and current.read_tracker.transcript_path is not None
        ):
            eff_tp = current.read_tracker.transcript_path
            eff_offset = transcript_eof_offset(eff_tp)
        return ReadTracker(readable, 0, eff_tp, eff_offset, True, session_id), None

    try:
        update_read_tracker(scope, _init, max_nudges=max_nudges, home=home)
    except SubscriptionError as exc:
        log_subscription_error(
            str(exc), home=home, scope_id=scope.scope_id, session_id=session_id
        )


def _tracker_session_matches(state: SubscriptionState, session_id: str) -> bool:
    tracker = state.read_tracker
    if tracker is None:
        return False
    owner = (
        tracker.session_id if tracker.session_id is not None else state.last_session_id
    )
    return owner is None or owner == session_id


def _active_pending(state: SubscriptionState) -> tuple[str, ...]:
    if state.read_tracker is None:
        return ()
    return tuple(
        p
        for p in filter_paths(state.read_tracker.pending, state.entries, keep=True)
        if is_regular_file(p)
    )


def handle_post_tool(
    event: Mapping[str, Any],
    scope: SubscriptionScope,
    *,
    agent: str,
    session_id: str,
    max_nudges: int,
    home: Path | None,
) -> str | None:
    """Verify pending subscription reads against transcript outputs and emit up to max_nudges reminders."""
    home_dir = resolve_home(home)
    if max_nudges <= 0:
        reconcile_pending_sentinel(scope, max_nudges=max_nudges, home=home_dir)
        return None
    try:
        peek = read_subscriptions(scope, home=home_dir)
    except SubscriptionError as exc:
        log_subscription_error(
            str(exc), home=home, scope_id=scope.scope_id, session_id=session_id
        )
        reconcile_pending_sentinel(scope, max_nudges=max_nudges, home=home_dir)
        return None
    if (
        peek is None
        or peek.read_tracker is None
        or not peek.read_tracker.pending
        or peek.read_tracker.nudges >= max_nudges
    ):
        reconcile_pending_sentinel(scope, max_nudges=max_nudges, home=home_dir)
        return None
    if not _tracker_session_matches(peek, session_id):
        return None

    peek_tracker = peek.read_tracker
    peek_active = _active_pending(peek)
    tp_raw = event.get("transcript_path")
    event_tp = tp_raw if isinstance(tp_raw, str) and tp_raw.strip() else None

    if peek_active:
        confirmed, next_tp, next_offset = scan_transcript_for_reads(
            peek_active,
            event_transcript_path=event_tp,
            agent=agent,
            tracked_path=peek_tracker.transcript_path,
            tracked_offset=peek_tracker.transcript_offset,
        )
    else:
        confirmed = set()
        next_tp = peek_tracker.transcript_path
        next_offset = peek_tracker.transcript_offset

    peek_pending_set = set(peek_tracker.pending)

    def _apply(current: SubscriptionState) -> tuple[ReadTracker | None, str | None]:
        tracker = current.read_tracker
        if tracker is None or not tracker.pending:
            return None, None
        if tracker.nudges >= max_nudges:
            return tracker, None
        if not _tracker_session_matches(current, session_id):
            return tracker, None
        if (
            tracker.session_id != peek_tracker.session_id
            or tracker.transcript_path != peek_tracker.transcript_path
            or tracker.transcript_offset != peek_tracker.transcript_offset
            or not set(tracker.pending) <= peek_pending_set
        ):
            return tracker, None
        active = _active_pending(current)
        if not active:
            return None, None
        remaining = tuple(p for p in active if p not in confirmed)
        if not remaining:
            return None, None
        if len(remaining) < len(active):
            return (
                ReadTracker(
                    remaining,
                    tracker.nudges,
                    next_tp,
                    next_offset,
                    True,
                    tracker.session_id,
                ),
                None,
            )
        if tracker.grace:
            return (
                ReadTracker(
                    remaining,
                    tracker.nudges,
                    next_tp,
                    next_offset,
                    False,
                    tracker.session_id,
                ),
                None,
            )
        next_nudges = tracker.nudges + 1
        next_tracker = ReadTracker(
            remaining,
            next_nudges,
            next_tp,
            next_offset,
            True,
            tracker.session_id,
        )
        return (
            next_tracker,
            nudge_text(scope, remaining, nudge_num=next_nudges, max_nudges=max_nudges),
        )

    try:
        _, reply = update_read_tracker(
            scope, _apply, max_nudges=max_nudges, home=home_dir
        )
    except SubscriptionError as exc:
        log_subscription_error(
            str(exc), home=home, scope_id=scope.scope_id, session_id=session_id
        )
        reconcile_pending_sentinel(scope, max_nudges=max_nudges, home=home_dir)
        return None
    return reply
