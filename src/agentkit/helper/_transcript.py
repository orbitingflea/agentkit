"""Bounded streaming transcript tail reader and incremental delta extractor."""

from __future__ import annotations

import errno
import os
from collections import deque
from enum import Enum, auto
from pathlib import Path
from typing import BinaryIO, NamedTuple

from agentkit._stream_limits import DEFAULT_MAX_LINE_BYTES
from agentkit._stream_limits import DEFAULT_TAIL_MAX_BYTES as TAIL_MAX_BYTES
from agentkit._stream_limits import DEFAULT_TAIL_MAX_ITEMS as TAIL_MAX_LINES
from agentkit._stream_limits import STREAM_CHUNK_BYTES as CHUNK_BYTES
from agentkit.helper import Checkpoint, Config, Cursor, HookEvent, Mark
from agentkit.helper._fs import is_int, open_regular

DEFAULT_MAX_SCAN_BYTES = 2_000_000
DEFAULT_MAX_CHARS = 6000
USER_MAX_CHARS = 800
ASSISTANT_MAX_CHARS = 400


class Transcript(NamedTuple):
    path: Path
    canon_path: str
    st_ino: int
    size_bytes: int
    total_lines: int
    tail: bytes
    tail_start_line: int = 1
    more: bool = False
    work_start: int | None = None

    def continues(self, mark: Mark) -> bool:
        if mark.get("path") != self.canon_path or mark.get("ino") != self.st_ino:
            return False
        prev = mark.get("committed_line", 0)
        if self.work_start is not None:
            return self.work_start == prev
        return self.total_lines >= prev

    def snapshot(self, mark: Mark) -> StreamSnapshot:
        continued = self.continues(mark)
        read_from = mark.get("committed_line", 0) if continued else 0
        return StreamSnapshot(
            self, read_from, min(mark.get("line", 0), read_from), continued
        )


class StreamSnapshot(NamedTuple):
    source: Transcript
    read_from: int
    mark_seen: int
    continued: bool

    def cursor(self, seen: int = 0, delta: str = "") -> Cursor:
        return Cursor(
            self.source.path,
            self.source.total_lines,
            self.source.size_bytes,
            seen,
            self.read_from,
            delta,
        )

    def checkpoint(self) -> Checkpoint:
        return Checkpoint(
            path=self.source.canon_path,
            ino=self.source.st_ino,
            committed_line=self.source.total_lines,
            size_bytes=self.source.size_bytes,
        )

    def partial_seen(self, seen: Checkpoint | None) -> int:
        if (
            seen is not None
            and seen["path"] == self.source.canon_path
            and seen["ino"] == self.source.st_ino
            and 0 <= seen["committed_line"] <= self.source.total_lines
        ):
            return seen["committed_line"]
        return 0


def _stream_tail(
    fh: BinaryIO,
    *,
    chunk_bytes: int = CHUNK_BYTES,
    max_tail_bytes: int = TAIL_MAX_BYTES,
    max_tail_lines: int = TAIL_MAX_LINES,
    stop_at: int | None = None,
    max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
) -> tuple[int, int, bytes, int]:
    if chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")
    keep_tail = max_tail_bytes > 0 and max_tail_lines > 0
    tail: deque[tuple[bytes, int]] = deque()
    tail_bytes = 0
    tail_lines = 0
    pending: list[bytes] = []
    pending_len = 0
    pending_oversized = False
    size_bytes = 0
    total_lines = 0

    def _push(piece: bytes, lines: int) -> None:
        nonlocal tail_bytes, tail_lines
        tail.append((piece, lines))
        tail_bytes += len(piece)
        tail_lines += lines
        while len(tail) > 1 and (
            tail_bytes - len(tail[0][0]) >= max_tail_bytes
            or tail_lines - tail[0][1] >= max_tail_lines
        ):
            old_piece, old_lines = tail.popleft()
            tail_bytes -= len(old_piece)
            tail_lines -= old_lines

    while chunk := fh.read(
        chunk_bytes if stop_at is None else min(chunk_bytes, stop_at - fh.tell())
    ):
        size_bytes += len(chunk)
        nl = chunk.count(b"\n")
        total_lines += nl
        if not keep_tail:
            continue
        if nl == 0:
            if not pending_oversized:
                if pending_len + len(chunk) > max_line_bytes:
                    pending.clear()
                    pending_len = 0
                    pending_oversized = True
                else:
                    pending.append(chunk)
                    pending_len += len(chunk)
            continue
        last_nl = chunk.rfind(b"\n")
        if not pending and not pending_oversized:
            _push(chunk[: last_nl + 1], nl)
        else:
            first_nl = chunk.find(b"\n")
            if pending_oversized or pending_len + first_nl > max_line_bytes:
                _push(b"\n", 1)
            else:
                _push(b"".join(pending) + chunk[: first_nl + 1], 1)
            pending.clear()
            pending_len = 0
            pending_oversized = False
            if nl > 1:
                _push(chunk[first_nl + 1 : last_nl + 1], nl - 1)
        rest = chunk[last_nl + 1 :]
        if rest:
            if len(rest) > max_line_bytes:
                pending_oversized = True
            else:
                pending.append(rest)
                pending_len = len(rest)

    if not tail:
        return size_bytes, total_lines, b"", total_lines + 1

    c0, l0 = tail[0]
    if tail_lines > max_tail_lines:
        keep_in_c0 = l0 - (tail_lines - max_tail_lines)
        pos = len(c0) - 1
        for _ in range(keep_in_c0):
            pos = c0.rfind(b"\n", 0, pos)
        if pos >= 0:
            cut = pos + 1
            c0 = c0[cut:]
            tail_bytes -= cut
            tail_lines = max_tail_lines
            l0 = keep_in_c0
            tail[0] = (c0, l0)

    if tail_bytes > max_tail_bytes:
        need_drop = tail_bytes - max_tail_bytes
        if c0[need_drop - 1] == 10:
            cut = need_drop
        else:
            cut = c0.find(b"\n", need_drop) + 1
        dropped_lines = c0.count(b"\n", 0, cut)
        tail_lines -= dropped_lines
        tail_bytes -= cut
        if cut >= len(c0):
            tail.popleft()
        else:
            tail[0] = (c0[cut:], l0 - dropped_lines)

    if not tail:
        return size_bytes, total_lines, b"", total_lines + 1
    raw = tail[0][0] if len(tail) == 1 else b"".join(piece for piece, _ in tail)
    return size_bytes, total_lines, raw, total_lines - tail_lines + 1


def read_transcript(
    path: Path,
    *,
    chunk_bytes: int = CHUNK_BYTES,
    max_tail_bytes: int = TAIL_MAX_BYTES,
    max_tail_lines: int = TAIL_MAX_LINES,
    max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
) -> tuple[Transcript | None, str | None]:
    """Stream a regular transcript in chunks, returning (Transcript, non_reg_reason)."""
    if chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")
    try:
        fd, st = open_regular(path, os.O_RDONLY)
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        if exc.errno in (errno.EINVAL, errno.ELOOP, errno.ENXIO, errno.EISDIR):
            return None, f"transcript is not a regular file: {path}"
        raise
    try:
        with open(fd, "rb", closefd=False) as fh:
            size_bytes, total_lines, tail, tail_start_line = _stream_tail(
                fh,
                chunk_bytes=chunk_bytes,
                max_tail_bytes=max_tail_bytes,
                max_tail_lines=max_tail_lines,
                max_line_bytes=max_line_bytes,
            )
    finally:
        os.close(fd)
    return (
        Transcript(
            path=path,
            canon_path=str(path.resolve()),
            st_ino=st.st_ino,
            size_bytes=size_bytes,
            total_lines=total_lines,
            tail=tail,
            tail_start_line=tail_start_line,
        ),
        None,
    )


def extract_delta_bytes(
    data: bytes,
    *,
    start_line: int = 1,
    tail_start_line: int = 1,
    max_tail_lines: int = TAIL_MAX_LINES,
    max_line_bytes: int = DEFAULT_MAX_LINE_BYTES,
    max_scan_bytes: int = DEFAULT_MAX_SCAN_BYTES,
    max_chars: int = DEFAULT_MAX_CHARS,
    path: Path | str | None = None,
) -> str:
    """Extract a bounded, compact trace excerpt from complete JSONL lines."""
    if max_chars <= 0:
        return ""
    from agentkit.agent import decode_transcript_bytes, render_session_view

    events = decode_transcript_bytes(
        data,
        start_line=start_line,
        tail_start_line=tail_start_line,
        max_tail_lines=max_tail_lines,
        max_line_bytes=max_line_bytes,
        max_scan_bytes=max_scan_bytes,
        path=path,
    )
    if not events:
        return ""
    return render_session_view(
        events,
        view="trace",
        max_chars=max_chars,
        user_max_chars=USER_MAX_CHARS,
        assistant_max_chars=ASSISTANT_MAX_CHARS,
        preserve_last_user=True,
    )


def transcript_path(events: tuple[HookEvent, ...]) -> Path | None:
    for event in reversed(events):
        if path := event.get("transcript_path"):
            return Path(path)
    return None


def _work_tokens(line: bytes, path: Path) -> int:
    import agentkit.agent

    try:
        events = agentkit.agent.decode_transcript_bytes(line, path=path)
    except agentkit.agent.SessionViewError as exc:
        raise ValueError(str(exc)) from exc
    return sum(map(agentkit.agent.estimate_event_work_tokens, events))


class Work(Enum):
    WAIT = auto()
    EMPTY = auto()


def read_work(
    path: Path,
    mark: Mark,
    helper: Config,
    last_hook: float,
    now: float,
) -> Transcript | Work:
    """Read through the first complete line crossing the work threshold."""
    limit = helper["work_tokens"]
    idle = helper.get("idle_s")
    if not (is_int(limit) and limit > 0 and is_int(idle) and idle > 0):
        raise ValueError("work_tokens and idle_s must be positive integers")
    canon = str(path.resolve())
    fd, st = open_regular(path, os.O_RDONLY)
    with os.fdopen(fd, "rb") as stream:
        start = 0
        offset = mark.get("size_bytes", 0)
        if (
            mark.get("path") == canon
            and mark.get("ino") == st.st_ino
            and 0 < offset <= st.st_size
            and "committed_line" in mark
        ):
            stream.seek(offset - 1)
            if stream.read(1) == b"\n":
                start = mark["committed_line"]
            else:
                stream.seek(0)
                for _ in range(mark["committed_line"]):
                    if not stream.readline().endswith(b"\n"):
                        stream.seek(0)
                        break
                else:
                    start = mark["committed_line"]

        end = start
        tokens = 0
        quiet = now - max(last_hook, st.st_mtime) >= idle
        window_start = stream.tell()
        while stream.tell() < st.st_size:
            pos = stream.tell()
            raw = stream.readline(st.st_size - pos)
            if not raw.endswith(b"\n"):
                if quiet and not tokens:
                    raise ValueError("transcript ends in an unfinished record")
                stream.seek(pos)
                break
            end += 1
            tokens += _work_tokens(raw, path)
            if tokens >= limit:
                break
        if tokens < limit and not quiet:
            return Work.WAIT
        if not tokens:
            return Work.EMPTY
        through = stream.tell()
        if stream.seek(max(0, window_start - TAIL_MAX_BYTES - 1)):
            stream.readline(TAIL_MAX_BYTES + 1)
        _, _, tail, _ = _stream_tail(stream, stop_at=through)
        return Transcript(
            path,
            canon,
            st.st_ino,
            through,
            end,
            tail,
            end - tail.count(b"\n") + 1,
            through < st.st_size or not quiet,
            start,
        )
