"""Standalone local transcript file target and immutable snapshot batch."""

from __future__ import annotations

import hashlib
import os
import stat
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, ClassVar, Literal

from agentkit._source_hash import (
    file_header_hash8,
    full_excerpt_sha256,
    header_hash8_bytes,
    slice_regular_file_lines,
)
from agentkit.agent._errors import ConfigError, SessionViewError
from agentkit.agent._session_stream_types import (
    FileSessionCursor,
    ResolvedSessionExcerpt,
    SessionCursor,
    SessionDelta,
    SessionStreamBatch,
    SessionStreamEvent,
    SessionTargetStatus,
    StreamTail,
    _clean_nonempty,
    _validate_max_work_tokens,
    extract_iso_date,
    extract_record_iso_date,
)
from agentkit.agent._view_decode import (
    decode_transcript_bytes,
    decode_transcript_line,
    filter_session_events,
)
from agentkit.agent._view_render import render_session_view
from agentkit.agent._view_types import SessionEvent
from agentkit.agent._view_work import estimate_event_work_tokens

_HEADER_BYTES = 4096
_TAIL_MAX_LINES = 500
_TAIL_MAX_BYTES = 2 * 1024 * 1024
_MAX_LINE_BYTES = 512_000


def _file_stamp(st: os.stat_result) -> tuple[int, ...]:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _open_regular_file(path: Path) -> tuple[int, os.stat_result]:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise SessionViewError(f"cannot read transcript {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SessionViewError(f"transcript is not a regular file: {path}")
    except BaseException:
        os.close(fd)
        raise
    return fd, st


def _push_tail(
    tail: deque[tuple[int, bytes | None]],
    tail_bytes: int,
    line_no: int,
    raw: bytes,
) -> int:
    entry = raw if len(raw) <= _MAX_LINE_BYTES else None
    tail.append((line_no, entry))
    if entry is not None:
        tail_bytes += len(entry)
    while len(tail) > _TAIL_MAX_LINES or (
        tail_bytes > _TAIL_MAX_BYTES and len(tail) > 1
    ):
        _, dropped = tail.popleft()
        if dropped is not None:
            tail_bytes -= len(dropped)
    return tail_bytes


@dataclass(slots=True)
class _SeekState:
    digest: Any
    offset: int
    line_no: int
    through_line: int
    tail: deque[tuple[int, bytes | None]]
    tail_bytes: int


def _seek_file_cursor(
    fh: BinaryIO,
    size: int,
    cur: FileSessionCursor,
) -> _SeekState | None:
    digest = hashlib.sha256()
    tail: deque[tuple[int, bytes | None]] = deque()
    tail_bytes = 0
    if not (0 < cur.byte_offset <= size):
        return _SeekState(digest, 0, 0, 0, tail, 0)
    offset = 0
    line_no = 0
    while offset < cur.byte_offset:
        raw = fh.readline(size - offset)
        if not raw:
            return None
        if not raw.endswith(b"\n"):
            break
        line_no += 1
        offset += len(raw)
        digest.update(raw)
        tail_bytes = _push_tail(tail, tail_bytes, line_no, raw)
    if offset == cur.byte_offset and digest.hexdigest() == cur.prefix_sha256:
        return _SeekState(digest, offset, line_no, line_no, tail, tail_bytes)
    fh.seek(0)
    return _SeekState(hashlib.sha256(), 0, 0, 0, deque(), 0)


def _decode_tail_trace_events(
    tail: Sequence[tuple[int, bytes | None]],
    *,
    path: Path,
) -> tuple[tuple[int, SessionEvent], ...]:
    pending_agy: deque[str] = deque()
    rows: list[tuple[int, SessionEvent]] = []
    for line_no, raw in tail:
        if raw is None:
            pending_agy.clear()
            continue
        decoded = decode_transcript_line(
            raw, line=line_no, pending_agy_calls=pending_agy, path=path
        )
        for ev in filter_session_events(decoded, "trace"):
            if render_session_view((ev,), view="trace"):
                rows.append((line_no, ev))
    return tuple(rows)


def _decode_file_events(
    scan: bytes,
    *,
    path: Path,
    through_line: int,
) -> tuple[tuple[str, ...], list[tuple[int, str, str | None]], int]:
    if not scan:
        return (), [], 0
    scan_lines = tuple(scan.decode("utf-8", errors="replace").split("\n")[:-1])
    decoded = decode_transcript_bytes(scan, path=path)
    rows: list[tuple[int, str, str | None]] = []
    for ev in filter_session_events(decoded, "trace"):
        if ev.line is None or ev.line < 1 or ev.line > len(scan_lines):
            continue
        text = render_session_view((ev,), view="trace")
        if not text:
            continue
        as_of = extract_iso_date(ev.ts) or extract_record_iso_date(
            scan_lines[ev.line - 1]
        )
        rows.append((ev.line, text, as_of))
    if not any(line_no > through_line for line_no, _, _ in rows):
        return scan_lines, rows, 0
    unread_work = sum(
        estimate_event_work_tokens(ev)
        for ev in decoded
        if ev.line is not None and ev.line > through_line and ev.kind != "control"
    )
    return scan_lines, rows, unread_work


@dataclass(frozen=True, slots=True)
class FileSessionTarget:
    """Canonical address and stream reader for a standalone local transcript file."""

    path: str
    kind: ClassVar[Literal["file"]] = "file"
    stream_authoritative: ClassVar[bool] = False

    def __post_init__(self) -> None:
        clean = os.path.normpath(
            os.path.abspath(os.path.expanduser(_clean_nonempty(self.path, "path")))
        )
        object.__setattr__(self, "path", clean)

    @classmethod
    def from_input(cls, path: Path | str) -> FileSessionTarget:
        expanded = os.path.expanduser(_clean_nonempty(os.fspath(path), "path"))
        return cls(path=os.path.realpath(expanded))

    @property
    def canonical_key(self) -> str:
        return self.path

    @property
    def origin(self) -> str:
        return self.path

    @property
    def local_dir(self) -> Path | None:
        return Path(self.path).parent

    def initial_cursor(self) -> FileSessionCursor:
        return FileSessionCursor()

    def check(self) -> SessionTargetStatus:
        try:
            st = os.lstat(self.path)
        except FileNotFoundError:
            return "missing"
        except OSError:
            return "unreadable"
        if not stat.S_ISREG(st.st_mode) or not os.access(self.path, os.R_OK):
            return "unreadable"
        return "live"

    def is_quiet(self, quiet_stamp: Sequence[int]) -> bool:
        if not quiet_stamp:
            return False
        try:
            return tuple(quiet_stamp) == _file_stamp(os.lstat(self.path))
        except OSError:
            return False

    def unread_work(
        self,
        cursor: SessionCursor,
    ) -> int | None:
        if not isinstance(cursor, FileSessionCursor):
            raise ConfigError("file session target requires a file cursor")
        offset = cursor.byte_offset
        if offset <= 0:
            return None
        path = Path(self.path)
        fd, st = _open_regular_file(path)
        try:
            with os.fdopen(fd, "rb") as fh:
                if st.st_size < offset:
                    return None
                stamp = _file_stamp(st)
                fh.seek(offset - 1)
                raw = fh.read(st.st_size - (offset - 1))
                if (
                    len(raw) != st.st_size - (offset - 1)
                    or _file_stamp(os.fstat(fd)) != stamp
                ):
                    return None
        except OSError as exc:
            raise SessionViewError(f"cannot read transcript {path}: {exc}") from exc
        if not raw.startswith(b"\n"):
            return None
        tail = raw[1:]
        complete_tail = tail[: tail.rfind(b"\n") + 1]
        if not complete_tail:
            return 0
        _, _, unread_work = _decode_file_events(
            complete_tail, path=path, through_line=0
        )
        return unread_work

    def read(
        self,
        *,
        cursor: SessionCursor | None = None,
    ) -> SessionStreamBatch | None:
        if cursor is not None and not isinstance(cursor, FileSessionCursor):
            raise ConfigError("file session target requires a file cursor")
        cur = cursor if cursor is not None else FileSessionCursor()
        path = Path(self.path)
        fd, st = _open_regular_file(path)
        try:
            with os.fdopen(fd, "rb") as fh:
                stamp = _file_stamp(st)
                raw_full = fh.read(st.st_size)
                if len(raw_full) != st.st_size or _file_stamp(os.fstat(fd)) != stamp:
                    return None
        except OSError as exc:
            raise SessionViewError(f"cannot read transcript {path}: {exc}") from exc

        source_id = header_hash8_bytes(raw_full)
        complete = raw_full[: raw_full.rfind(b"\n") + 1]
        has_pending = len(complete) != len(raw_full)

        digest = hashlib.sha256()
        cursors: list[FileSessionCursor] = []
        through_line = 0
        scan_pos = 0
        while scan_pos < len(complete):
            next_pos = complete.index(b"\n", scan_pos) + 1
            digest.update(memoryview(complete)[scan_pos:next_pos])
            scan_pos = next_pos
            hex_digest = digest.hexdigest()
            cursors.append(
                FileSessionCursor(byte_offset=scan_pos, prefix_sha256=hex_digest)
            )
            if (
                cur.byte_offset > 0
                and scan_pos == cur.byte_offset
                and hex_digest == cur.prefix_sha256
            ):
                through_line = len(cursors)

        raw_lines, rows, unread_work = _decode_file_events(
            complete, path=path, through_line=through_line
        )
        events = tuple(
            SessionStreamEvent(
                seq=line_no,
                text=text,
                as_of=as_of,
                cursor_after=cursors[line_no - 1],
            )
            for line_no, text, as_of in rows
        )
        return SessionStreamBatch(
            target=self,
            events=events,
            through_seq=through_line,
            unread_work_tokens=unread_work,
            has_pending=has_pending,
            end_cursor=cursors[-1] if cursors else FileSessionCursor(),
            quiet_stamp=stamp,
            source_id=source_id,
            source_lines=dict(enumerate(raw_lines, start=1)),
        )

    def read_delta(
        self,
        *,
        cursor: SessionCursor | None = None,
        max_work_tokens: int | None = None,
    ) -> SessionDelta | None:
        if cursor is not None and not isinstance(cursor, FileSessionCursor):
            raise ConfigError("file session target requires a file cursor")
        limit = _validate_max_work_tokens(max_work_tokens)
        cur = cursor if cursor is not None else FileSessionCursor()
        path = Path(self.path)
        fd, st = _open_regular_file(path)
        try:
            with os.fdopen(fd, "rb") as fh:
                stamp = _file_stamp(st)
                source_id = header_hash8_bytes(fh.read(min(st.st_size, _HEADER_BYTES)))
                fh.seek(0)
                seek = _seek_file_cursor(fh, st.st_size, cur)
                if seek is None:
                    return None
                digest = seek.digest
                offset = seek.offset
                line_no = seek.line_no
                through_line = seek.through_line
                tail = seek.tail
                tail_bytes = seek.tail_bytes
                unread_work = 0
                tail_state = StreamTail.COMPLETE
                pending_agy: deque[str] = deque()
                while offset < st.st_size:
                    raw = fh.readline(st.st_size - offset)
                    if not raw:
                        return None
                    if not raw.endswith(b"\n"):
                        tail_state = StreamTail.INCOMPLETE
                        break
                    line_no += 1
                    offset += len(raw)
                    digest.update(raw)
                    tail_bytes = _push_tail(tail, tail_bytes, line_no, raw)
                    decoded_line = decode_transcript_line(
                        raw, line=line_no, pending_agy_calls=pending_agy, path=path
                    )
                    unread_work += sum(
                        estimate_event_work_tokens(ev) for ev in decoded_line
                    )
                    if limit is not None and unread_work >= limit:
                        if offset < st.st_size:
                            tail_state = (
                                StreamTail.MORE
                                if fh.readline(st.st_size - offset).endswith(b"\n")
                                else StreamTail.INCOMPLETE
                            )
                        break
                if _file_stamp(os.fstat(fd)) != stamp:
                    return None
        except OSError as exc:
            raise SessionViewError(f"cannot read transcript {path}: {exc}") from exc

        end_cursor = (
            FileSessionCursor(byte_offset=offset, prefix_sha256=digest.hexdigest())
            if offset > 0
            else FileSessionCursor()
        )
        return SessionDelta(
            target=self,
            events=_decode_tail_trace_events(tail, path=path),
            through_seq=through_line,
            end_seq=line_no,
            end_cursor=end_cursor,
            unread_work_tokens=unread_work,
            tail=tail_state,
            source_id=source_id,
            last_activity_at=st.st_mtime,
        )

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "file", "path": self.path}


def find_transcript_candidates(
    transcript_roots: Sequence[Path],
    *,
    file_hash8: str | None = None,
    filename_contains: str | None = None,
) -> list[Path]:
    """Scan non-symlink transcript files under `transcript_roots` matching hash or name."""
    seen: set[str] = set()
    matches: list[Path] = []
    for root in transcript_roots:
        expanded = root.expanduser()
        if not expanded.is_dir():
            continue
        for dirpath, _dirnames, filenames in os.walk(expanded):
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                if fpath.is_symlink():
                    continue
                real = os.path.realpath(fpath)
                if real in seen:
                    continue
                seen.add(real)
                if file_hash8 is not None:
                    try:
                        if file_header_hash8(fpath) == file_hash8:
                            matches.append(fpath)
                    except OSError:
                        continue
                elif filename_contains is not None and filename_contains in fname:
                    matches.append(fpath)
    return matches


def _resolve_file_source_excerpt(
    file_hash8: str,
    line_start: int,
    line_end: int,
    *,
    transcript_roots: Sequence[Path] = (),
) -> ResolvedSessionExcerpt:
    candidates = find_transcript_candidates(transcript_roots, file_hash8=file_hash8)
    if not candidates:
        return ResolvedSessionExcerpt(found=False, reason="source_not_found")
    excerpts = [
        (cand, sliced, full_excerpt_sha256(sliced))
        for cand in candidates
        if (sliced := slice_regular_file_lines(cand, line_start, line_end)) is not None
    ]
    if not excerpts:
        return ResolvedSessionExcerpt(found=False, reason="line_range_out_of_bounds")
    if len({sha for _, _, sha in excerpts}) > 1:
        return ResolvedSessionExcerpt(found=False, reason="ambiguous_source")
    cand, sliced, _ = excerpts[0]
    return ResolvedSessionExcerpt(found=True, excerpt=sliced, resolved_path=str(cand))
