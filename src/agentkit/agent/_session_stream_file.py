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
    DEFAULT_MAX_LINE_BYTES,
    DEFAULT_TAIL_MAX_BYTES,
    DEFAULT_TAIL_MAX_ITEMS,
    FileSessionCursor,
    ResolvedSessionExcerpt,
    SessionCursor,
    SessionStreamBatch,
    SessionStreamEvent,
    SessionStreamTail,
    SessionTargetStatus,
    _clean_nonempty,
    extract_iso_date,
    extract_record_iso_date,
)
from agentkit.agent._view_decode import (
    decode_jsonl_line,
    decode_transcript_bytes,
    filter_session_events,
)
from agentkit.agent._view_render import render_session_view
from agentkit.agent._view_types import SessionEvent, check_positive_int
from agentkit.agent._view_work import estimate_event_work_tokens

_CHUNK_BYTES = 64 * 1024


def _verify_file_prefix(
    fh: BinaryIO,
    cursor: FileSessionCursor | None,
    snapshot_size: int,
) -> tuple[bool, int, int, Any]:
    digest = hashlib.sha256()
    if cursor is None:
        return False, 0, 0, digest
    if cursor.byte_offset == 0:
        return cursor.prefix_sha256 == "", 0, 0, digest
    if snapshot_size < cursor.byte_offset:
        return False, 0, 0, digest
    remaining = cursor.byte_offset
    last_byte = b""
    prefix_lines = 0
    while remaining > 0:
        chunk = fh.read(min(_CHUNK_BYTES, remaining))
        if not chunk:
            break
        digest.update(chunk)
        prefix_lines += chunk.count(b"\n")
        last_byte = chunk[-1:]
        remaining -= len(chunk)
    if (
        remaining == 0
        and last_byte == b"\n"
        and digest.hexdigest() == cursor.prefix_sha256
    ):
        return True, cursor.byte_offset, prefix_lines, digest
    fh.seek(0)
    return False, 0, 0, hashlib.sha256()


def _file_stamp(st: os.stat_result) -> tuple[int, ...]:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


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
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as fh:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise SessionViewError(f"transcript is not a regular file: {path}")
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
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as fh:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise SessionViewError(f"transcript is not a regular file: {path}")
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

    def read_tail(
        self,
        *,
        cursor: SessionCursor | None = None,
        max_items: int = DEFAULT_TAIL_MAX_ITEMS,
        max_work_tokens: int | None = None,
    ) -> SessionStreamTail:
        """Stream finalized trace events forward from `cursor` within bounded memory."""
        if cursor is not None and not isinstance(cursor, FileSessionCursor):
            raise ConfigError("file session target requires a file cursor")
        check_positive_int(max_items, "max_items")
        if max_work_tokens is not None:
            check_positive_int(max_work_tokens, "max_work_tokens")
        path = Path(self.path)
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as exc:
            raise SessionViewError(f"cannot read transcript {path}: {exc}") from exc
        try:
            with os.fdopen(fd, "rb") as fh:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise SessionViewError(f"transcript is not a regular file: {path}")
                snapshot_size = st.st_size
                updated_at = st.st_mtime
                continued, end_offset, line_no, digest = _verify_file_prefix(
                    fh, cursor, snapshot_size
                )
                remaining = snapshot_size - end_offset
                tail: deque[tuple[int, SessionEvent]] = deque()
                tail_bytes = 0
                work_tokens = 0
                pending_agy_calls: deque[str] = deque()
                has_pending = False
                stopped_early = False

                while remaining > 0:
                    raw = fh.readline(min(DEFAULT_MAX_LINE_BYTES + 1, remaining))
                    if not raw:
                        break
                    remaining -= len(raw)
                    if raw.endswith(b"\n"):
                        digest.update(raw)
                        end_offset += len(raw)
                        line_no += 1
                        decoded, _ = decode_jsonl_line(
                            raw[:-1],
                            line=line_no,
                            pending_agy_calls=pending_agy_calls,
                            path=path,
                        )
                        work_tokens += sum(
                            estimate_event_work_tokens(ev)
                            for ev in decoded
                            if ev.kind != "control"
                        )
                        if trace_evs := filter_session_events(decoded, "trace"):
                            share = len(raw) // len(trace_evs)
                            last_idx = len(trace_evs) - 1
                            for idx, ev in enumerate(trace_evs):
                                ev_bytes = (
                                    len(raw) - share * last_idx
                                    if idx == last_idx
                                    else share
                                )
                                tail.append((ev_bytes, ev))
                                tail_bytes += ev_bytes
                                while len(tail) > max_items or (
                                    len(tail) > 1
                                    and tail_bytes > DEFAULT_TAIL_MAX_BYTES
                                ):
                                    tail_bytes -= tail.popleft()[0]
                        if (
                            max_work_tokens is not None
                            and work_tokens >= max_work_tokens
                        ):
                            stopped_early = True
                            break
                    elif remaining == 0:
                        has_pending = True
                        break
                    else:
                        pending_digest = digest.copy()
                        pending_digest.update(raw)
                        oversized_len = len(raw)
                        completed = False
                        while remaining > 0:
                            part = fh.readline(min(_CHUNK_BYTES, remaining))
                            if not part:
                                break
                            remaining -= len(part)
                            pending_digest.update(part)
                            oversized_len += len(part)
                            if part.endswith(b"\n"):
                                digest = pending_digest
                                end_offset += oversized_len
                                line_no += 1
                                pending_agy_calls.clear()
                                completed = True
                                break
                        if not completed:
                            has_pending = True
                            break

                current_size = os.fstat(fd).st_size
        except SessionViewError:
            raise
        except OSError as exc:
            raise SessionViewError(f"cannot read transcript {path}: {exc}") from exc

        has_more = (
            end_offset < current_size
            if stopped_early
            else (not has_pending and current_size > snapshot_size)
        )
        end_cursor = (
            FileSessionCursor(byte_offset=end_offset, prefix_sha256=digest.hexdigest())
            if end_offset > 0
            else FileSessionCursor()
        )
        return SessionStreamTail(
            target=self,
            events=tuple(ev for _, ev in tail),
            end_cursor=end_cursor,
            work_tokens=work_tokens,
            has_pending=has_pending,
            has_more=has_more,
            continued=continued,
            updated_at=updated_at,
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
