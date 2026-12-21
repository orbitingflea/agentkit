"""Standalone local transcript file target and immutable snapshot batch."""

from __future__ import annotations

import hashlib
import os
import stat
from collections import deque
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, ClassVar, Literal

from agentkit._source_hash import (
    file_header_hash8,
    full_excerpt_sha256,
    header_hash8_bytes,
    read_regular_file_bytes,
    slice_bytes_lines,
)
from agentkit._stream_limits import (
    DEFAULT_MAX_LINE_BYTES,
    DEFAULT_TAIL_MAX_BYTES,
    DEFAULT_TAIL_MAX_ITEMS,
    STREAM_CHUNK_BYTES,
)
from agentkit.agent._errors import ConfigError, SessionViewError
from agentkit.agent._session_stream_types import (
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
from agentkit.agent._view import _read_regular_file_bytes
from agentkit.agent._view_archive import (
    resolve_archive_config,
    resolve_archived_for_session_id,
)
from agentkit.agent._view_decode import (
    decode_json_line,
    decode_transcript_bytes,
    filter_session_events,
)
from agentkit.agent._view_render import render_session_view
from agentkit.agent._view_types import SessionEvent, check_positive_int
from agentkit.agent._view_work import estimate_event_work_tokens


def _file_stamp(st: os.stat_result) -> tuple[int, ...]:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@contextmanager
def _open_regular_file(path: Path) -> Generator[tuple[BinaryIO, os.stat_result]]:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise SessionViewError(f"transcript is not a regular file: {path}")
            yield fh, st
    except OSError as exc:
        raise SessionViewError(f"cannot read transcript {path}: {exc}") from exc


def _read_complete_line(
    fh: BinaryIO, remaining: int, digest: Any
) -> tuple[bytes | None, int, Any, bool]:
    raw_line = fh.readline(min(remaining, DEFAULT_MAX_LINE_BYTES + 1))
    if not raw_line:
        return None, 0, digest, False
    consumed = len(raw_line)
    if raw_line.endswith(b"\n"):
        digest.update(raw_line)
        return raw_line[:-1], consumed, digest, False
    if consumed <= DEFAULT_MAX_LINE_BYTES:
        return None, 0, digest, True
    oversized = digest.copy()
    oversized.update(raw_line)
    left = remaining - consumed
    while left > 0 and (part := fh.readline(min(left, STREAM_CHUNK_BYTES))):
        left -= len(part)
        consumed += len(part)
        oversized.update(part)
        if part.endswith(b"\n"):
            return None, consumed, oversized, False
    return None, 0, digest, True


def _verify_file_prefix(
    fh: BinaryIO, byte_offset: int, expected_sha256: str, path: Path
) -> tuple[Any, int, deque[str]] | None:
    digest = hashlib.sha256()
    remaining = byte_offset
    lines = 0
    pending_agy_calls: deque[str] = deque()
    while remaining > 0:
        line_body, consumed, digest, is_pending = _read_complete_line(
            fh, remaining, digest
        )
        if is_pending or consumed == 0:
            return None
        remaining -= consumed
        lines += 1
        if line_body is None:
            pending_agy_calls.clear()
        elif line_body:
            decode_json_line(
                line_body,
                line=lines,
                pending_agy_calls=pending_agy_calls,
                path=path,
            )
    if digest.hexdigest() != expected_sha256:
        return None
    return digest, lines, pending_agy_calls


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
        with _open_regular_file(path) as (fh, st):
            if st.st_size < offset:
                return None
            stamp = _file_stamp(st)
            fh.seek(offset - 1)
            raw = fh.read(st.st_size - (offset - 1))
            if (
                len(raw) != st.st_size - (offset - 1)
                or _file_stamp(os.fstat(fh.fileno())) != stamp
            ):
                return None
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
        with _open_regular_file(path) as (fh, st):
            stamp = _file_stamp(st)
            raw_full = fh.read(st.st_size)
            if (
                len(raw_full) != st.st_size
                or _file_stamp(os.fstat(fh.fileno())) != stamp
            ):
                return None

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
        work_limit: int | None = None,
        max_items: int = DEFAULT_TAIL_MAX_ITEMS,
    ) -> SessionStreamTail:
        if cursor is not None and not isinstance(cursor, FileSessionCursor):
            raise ConfigError("file session target requires a file cursor")
        if work_limit is not None:
            check_positive_int(work_limit, "work_limit")
        check_positive_int(max_items, "max_items")

        path = Path(self.path)
        with _open_regular_file(path) as (fh, st):
            start_stamp = _file_stamp(st)
            continued = False
            end_offset = 0
            line_no = 0
            digest = hashlib.sha256()
            pending_agy_calls: deque[str] = deque()
            if (
                cursor is not None
                and cursor.byte_offset > 0
                and cursor.prefix_sha256
                and st.st_size >= cursor.byte_offset
            ):
                verified = _verify_file_prefix(
                    fh, cursor.byte_offset, cursor.prefix_sha256, path
                )
                if verified is not None:
                    continued = True
                    end_offset = cursor.byte_offset
                    digest, line_no, pending_agy_calls = verified
                else:
                    fh.seek(0)

            remaining = st.st_size - end_offset
            tail_events: deque[tuple[SessionEvent, int]] = deque()
            tail_bytes = 0
            work_tokens = 0
            has_pending = False

            while remaining > 0 and (work_limit is None or work_tokens < work_limit):
                line_body, consumed, digest, is_pending = _read_complete_line(
                    fh, remaining, digest
                )
                if is_pending:
                    has_pending = True
                    break
                if consumed == 0:
                    break
                remaining -= consumed
                end_offset += consumed
                line_no += 1
                if line_body is None:
                    pending_agy_calls.clear()
                    continue
                if not line_body:
                    continue
                decoded, _ = decode_json_line(
                    line_body,
                    line=line_no,
                    pending_agy_calls=pending_agy_calls,
                    path=path,
                )
                work_tokens += sum(map(estimate_event_work_tokens, decoded))
                trace_evs = filter_session_events(decoded, "trace")
                if trace_evs:
                    weight = max(1, consumed // len(trace_evs))
                    for ev in trace_evs:
                        tail_events.append((ev, weight))
                        tail_bytes += weight
                        while len(tail_events) > max_items or (
                            len(tail_events) > 1 and tail_bytes > DEFAULT_TAIL_MAX_BYTES
                        ):
                            _, dropped = tail_events.popleft()
                            tail_bytes -= dropped

            end_st = os.fstat(fh.fileno())

        has_more = not has_pending and end_offset < end_st.st_size
        end_cursor = FileSessionCursor(
            byte_offset=end_offset,
            prefix_sha256=digest.hexdigest() if end_offset > 0 else "",
        )
        return SessionStreamTail(
            target=self,
            events=tuple(ev for ev, _ in tail_events),
            end_cursor=end_cursor,
            continued=continued,
            has_pending=has_pending,
            has_more=has_more,
            work_tokens=work_tokens,
            quiet_stamp=(
                start_stamp
                if not has_pending
                and not has_more
                and _file_stamp(end_st) == start_stamp
                else ()
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "file", "path": self.path}


DEFAULT_TRANSCRIPT_ROOTS: tuple[str, ...] = (
    "~/.claude/projects",
    "~/.codex/sessions",
    "~/.gemini/antigravity-cli/brain/*/.system_generated/logs/transcript_full.jsonl",
    "~/.agent-containers/*/claude/projects",
    "~/.agent-containers/*/codex/sessions",
    "~/.agent-containers/*/gemini/antigravity-cli/brain/*/.system_generated/logs/transcript_full.jsonl",
)


def default_transcript_roots() -> tuple[Path, ...]:
    """Return expanded default transcript root paths."""
    return tuple(Path(p).expanduser() for p in DEFAULT_TRANSCRIPT_ROOTS)


def _expand_transcript_root(root: Path) -> list[Path]:
    expanded = root.expanduser()
    parts = expanded.parts
    if "*" not in parts:
        return [expanded]
    star_idx = parts.index("*")
    current = [Path(*parts[:star_idx])]
    last_idx = len(parts) - 1
    for idx in range(star_idx, len(parts)):
        part = parts[idx]
        need_dir = idx < last_idx
        next_paths: list[Path] = []
        for path in current:
            if part == "*":
                try:
                    entries = sorted(os.scandir(path), key=lambda e: e.name)
                except OSError:
                    continue
                for entry in entries:
                    if entry.is_symlink():
                        continue
                    if need_dir and not entry.is_dir(follow_symlinks=False):
                        continue
                    next_paths.append(Path(entry.path))
            else:
                cand = path / part
                try:
                    st = os.lstat(cand)
                except OSError:
                    continue
                if stat.S_ISLNK(st.st_mode):
                    continue
                if need_dir and not stat.S_ISDIR(st.st_mode):
                    continue
                next_paths.append(cand)
        current = next_paths
    return current


def _iter_raw_transcript_paths(transcript_roots: Sequence[Path]) -> Iterator[Path]:
    for root in transcript_roots:
        for entry in _expand_transcript_root(root):
            try:
                st = os.stat(entry)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                if not entry.is_symlink():
                    yield entry
            elif stat.S_ISDIR(st.st_mode):
                for dirpath, dirnames, filenames in os.walk(entry):
                    dirnames.sort()
                    for fname in sorted(filenames):
                        fpath = Path(dirpath) / fname
                        if not fpath.is_symlink():
                            yield fpath


def _iter_transcript_paths(transcript_roots: Sequence[Path]) -> Iterator[Path]:
    seen: set[str] = set()
    for fpath in _iter_raw_transcript_paths(transcript_roots):
        real = os.path.realpath(fpath)
        if real not in seen:
            seen.add(real)
            yield fpath


def find_transcript_candidates(
    transcript_roots: Sequence[Path],
    *,
    file_hash8: str | None = None,
    filename_contains: str | None = None,
) -> list[Path]:
    """Scan non-symlink transcript files under `transcript_roots` matching hash or name."""
    matches: list[Path] = []
    for fpath in _iter_transcript_paths(transcript_roots):
        if file_hash8 is not None:
            try:
                if file_header_hash8(fpath) == file_hash8:
                    matches.append(fpath)
            except OSError:
                continue
        elif filename_contains is not None and filename_contains in fpath.name:
            matches.append(fpath)
    return matches


def _load_archived_session_bytes(
    session_id: str,
    *,
    archive_dir: Path | str | None = None,
    archive_index: Path | str | None = None,
) -> tuple[str, bytes] | None:
    try:
        cfg = resolve_archive_config(
            archive_dir=archive_dir, archive_index=archive_index
        )
        match = (
            resolve_archived_for_session_id(session_id, cfg) if cfg.enabled else None
        )
        if match is None:
            return None
        data = match.read() if match.read else _read_regular_file_bytes(match.path)
    except (ConfigError, SessionViewError):
        return None
    return f"archive:{match.path}", data


def _slice_matching_bytes(
    label: str,
    data: bytes | None,
    file_hash8: str,
    line_start: int,
    line_end: int,
) -> tuple[bool, tuple[str, str, str] | None]:
    if data is None or header_hash8_bytes(data) != file_hash8:
        return False, None
    sliced = slice_bytes_lines(data, line_start, line_end)
    if sliced is None:
        return True, None
    return True, (label, sliced, full_excerpt_sha256(sliced))


def _resolve_file_source_excerpt(
    file_hash8: str,
    line_start: int,
    line_end: int,
    *,
    session_id: str | None = None,
    transcript_roots: Sequence[Path] = (),
    archive_dir: Path | str | None = None,
    archive_index: Path | str | None = None,
) -> ResolvedSessionExcerpt:
    candidates = find_transcript_candidates(transcript_roots, file_hash8=file_hash8)
    matched = False
    excerpts: list[tuple[str, str, str]] = []
    if candidates:
        for cand in candidates:
            is_match, excerpt = _slice_matching_bytes(
                str(cand),
                read_regular_file_bytes(cand),
                file_hash8,
                line_start,
                line_end,
            )
            matched = matched or is_match
            if excerpt is not None:
                excerpts.append(excerpt)
    elif session_id and (
        archived := _load_archived_session_bytes(
            session_id,
            archive_dir=archive_dir,
            archive_index=archive_index,
        )
    ):
        matched, excerpt = _slice_matching_bytes(
            archived[0], archived[1], file_hash8, line_start, line_end
        )
        if excerpt is not None:
            excerpts.append(excerpt)

    if not matched:
        return ResolvedSessionExcerpt(found=False, reason="source_not_found")
    if not excerpts:
        return ResolvedSessionExcerpt(found=False, reason="line_range_out_of_bounds")
    if len({sha for _, _, sha in excerpts}) > 1:
        return ResolvedSessionExcerpt(found=False, reason="ambiguous_source")
    label, sliced, _ = excerpts[0]
    return ResolvedSessionExcerpt(found=True, excerpt=sliced, resolved_path=label)
