"""Standalone local transcript file target and immutable snapshot batch."""

from __future__ import annotations

import os
import stat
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
from agentkit._stream_limits import DEFAULT_TAIL_MAX_ITEMS
from agentkit.agent._errors import ConfigError, SessionViewError
from agentkit.agent._session_reader import decode_event, decode_events, read_answer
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
from agentkit.agent._view_archive import (
    resolve_archive_config,
    resolve_archived_for_session_id,
)
from agentkit.agent._view_render import render_trace_event
from agentkit.agent._view_types import check_positive_int


def _file_stamp(st: os.stat_result) -> tuple[int, ...]:
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@contextmanager
def open_transcript_file(path: Path) -> Generator[tuple[BinaryIO, os.stat_result]]:
    fd = -1
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise SessionViewError(f"transcript is not a regular file: {path}")
        with open(fd, "rb", closefd=False) as fh:
            yield fh, st
    except OSError as exc:
        raise SessionViewError(f"cannot read transcript {path}: {exc}") from exc
    finally:
        if fd >= 0:
            os.close(fd)


def _make_cursor(place: Sequence[Any], inode: int) -> FileSessionCursor:
    offset, digest = place
    return FileSessionCursor(byte_offset=offset, prefix_sha256=digest, inode=inode)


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

    def _ask(self, op: str, cursor: SessionCursor | None, **options: Any) -> Any:
        if cursor is not None and not isinstance(cursor, FileSessionCursor):
            raise ConfigError("file session target requires a file cursor")
        place = cursor if cursor is not None else FileSessionCursor()
        return read_answer(
            {
                "op": op,
                "path": self.path,
                "byte_offset": place.byte_offset,
                "prefix_sha256": place.prefix_sha256,
                "inode": place.inode,
                **options,
            }
        )

    def unread_work(
        self,
        cursor: SessionCursor,
    ) -> int | None:
        return self._ask("unread_work", cursor)

    def read(
        self,
        *,
        cursor: SessionCursor | None = None,
    ) -> SessionStreamBatch | None:
        answer = self._ask("read", cursor)
        if answer is None:
            return None
        lines = answer["source"].split("\n")[:-1]
        inode = answer["stamp"][1]
        events: list[SessionStreamEvent] = []
        for fields, place in zip(answer["events"], answer["cursors"], strict=True):
            cursor_after = _make_cursor(place, inode)
            for event in map(decode_event, fields):
                assert event.line is not None
                events.append(
                    SessionStreamEvent(
                        seq=event.line,
                        text=render_trace_event(event),
                        as_of=extract_iso_date(event.ts)
                        or extract_record_iso_date(lines[event.line - 1]),
                        cursor_after=cursor_after,
                    )
                )
        return SessionStreamBatch(
            target=self,
            events=tuple(events),
            through_seq=answer["through_line"],
            unread_work_tokens=answer["unread_work"],
            has_pending=answer["has_pending"],
            end_cursor=(
                _make_cursor(answer["end"], inode) if lines else FileSessionCursor()
            ),
            quiet_stamp=tuple(answer["stamp"]),
            source_id=answer["source_id"],
            source_lines=dict(enumerate(lines, start=1)),
        )

    def read_tail(
        self,
        *,
        cursor: SessionCursor | None = None,
        work_limit: int | None = None,
        context_after: int | None = None,
        max_items: int = DEFAULT_TAIL_MAX_ITEMS,
    ) -> SessionStreamTail:
        if work_limit is not None:
            check_positive_int(work_limit, "work_limit")
        check_positive_int(max_items, "max_items")

        answer = self._ask(
            "tail",
            cursor,
            work_limit=work_limit,
            context_after=context_after,
            max_items=max_items,
        )
        _, inode, size, modified_ns, _ = answer["stamp"]
        end_cursor = _make_cursor(answer["end"], inode)
        return SessionStreamTail(
            target=self,
            events=decode_events(answer),
            end_cursor=end_cursor,
            continued=answer["continued"],
            end_seq=answer["lines"],
            file_size=size if work_limit is None else end_cursor.byte_offset,
            modified_at=modified_ns / 1e9,
            has_pending=answer["has_pending"],
            has_more=answer["has_more"],
            omitted=answer["omitted"],
            work_tokens=answer["work"],
            quiet_stamp=tuple(answer["stamp"]) if answer["is_quiet"] else (),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "file", "path": self.path}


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


def iter_transcript_paths(transcript_roots: Sequence[Path]) -> Iterator[Path]:
    for root in transcript_roots:
        for entry in _expand_transcript_root(root):
            try:
                st = os.stat(entry)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                if not entry.is_symlink():
                    yield entry
                continue
            if not stat.S_ISDIR(st.st_mode):
                continue
            for dirpath, dirnames, filenames in os.walk(entry):
                dirnames.sort()
                for fname in sorted(filenames):
                    fpath = Path(dirpath) / fname
                    if not fpath.is_symlink():
                        yield fpath


def find_transcript_candidates(
    transcript_roots: Sequence[Path],
    *,
    file_hash8: str | None = None,
    filename_contains: str | None = None,
) -> list[Path]:
    """Scan non-symlink transcript files under `transcript_roots` matching hash or name."""
    seen: set[str] = set()
    matches: list[Path] = []
    for fpath in iter_transcript_paths(transcript_roots):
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
        data = match.read() if match.read else match.path.read_bytes()
    except (ConfigError, SessionViewError, OSError):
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
