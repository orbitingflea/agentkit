"""Standalone local transcript file target and immutable snapshot batch."""

from __future__ import annotations

import os
import stat
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, ClassVar, Literal

from agentkit.agent._errors import ConfigError, SessionViewError
from agentkit.agent._session_stream_types import (
    DEFAULT_TAIL_MAX_ITEMS,
    FileSessionCursor,
    ResolvedSessionExcerpt,
    SessionStreamBatch,
    SessionStreamEvent,
    SessionStreamTail,
    _clean_nonempty,
    extract_iso_date,
    extract_record_iso_date,
)

if TYPE_CHECKING:
    from agentkit._source_hash import SourceRef, file_header_hash8
    from agentkit.agent._session_reader import read_answer
    from agentkit.agent._session_stream_types import SessionCursor, SessionTargetStatus
else:

    def file_header_hash8(*args: Any, **kwargs: Any) -> Any:
        from agentkit._source_hash import file_header_hash8 as _file_header_hash8

        return _file_header_hash8(*args, **kwargs)

    def read_answer(*args: Any, **kwargs: Any) -> Any:
        from agentkit.agent._session_reader import read_answer as _read_answer

        return _read_answer(*args, **kwargs)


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
                "open_calls": place.open_calls,
                **options,
            }
        )

    def read(
        self,
        *,
        cursor: SessionCursor | None = None,
        min_work: int = 0,
    ) -> SessionStreamBatch | None:
        """Return None when the file has changed, or has some new work below `min_work`."""
        if min_work > 1 and 0 < (self._ask("unread_work", cursor) or 0) < min_work:
            return None
        answer = self._ask("read", cursor)
        if answer is None:
            return None
        from agentkit.agent._session_reader import decode_event
        from agentkit.agent._view_render import render_trace_event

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
                        event=event,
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
        from agentkit.agent._session_reader import decode_events
        from agentkit.agent._view_types import check_positive_int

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
        end_cursor = replace(
            _make_cursor(answer["end"], inode), open_calls=tuple(answer["open_calls"])
        )
        return SessionStreamTail(
            target=self,
            events=decode_events(answer),
            end_cursor=end_cursor,
            continued=answer["continued"],
            start_seq=answer["start"],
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


def _is_entry(path: str | Path, *, is_dir: bool) -> bool:
    try:
        mode = os.lstat(path).st_mode
    except OSError:
        return False
    return stat.S_ISDIR(mode) if is_dir else not stat.S_ISLNK(mode)


def _expand_transcript_root(root: Path) -> list[Path]:
    """Return the paths that a root names, which follow no link from the first `*` on."""
    expanded = root.expanduser()
    parts = expanded.parts
    if "*" not in parts:
        return [expanded]
    first = parts.index("*")
    found = [os.fspath(Path(*parts[:first])) if first else ""]
    for idx in range(first, len(parts)):
        part = parts[idx]
        candidates: list[str] = []
        for path in found:
            if part != "*":
                candidates.append(os.path.join(path, part))
                continue
            with suppress(OSError):
                candidates.extend(
                    os.path.join(path, name) for name in sorted(os.listdir(path or "."))
                )
        is_dir = idx < len(parts) - 1
        found = [path for path in candidates if _is_entry(path, is_dir=is_dir)]
    return [Path(path) for path in found]


def iter_transcript_paths(transcript_roots: Sequence[Path]) -> Iterator[Path]:
    for root in transcript_roots:
        for entry in _expand_transcript_root(root):
            try:
                st = os.stat(entry)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                if not os.path.islink(entry):
                    yield entry
                continue
            if not stat.S_ISDIR(st.st_mode):
                continue
            for dirpath, dirnames, filenames in os.walk(entry):
                dirnames.sort()
                for fname in sorted(filenames):
                    fpath = Path(dirpath) / fname
                    if not os.path.islink(fpath):
                        yield fpath


def find_transcript_candidates(
    transcript_roots: Sequence[Path],
    file_hash8: str,
) -> list[Path]:
    """Scan non-symlink transcript files under `transcript_roots` matching hash."""
    seen: set[str] = set()
    matches: list[Path] = []
    for fpath in iter_transcript_paths(transcript_roots):
        try:
            if file_header_hash8(fpath) != file_hash8:
                continue
        except OSError:
            continue
        real = os.path.realpath(fpath)
        if real in seen:
            continue
        seen.add(real)
        matches.append(fpath)
    return matches


def _load_archived_session_bytes(
    session_id: str,
) -> tuple[str, bytes] | None:
    from agentkit.agent._view_archive import resolve_archived_for_session_id
    from agentkit.agent._view_archive_config import resolve_archive_config

    try:
        cfg = resolve_archive_config()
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
    label: str, data: bytes | None, ref: SourceRef
) -> tuple[bool, tuple[str, str, str] | None]:
    from agentkit._source_hash import (
        full_excerpt_sha256,
        header_hash8_bytes,
        slice_source_lines,
    )

    if data is None or header_hash8_bytes(data) != ref.file_hash8:
        return False, None
    sliced = slice_source_lines(data, ref)
    if sliced is None:
        return True, None
    return True, (label, sliced, full_excerpt_sha256(sliced))


def _resolve_file_source_excerpt(
    ref: SourceRef, transcript_roots: Sequence[Path] = ()
) -> ResolvedSessionExcerpt:
    assert ref.file_hash8 is not None
    candidates = find_transcript_candidates(transcript_roots, ref.file_hash8)
    matched = False
    excerpts: list[tuple[str, str, str]] = []
    if candidates:
        from agentkit._source_hash import read_regular_file_bytes

        for cand in candidates:
            is_match, excerpt = _slice_matching_bytes(
                str(cand), read_regular_file_bytes(cand), ref
            )
            matched = matched or is_match
            if excerpt is not None:
                excerpts.append(excerpt)
    elif ref.session_id and (archived := _load_archived_session_bytes(ref.session_id)):
        matched, excerpt = _slice_matching_bytes(*archived, ref)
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
