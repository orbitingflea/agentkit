"""Standalone local transcript file target and immutable snapshot batch."""

from __future__ import annotations

import glob
import hashlib
import os
import stat
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

from agentkit._source_hash import (
    file_header_hash8,
    full_excerpt_sha256,
    header_hash8_bytes,
    read_regular_file_bytes,
    slice_bytes_lines,
)
from agentkit.agent._errors import ConfigError, SessionViewError
from agentkit.agent._session_stream_types import (
    FileSessionCursor,
    ResolvedSessionExcerpt,
    SessionCursor,
    SessionStreamBatch,
    SessionStreamEvent,
    SessionTargetStatus,
    _clean_nonempty,
    extract_iso_date,
    extract_record_iso_date,
)
from agentkit.agent._view_archive import (
    ArchiveMatch,
    resolve_archive_config,
    resolve_archived_for_session_id,
)
from agentkit.agent._view_archive_config import UUID_RE, extract_path_query
from agentkit.agent._view_decode import decode_transcript_bytes, filter_session_events
from agentkit.agent._view_render import render_session_view
from agentkit.agent._view_work import estimate_event_work_tokens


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

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "file", "path": self.path}


def _glob_anchor(path: Path) -> Path:
    for idx, part in enumerate(path.parts):
        if glob.has_magic(part):
            return Path(*path.parts[:idx]) if idx else Path(".")
    return path


def _iter_transcript_paths(root: Path) -> Iterator[Path]:
    expanded = root.expanduser()
    raw = str(expanded)
    if glob.has_magic(raw) and not expanded.exists():
        real_anchor = Path(os.path.realpath(_glob_anchor(expanded)))
        targets = [
            cand
            for p in sorted(glob.iglob(raw))
            if Path(os.path.realpath(cand := Path(p))).is_relative_to(real_anchor)
        ]
    else:
        targets = [expanded]
    for target in targets:
        if target.is_file():
            yield target
        elif target.is_dir():
            for dirpath, _dirnames, filenames in os.walk(target):
                for fname in sorted(filenames):
                    yield Path(dirpath) / fname


def _matches_session_owner(path: Path, session_id: str | None) -> bool:
    if session_id is None or not UUID_RE.fullmatch(session_id):
        return True
    owner, _, _ = extract_path_query(path)
    return owner is not None and owner.lower() == session_id.lower()


def find_transcript_candidates(
    transcript_roots: Sequence[Path],
    *,
    file_hash8: str | None = None,
    filename_contains: str | None = None,
    session_id: str | None = None,
) -> list[Path]:
    """Scan non-symlink transcript files under `transcript_roots` matching hash or name."""
    seen: set[str] = set()
    matches: list[Path] = []
    for root in transcript_roots:
        for fpath in _iter_transcript_paths(root):
            if fpath.is_symlink() or not _matches_session_owner(fpath, session_id):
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
            elif filename_contains is not None and filename_contains in fpath.name:
                matches.append(fpath)
    return matches


def _read_archive_match_bytes(match: ArchiveMatch) -> bytes | None:
    if match.read is not None:
        return match.read()
    return read_regular_file_bytes(match.path)


def _resolve_excerpt_from_sources(
    sources: Iterable[tuple[str, bytes]],
    *,
    file_hash8: str,
    line_start: int,
    line_end: int,
) -> ResolvedSessionExcerpt:
    found_hash = False
    excerpts: list[tuple[str, str, str]] = []
    for label, raw in sources:
        if header_hash8_bytes(raw) != file_hash8:
            continue
        found_hash = True
        if (sliced := slice_bytes_lines(raw, line_start, line_end)) is not None:
            excerpts.append((label, sliced, full_excerpt_sha256(sliced)))
    if not found_hash:
        return ResolvedSessionExcerpt(found=False, reason="source_not_found")
    if not excerpts:
        return ResolvedSessionExcerpt(found=False, reason="line_range_out_of_bounds")
    if len({sha for _, _, sha in excerpts}) > 1:
        return ResolvedSessionExcerpt(found=False, reason="ambiguous_source")
    label, sliced, _ = excerpts[0]
    return ResolvedSessionExcerpt(found=True, excerpt=sliced, resolved_path=label)


def _iter_file_sources(
    file_hash8: str,
    *,
    transcript_roots: Sequence[Path],
    session_id: str | None,
    archive_dir: Path | str | None,
    archive_index: Path | str | None,
) -> Iterator[tuple[str, bytes]]:
    yielded = False
    for cand in find_transcript_candidates(
        transcript_roots, file_hash8=file_hash8, session_id=session_id
    ):
        if (raw := read_regular_file_bytes(cand)) is not None:
            yielded = True
            yield str(cand), raw
    if yielded or session_id is None:
        return
    try:
        cfg = resolve_archive_config(
            archive_dir=archive_dir, archive_index=archive_index
        )
        match = (
            resolve_archived_for_session_id(session_id, cfg) if cfg.enabled else None
        )
        raw = _read_archive_match_bytes(match) if match is not None else None
    except (ConfigError, SessionViewError):
        return
    if match is not None and raw is not None:
        yield f"archive:{match.path}", raw


def _resolve_file_source_excerpt(
    file_hash8: str,
    line_start: int,
    line_end: int,
    *,
    transcript_roots: Sequence[Path] = (),
    session_id: str | None = None,
    archive_dir: Path | str | None = None,
    archive_index: Path | str | None = None,
) -> ResolvedSessionExcerpt:
    return _resolve_excerpt_from_sources(
        _iter_file_sources(
            file_hash8,
            transcript_roots=transcript_roots,
            session_id=session_id,
            archive_dir=archive_dir,
            archive_index=archive_index,
        ),
        file_hash8=file_hash8,
        line_start=line_start,
        line_end=line_end,
    )
