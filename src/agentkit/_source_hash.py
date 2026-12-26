"""Pure-stdlib file header and excerpt hashing helpers shared across agentkit modules."""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import stat
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Literal

_HEADER_HASH_BYTES = 4096
_READ_CHUNK_BYTES = 65536
_EOF_PROBE_BYTES = 4096
_OPEN_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
HASH8_RE = re.compile(r"^[0-9a-f]{8}\Z")
LINE_RANGE_RE = re.compile(r"#L([1-9]\d*)(?:-L([1-9]\d*))?\Z")
_SHA_SUFFIX_RE = re.compile(r"#sha:([0-9a-f]{12})\Z")
_SESSION_SOURCE_RE = re.compile(
    r"^session:([^\s@#]+)@([0-9a-f]{8})#L([1-9]\d*)(?:-L([1-9]\d*))?\Z"
)
_FILE_SOURCE_RE = re.compile(r"^file:([0-9a-f]{8})#L([1-9]\d*)(?:-L([1-9]\d*))?\Z")
_T3_ITEM_SOURCE_RE = re.compile(r"^t3:([^\s@#]+)#item:([^\s@#]+)\Z")
_T3_POS_SOURCE_RE = re.compile(r"^t3:([^\s@#]+)(?:@([^\s@#]+))?#pos:(\d+)(?:-(\d+))?\Z")
_URL_HEAD_RE = re.compile(r"^https?://\S+\Z")
_ISSUE_HEAD_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+#[1-9]\d*\Z")
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")

SourceKind = Literal["session", "file", "t3", "repo", "url", "issue", "legacy"]


@dataclass(frozen=True, slots=True)
class SourceRef:
    """Parsed anchored source locator (session/file/t3/repo/url/issue or `legacy:<raw>`)."""

    kind: SourceKind
    raw: str
    sha12: str = ""
    session_id: str | None = None
    file_hash8: str | None = None
    line_start: int | None = None
    line_end: int | None = None
    item_id: str | None = None
    run_id: str | None = None
    pos_start: int | None = None
    pos_end: int | None = None
    target: str = ""

    @property
    def is_legacy(self) -> bool:
        return self.kind == "legacy"


def validate_repo_rel_path(rel: str, *, error_msg: str) -> str:
    """Validate a portable repo-relative source path without traversal or schemes."""
    if (
        not rel
        or rel.startswith(("/", "~"))
        or any(ch.isspace() or ch == "#" for ch in rel)
        or ".." in Path(rel).parts
        or _URI_SCHEME_RE.match(rel)
    ):
        raise ValueError(error_msg)
    return rel


def parse_source_locator(raw: str) -> SourceRef:
    """Parse and validate a v3 anchored source locator (`#sha:<12hex>` or `legacy:<raw>`)."""
    text = raw.strip()
    if not text or "\n" in text or "\r" in text:
        raise ValueError(f"invalid source locator: {raw!r}")
    if text.startswith("legacy:"):
        rest = text[len("legacy:") :].strip()
        if not rest:
            raise ValueError("legacy source locator must include original value")
        return SourceRef(kind="legacy", raw=text, target=rest)

    sha_match = _SHA_SUFFIX_RE.search(text)
    if sha_match is None:
        raise ValueError(
            f"v3 source locator missing '#sha:<12hex>' excerpt digest: {raw!r}"
        )
    sha12 = sha_match.group(1)
    head = text[: sha_match.start()]

    if head.startswith(("session:", "file:", "t3:")):
        if sess_m := _SESSION_SOURCE_RE.match(head):
            start = int(sess_m.group(3))
            end = int(sess_m.group(4)) if sess_m.group(4) else start
            if end < start:
                raise ValueError(f"invalid line range in source locator: {raw!r}")
            return SourceRef(
                kind="session",
                raw=text,
                sha12=sha12,
                session_id=sess_m.group(1),
                file_hash8=sess_m.group(2),
                line_start=start,
                line_end=end,
            )
        if file_m := _FILE_SOURCE_RE.match(head):
            start = int(file_m.group(2))
            end = int(file_m.group(3)) if file_m.group(3) else start
            if end < start:
                raise ValueError(f"invalid line range in source locator: {raw!r}")
            return SourceRef(
                kind="file",
                raw=text,
                sha12=sha12,
                file_hash8=file_m.group(1),
                line_start=start,
                line_end=end,
            )
        if item_m := _T3_ITEM_SOURCE_RE.match(head):
            return SourceRef(
                kind="t3",
                raw=text,
                sha12=sha12,
                session_id=item_m.group(1),
                item_id=item_m.group(2),
            )
        if pos_m := _T3_POS_SOURCE_RE.match(head):
            ps = int(pos_m.group(3))
            pe = int(pos_m.group(4)) if pos_m.group(4) else ps
            if pe < ps:
                raise ValueError(f"invalid t3 position range: {raw!r}")
            return SourceRef(
                kind="t3",
                raw=text,
                sha12=sha12,
                session_id=pos_m.group(1),
                run_id=pos_m.group(2),
                pos_start=ps,
                pos_end=pe,
            )
        raise ValueError(f"invalid session source locator: {raw!r}")

    line_start: int | None = None
    line_end: int | None = None
    line_match = LINE_RANGE_RE.search(head)
    if line_match is not None:
        line_start = int(line_match.group(1))
        line_end = int(line_match.group(2)) if line_match.group(2) else line_start
        if line_end < line_start:
            raise ValueError(f"invalid line range in source locator: {raw!r}")
        head = head[: line_match.start()]

    if head.startswith(("http:", "https:")):
        if _URL_HEAD_RE.match(head) is None:
            raise ValueError(f"invalid URL source locator: {raw!r}")
        return SourceRef(
            kind="url",
            raw=text,
            sha12=sha12,
            line_start=line_start,
            line_end=line_end,
            target=head,
        )

    if _ISSUE_HEAD_RE.match(head):
        return SourceRef(
            kind="issue",
            raw=text,
            sha12=sha12,
            line_start=line_start,
            line_end=line_end,
            target=head,
        )

    rel = validate_repo_rel_path(
        head.removeprefix("repo:"),
        error_msg=f"unsafe path in source locator: {raw!r}",
    )
    return SourceRef(
        kind="repo",
        raw=text,
        sha12=sha12,
        line_start=line_start,
        line_end=line_end,
        target=rel,
    )


def _open_regular_fd(
    path: os.PathLike[str] | str,
) -> tuple[int, os.stat_result] | None:
    fd = os.open(path, _OPEN_FLAGS)
    try:
        st = os.fstat(fd)
    except BaseException:
        os.close(fd)
        raise
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        return None
    return fd, st


@contextlib.contextmanager
def open_regular(path: os.PathLike[str] | str) -> Generator[BinaryIO | None]:
    """Open a regular non-symlink file non-blockingly, yielding None if not regular."""
    opened = _open_regular_fd(path)
    if opened is None:
        yield None
        return
    fd, _ = opened
    with os.fdopen(fd, "rb") as handle:
        yield handle


def read_regular_bytes(path: os.PathLike[str] | str) -> bytes | None:
    """Read a regular non-symlink file non-blockingly, returning None if not regular."""
    opened = _open_regular_fd(path)
    if opened is None:
        return None
    fd, st = opened
    try:
        size = st.st_size
        first_size = size if 0 < size <= _READ_CHUNK_BYTES else _READ_CHUNK_BYTES
        chunk = os.read(fd, first_size)
        if not chunk:
            return b""
        nxt = os.read(fd, _READ_CHUNK_BYTES if size > first_size else _EOF_PROBE_BYTES)
        if not nxt:
            return chunk
        chunks = [chunk, nxt]
        while more := os.read(fd, _READ_CHUNK_BYTES):
            chunks.append(more)
        return b"".join(chunks)
    finally:
        os.close(fd)


def read_regular_file_bytes(path: os.PathLike[str] | str) -> bytes | None:
    """Safely read a regular non-symlink file as bytes, returning None if unreadable."""
    try:
        return read_regular_bytes(path)
    except OSError:
        return None


def _join_lines(lines: list[str], ref: SourceRef) -> str | None:
    assert ref.line_start is not None and ref.line_end is not None
    if ref.line_end > len(lines):
        return None
    return "\n".join(lines[ref.line_start - 1 : ref.line_end])


def slice_source_lines(raw: bytes, ref: SourceRef) -> str | None:
    """Return the lines that a locator names, or None if the data has too few."""
    if ref.line_start is None:
        return raw.decode("utf-8", errors="replace")
    text = raw.removesuffix(b"\n").decode("utf-8", errors="replace")
    excerpt = _join_lines(text.split("\n"), ref)
    if excerpt is None or excerpt_digest(excerpt) != ref.sha12:
        # Some valid locators count every Unicode line break as a line end.
        lines = raw.decode("utf-8", errors="replace").splitlines()
        other = _join_lines(lines, ref)
        if other is not None and excerpt_digest(other) == ref.sha12:
            return other
    return excerpt


def header_hash8_bytes(data: bytes) -> str:
    """Compute the 8-hex SHA-256 prefix of the first line (bounded to 4096 bytes)."""
    return hashlib.sha256(data[:_HEADER_HASH_BYTES].split(b"\n", 1)[0]).hexdigest()[:8]


def file_header_hash8(path: Path) -> str:
    """Compute an append-stable 8-hex SHA-256 prefix of a file's leading line."""
    with open(path, "rb", opener=lambda p, _: os.open(p, _OPEN_FLAGS)) as fh:
        return header_hash8_bytes(fh.read(_HEADER_HASH_BYTES))


def normalize_excerpt(text: str) -> str:
    """Normalize line endings and whitespace runs for portable excerpt hashing."""
    return re.sub(r"\s+", " ", text).strip()


def full_excerpt_sha256(text: str) -> str:
    """Compute the 64-hex SHA-256 digest of a normalized excerpt."""
    return hashlib.sha256(normalize_excerpt(text).encode("utf-8")).hexdigest()


def excerpt_digest(text: str) -> str:
    """Compute the portable 12-hex `#sha:<12hex>` digest of a normalized excerpt."""
    return full_excerpt_sha256(text)[:12]


def sanitize_source_session_id(session_id: str | None) -> str | None:
    """Return a trimmed session ID valid for `session:` source locators, else None."""
    if session_id is None:
        return None
    sid = session_id.strip()
    if not sid or any(ch.isspace() or ch in "@#" for ch in sid):
        return None
    return sid


def format_line_anchor(
    line_start: int | None, line_end: int | None, excerpt_text: str
) -> str:
    """Format a `#L<start>[-L<end>]#sha:<12hex>` or `#sha:<12hex>` excerpt anchor."""
    if not normalize_excerpt(excerpt_text):
        raise ValueError("cannot mint source locator from empty excerpt")
    digest = excerpt_digest(excerpt_text)
    if line_start is None and line_end is None:
        return f"#sha:{digest}"
    if (
        line_start is None
        or line_end is None
        or line_start < 1
        or line_end < line_start
    ):
        raise ValueError(f"invalid line range: L{line_start}-L{line_end}")
    line_part = (
        f"L{line_start}" if line_start == line_end else f"L{line_start}-L{line_end}"
    )
    return f"#{line_part}#sha:{digest}"


def format_file_source_locator(
    file_hash8: str,
    line_start: int,
    line_end: int,
    excerpt_text: str,
    *,
    session_id: str | None = None,
) -> str:
    """Format a portable `session:` or `file:` anchored source locator."""
    if not HASH8_RE.match(file_hash8):
        raise ValueError(f"invalid file_hash8: {file_hash8!r}")
    anchor = format_line_anchor(line_start, line_end, excerpt_text)
    if session_id is not None and session_id.strip():
        sid = sanitize_source_session_id(session_id)
        if sid is None:
            raise ValueError(
                f"invalid session_id in source locator: {session_id.strip()!r}"
            )
        return f"session:{sid}@{file_hash8}{anchor}"
    return f"file:{file_hash8}{anchor}"
