"""Anchored v3 source locator parsing, digest verification, resolution, and Compactor receipts."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from agentkit.memory import AgentKitMemoryError, ValidationError
from agentkit.memory._locks import (
    HEX64_RE,
    ensure_safe_dir,
    file_lock,
    read_regular_bytes,
)

DEFAULT_MAX_EXCERPT_CHARS: int = 4000
_HEADER_HASH_BYTES: int = 4096

SourceKind = Literal["session", "file", "repo", "url", "issue", "legacy"]

_SHA_SUFFIX_RE = re.compile(r"#sha:([0-9a-f]{12})\Z")
_LINE_RANGE_RE = re.compile(r"#L([1-9]\d*)(?:-L([1-9]\d*))?\Z")
_SESSION_HEAD_RE = re.compile(r"^session:([^\s@#]+)@([0-9a-f]{8})\Z")
_FILE_HEAD_RE = re.compile(r"^file:([0-9a-f]{8})\Z")
_URL_HEAD_RE = re.compile(r"^https?://\S+\Z")
_ISSUE_HEAD_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+#[1-9]\d*\Z")
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


@dataclass(frozen=True, slots=True)
class SourceRef:
    """Parsed v3 anchored source locator (or typed `legacy:<raw>`)."""

    kind: SourceKind
    raw: str
    sha12: str = ""
    session_id: str | None = None
    file_hash8: str | None = None
    line_start: int | None = None
    line_end: int | None = None
    target: str = ""

    @property
    def is_legacy(self) -> bool:
        return self.kind == "legacy"


@dataclass(frozen=True, slots=True)
class ResolvedSource:
    """Outcome of resolving and verifying one anchored source locator."""

    ref: str
    verified: bool
    excerpt: str = ""
    excerpt_sha256: str = ""
    resolved_path: str | None = None
    reason: str = ""


def normalize_excerpt(text: str) -> str:
    """Normalize line endings and whitespace runs for portable excerpt hashing."""
    return re.sub(r"\s+", " ", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def full_excerpt_sha256(text: str) -> str:
    """Compute the 64-hex SHA-256 digest of a normalized excerpt."""
    return hashlib.sha256(normalize_excerpt(text).encode("utf-8")).hexdigest()


def excerpt_digest(text: str) -> str:
    """Compute the portable 12-hex `#sha:<12hex>` digest of a normalized excerpt."""
    return full_excerpt_sha256(text)[:12]


def header_hash8_bytes(data: bytes) -> str:
    """Compute the 8-hex SHA-256 prefix of the first line (bounded to `_HEADER_HASH_BYTES`)."""
    return hashlib.sha256(data[:_HEADER_HASH_BYTES].split(b"\n", 1)[0]).hexdigest()[:8]


def file_header_hash8(path: Path) -> str:
    """Compute an append-stable 8-hex SHA-256 prefix of a file's leading line."""
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd = os.open(path, flags)
    try:
        chunks: list[bytes] = []
        remaining = _HEADER_HASH_BYTES
        while remaining > 0:
            data = os.read(fd, remaining)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
            remaining -= len(data)
    finally:
        os.close(fd)
    return header_hash8_bytes(b"".join(chunks))


def _validate_repo_rel_path(rel: str, *, error_msg: str) -> str:
    if (
        not rel
        or rel.startswith(("/", "~"))
        or any(ch.isspace() or ch == "#" for ch in rel)
        or ".." in Path(rel).parts
        or _URI_SCHEME_RE.match(rel)
    ):
        raise ValidationError(error_msg)
    return rel


def _mint_anchor(
    line_start: int | None, line_end: int | None, excerpt_text: str
) -> str:
    if not normalize_excerpt(excerpt_text):
        raise ValidationError("cannot mint source locator from empty excerpt")
    if line_start is None and line_end is None:
        return f"#sha:{excerpt_digest(excerpt_text)}"
    if (
        line_start is None
        or line_end is None
        or line_start < 1
        or line_end < line_start
    ):
        raise ValidationError(f"invalid line range: L{line_start}-L{line_end}")
    line_part = (
        f"L{line_start}" if line_start == line_end else f"L{line_start}-L{line_end}"
    )
    return f"#{line_part}#sha:{excerpt_digest(excerpt_text)}"


def sanitize_source_session_id(session_id: str | None) -> str | None:
    """Return a trimmed session ID valid for `session:` source locators, else None."""
    if session_id is None:
        return None
    sid = session_id.strip()
    if not sid or any(ch.isspace() or ch in "@#" for ch in sid):
        return None
    return sid


def mint_session_source(
    session_id: str | None,
    file_hash8: str,
    line_start: int,
    line_end: int,
    excerpt_text: str,
) -> str:
    """Mint a portable anchored transcript locator (`session:` or `file:`) with `#sha:<12hex>`."""
    if not re.match(r"^[0-9a-f]{8}\Z", file_hash8):
        raise ValidationError(f"invalid file_hash8: {file_hash8!r}")
    anchor = _mint_anchor(line_start, line_end, excerpt_text)
    if session_id is not None and session_id.strip():
        sid = sanitize_source_session_id(session_id)
        if sid is None:
            raise ValidationError(
                f"invalid session_id in source locator: {session_id.strip()!r}"
            )
        return f"session:{sid}@{file_hash8}{anchor}"
    return f"file:{file_hash8}{anchor}"


def mint_repo_source(
    rel_path: str,
    line_start: int | None,
    line_end: int | None,
    excerpt_text: str,
) -> str:
    """Mint a portable anchored repo-relative source locator with `#sha:<12hex>`."""
    clean = _validate_repo_rel_path(
        rel_path.strip(), error_msg=f"invalid repo-relative path: {rel_path!r}"
    )
    return f"repo:{clean}{_mint_anchor(line_start, line_end, excerpt_text)}"


def parse_source_ref(raw: str) -> SourceRef:
    """Parse and validate a v3 source locator (`#sha:<12hex>` or `legacy:<raw>`)."""
    text = raw.strip()
    if not text or "\n" in text or "\r" in text:
        raise ValidationError(f"invalid source locator: {raw!r}")
    if text.startswith("legacy:"):
        rest = text[len("legacy:") :].strip()
        if not rest:
            raise ValidationError("legacy source locator must include original value")
        return SourceRef(kind="legacy", raw=text, target=rest)

    sha_match = _SHA_SUFFIX_RE.search(text)
    if sha_match is None:
        raise ValidationError(
            f"v3 source locator missing '#sha:<12hex>' excerpt digest: {raw!r}"
        )
    sha12 = sha_match.group(1)
    head = text[: sha_match.start()]

    line_start: int | None = None
    line_end: int | None = None
    line_match = _LINE_RANGE_RE.search(head)
    if line_match is not None:
        line_start = int(line_match.group(1))
        line_end = int(line_match.group(2)) if line_match.group(2) else line_start
        if line_end < line_start:
            raise ValidationError(f"invalid line range in source locator: {raw!r}")
        head = head[: line_match.start()]

    if head.startswith("session:"):
        sess_m = _SESSION_HEAD_RE.match(head)
        if sess_m is None or line_start is None:
            raise ValidationError(f"invalid session source locator: {raw!r}")
        return SourceRef(
            kind="session",
            raw=text,
            sha12=sha12,
            session_id=sess_m.group(1),
            file_hash8=sess_m.group(2),
            line_start=line_start,
            line_end=line_end,
        )

    if head.startswith("file:"):
        file_m = _FILE_HEAD_RE.match(head)
        if file_m is None or line_start is None:
            raise ValidationError(f"invalid file source locator: {raw!r}")
        return SourceRef(
            kind="file",
            raw=text,
            sha12=sha12,
            file_hash8=file_m.group(1),
            line_start=line_start,
            line_end=line_end,
        )

    if head.startswith(("http:", "https:")):
        if _URL_HEAD_RE.match(head) is None:
            raise ValidationError(f"invalid URL source locator: {raw!r}")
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

    rel = head.removeprefix("repo:")
    rel = _validate_repo_rel_path(
        rel, error_msg=f"unsafe path in source locator: {raw!r}"
    )
    return SourceRef(
        kind="repo",
        raw=text,
        sha12=sha12,
        line_start=line_start,
        line_end=line_end,
        target=rel,
    )


def _slice_lines(
    path: Path, line_start: int | None, line_end: int | None
) -> str | None:
    raw = read_regular_bytes(path)
    if raw is None:
        return None
    text = raw.decode("utf-8", errors="replace")
    if line_start is None:
        return text
    lines = text.splitlines()
    end = line_end if line_end is not None else line_start
    if line_start < 1 or end < line_start or end > len(lines):
        return None
    return "\n".join(lines[line_start - 1 : end])


def _find_transcript_candidates(
    transcript_roots: Sequence[Path],
    *,
    file_hash8: str | None = None,
    filename_contains: str | None = None,
) -> list[Path]:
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


def _resolve_repo_file(repo_root: Path, rel_path: str) -> tuple[Path | None, str]:
    real_root = Path(os.path.realpath(repo_root))
    target = repo_root / rel_path
    if target.is_symlink() or not target.is_file():
        return None, "source_not_found"
    if not Path(os.path.realpath(target)).is_relative_to(real_root):
        return None, "path_escapes_repo_root"
    return target, ""


def _verify_excerpt(
    parsed: SourceRef, path: Path, sliced: str, sha256: str, max_chars: int
) -> ResolvedSource:
    if sha256[:12] != parsed.sha12:
        return ResolvedSource(
            ref=parsed.raw,
            verified=False,
            resolved_path=str(path),
            reason="digest_mismatch",
        )
    return ResolvedSource(
        ref=parsed.raw,
        verified=True,
        excerpt=sliced[:max_chars],
        excerpt_sha256=sha256,
        resolved_path=str(path),
    )


def resolve_source(
    raw_ref: str,
    *,
    transcript_roots: Sequence[Path] = (),
    repo_root: Path | None = None,
) -> ResolvedSource:
    """Resolve an anchored source locator and verify its `#sha:<12hex>` digest."""
    try:
        parsed = parse_source_ref(raw_ref)
    except ValidationError as exc:
        return ResolvedSource(ref=raw_ref, verified=False, reason=str(exc))

    if parsed.is_legacy:
        return ResolvedSource(
            ref=parsed.raw, verified=False, reason="legacy_unverifiable"
        )

    if parsed.kind in {"session", "file"}:
        candidates = _find_transcript_candidates(
            transcript_roots, file_hash8=parsed.file_hash8
        )
        if not candidates:
            return ResolvedSource(
                ref=parsed.raw, verified=False, reason="source_not_found"
            )
        excerpts = [
            (cand, sliced, full_excerpt_sha256(sliced))
            for cand in candidates
            if (sliced := _slice_lines(cand, parsed.line_start, parsed.line_end))
            is not None
        ]
        if not excerpts:
            return ResolvedSource(
                ref=parsed.raw, verified=False, reason="line_range_out_of_bounds"
            )
        if len({sha for _, _, sha in excerpts}) > 1:
            return ResolvedSource(
                ref=parsed.raw, verified=False, reason="ambiguous_source"
            )
        return _verify_excerpt(parsed, *excerpts[0], DEFAULT_MAX_EXCERPT_CHARS)

    if parsed.kind == "repo":
        if repo_root is None:
            return ResolvedSource(
                ref=parsed.raw, verified=False, reason="repo_root_not_configured"
            )
        target, err_reason = _resolve_repo_file(repo_root, parsed.target)
        if target is None:
            return ResolvedSource(ref=parsed.raw, verified=False, reason=err_reason)
        sliced = _slice_lines(target, parsed.line_start, parsed.line_end)
        if sliced is None:
            return ResolvedSource(
                ref=parsed.raw, verified=False, reason="line_range_out_of_bounds"
            )
        return _verify_excerpt(
            parsed,
            target,
            sliced,
            full_excerpt_sha256(sliced),
            DEFAULT_MAX_EXCERPT_CHARS,
        )

    return ResolvedSource(
        ref=parsed.raw, verified=False, reason="remote_source_unreachable"
    )


RECEIPT_LOG_ENV_VAR: str = "AGENTKIT_MEMORY_RECEIPT_LOG"


@dataclass(frozen=True, slots=True)
class SourceReceipt:
    """Tool-issued Compactor verification receipt for one `(item_id, item_rev)`."""

    item_id: str
    item_rev: str
    source_ref: str
    excerpt_sha256: str


def append_receipt(
    receipt_log: Path,
    *,
    item_id: str,
    item_rev: str,
    allowed_sources: Sequence[str],
    resolved: ResolvedSource,
) -> SourceReceipt:
    if not resolved.verified or not HEX64_RE.match(resolved.excerpt_sha256):
        raise ValidationError(
            f"cannot issue source receipt for unverified source: {resolved.ref!r} ({resolved.reason})"
        )
    if resolved.ref not in {s.strip() for s in allowed_sources}:
        raise ValidationError(
            f"cannot issue source receipt for {item_id}: source {resolved.ref!r} "
            "does not belong to item sources"
        )
    if receipt_log.is_symlink():
        raise AgentKitMemoryError(f"receipt log cannot be a symlink: {receipt_log}")
    ensure_safe_dir(receipt_log.parent)
    receipt = SourceReceipt(
        item_id=item_id,
        item_rev=item_rev,
        source_ref=resolved.ref,
        excerpt_sha256=resolved.excerpt_sha256,
    )
    line = (
        json.dumps(asdict(receipt), ensure_ascii=False, sort_keys=True) + "\n"
    ).encode("utf-8")
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_APPEND
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    with file_lock(receipt_log.with_suffix(receipt_log.suffix + ".lock")):
        fd = os.open(receipt_log, flags, 0o600)
        try:
            os.write(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)
    return receipt


def load_receipts(receipt_log: Path | None) -> tuple[SourceReceipt, ...]:
    """Load valid tool-issued source receipts from a JSONL receipt log."""
    if receipt_log is None or not receipt_log.exists():
        return ()
    if receipt_log.is_symlink():
        raise AgentKitMemoryError(f"receipt log cannot be a symlink: {receipt_log}")
    raw = read_regular_bytes(receipt_log)
    if raw is None:
        return ()
    receipts: list[SourceReceipt] = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj: Any = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        item_id = obj.get("item_id")
        item_rev = obj.get("item_rev")
        source_ref = obj.get("source_ref")
        excerpt_sha256 = obj.get("excerpt_sha256")
        if (
            isinstance(item_id, str)
            and isinstance(item_rev, str)
            and HEX64_RE.match(item_rev)
            and isinstance(source_ref, str)
            and source_ref.strip()
            and isinstance(excerpt_sha256, str)
            and HEX64_RE.match(excerpt_sha256)
        ):
            receipts.append(
                SourceReceipt(
                    item_id=item_id,
                    item_rev=item_rev,
                    source_ref=source_ref,
                    excerpt_sha256=excerpt_sha256,
                )
            )
    return tuple(receipts)


def find_valid_receipt(
    receipts: Sequence[SourceReceipt], *, item_id: str, item_rev: str
) -> SourceReceipt | None:
    """Return the newest valid receipt matching `(item_id, item_rev)`, or None."""
    for receipt in reversed(receipts):
        if receipt.item_id == item_id and receipt.item_rev == item_rev:
            return receipt
    return None
