"""Anchored v3 source locator parsing, digest verification, resolution, and Compactor receipts."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agentkit._source_hash import (
    SourceKind,
    SourceRef,
    format_line_anchor,
    full_excerpt_sha256,
    parse_source_locator,
    slice_regular_file_lines,
    validate_repo_rel_path,
)
from agentkit._store_access import fetch_session_excerpt
from agentkit.agent import resolve_session_source_excerpt
from agentkit.memory import AgentKitMemoryError, ValidationError
from agentkit.memory._locks import (
    HEX64_RE,
    ensure_safe_dir,
    file_lock,
    read_regular_bytes,
)

DEFAULT_MAX_EXCERPT_CHARS: int = 4000

__all__ = [
    "DEFAULT_MAX_EXCERPT_CHARS",
    "RECEIPT_LOG_ENV_VAR",
    "ResolvedSource",
    "SourceKind",
    "SourceReceipt",
    "SourceRef",
    "append_receipt",
    "find_valid_receipt",
    "load_receipts",
    "mint_repo_source",
    "parse_source_ref",
    "resolve_source",
]


@dataclass(frozen=True, slots=True)
class ResolvedSource:
    """Outcome of resolving and verifying one anchored source locator."""

    ref: str
    verified: bool
    excerpt: str = ""
    excerpt_sha256: str = ""
    resolved_path: str | None = None
    reason: str = ""


def mint_repo_source(
    rel_path: str,
    line_start: int | None,
    line_end: int | None,
    excerpt_text: str,
) -> str:
    """Mint a portable anchored repo-relative source locator with `#sha:<12hex>`."""
    try:
        clean = validate_repo_rel_path(
            rel_path.strip(), error_msg=f"invalid repo-relative path: {rel_path!r}"
        )
        anchor = format_line_anchor(line_start, line_end, excerpt_text)
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    return f"repo:{clean}{anchor}"


def parse_source_ref(raw: str) -> SourceRef:
    """Parse and validate a v3 source locator (`#sha:<12hex>` or `legacy:<raw>`)."""
    try:
        return parse_source_locator(raw)
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc


def _resolve_repo_file(repo_root: Path, rel_path: str) -> tuple[Path | None, str]:
    real_root = Path(os.path.realpath(repo_root))
    target = repo_root / rel_path
    if target.is_symlink() or not target.is_file():
        return None, "source_not_found"
    if not Path(os.path.realpath(target)).is_relative_to(real_root):
        return None, "path_escapes_repo_root"
    return target, ""


def _verify_excerpt(
    parsed: SourceRef,
    resolved_path: Path | str | None,
    sliced: str,
    sha256: str,
    max_chars: int,
) -> ResolvedSource:
    path_str = str(resolved_path) if resolved_path is not None else None
    if sha256[:12] != parsed.sha12:
        return ResolvedSource(
            ref=parsed.raw,
            verified=False,
            resolved_path=path_str,
            reason="digest_mismatch",
        )
    return ResolvedSource(
        ref=parsed.raw,
        verified=True,
        excerpt=sliced[:max_chars],
        excerpt_sha256=sha256,
        resolved_path=path_str,
    )


def resolve_source(
    raw_ref: str,
    *,
    transcript_roots: Sequence[Path] = (),
    repo_root: Path | None = None,
    t3_base_dir: Path | None = None,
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

    if parsed.kind in {"session", "file", "t3"}:
        found = resolve_session_source_excerpt(
            parsed,
            transcript_roots=transcript_roots,
            base_dir=t3_base_dir,
        )
        is_match = full_excerpt_sha256(found.excerpt)[:12] == parsed.sha12
        if not (found.found and is_match):
            stored = fetch_session_excerpt(parsed)
            # A local transcript that is only incomplete is not a lost source.
            if stored.found or found.reason == "source_not_found":
                found = stored
        if not found.found:
            return ResolvedSource(
                ref=parsed.raw,
                verified=False,
                resolved_path=found.resolved_path,
                reason=found.reason or "source_not_found",
            )
        return _verify_excerpt(
            parsed,
            found.resolved_path,
            found.excerpt,
            full_excerpt_sha256(found.excerpt),
            DEFAULT_MAX_EXCERPT_CHARS,
        )

    if parsed.kind == "repo":
        if repo_root is None:
            return ResolvedSource(
                ref=parsed.raw, verified=False, reason="repo_root_not_configured"
            )
        target, err_reason = _resolve_repo_file(repo_root, parsed.target)
        if target is None:
            return ResolvedSource(ref=parsed.raw, verified=False, reason=err_reason)
        sliced = slice_regular_file_lines(target, parsed.line_start, parsed.line_end)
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
