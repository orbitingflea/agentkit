"""Read legacy Flat v2 stores, extract git recorded dates, and anchor v2 sources to v3."""

from __future__ import annotations

import datetime
import hashlib
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path

from agentkit._source_hash import (
    LINE_RANGE_RE,
    file_header_hash8,
    format_file_source_locator,
    normalize_excerpt,
    slice_regular_file_lines,
    validate_repo_rel_path,
)
from agentkit.agent._session_stream_file import find_transcript_candidates
from agentkit.agent._session_stream_types import extract_latest_iso_date
from agentkit.memory import ITEMS_DIRNAME, Pool, ValidationError
from agentkit.memory._lint import _DEFAULT_FORBIDDEN_PATTERNS
from agentkit.memory._locks import read_regular_bytes
from agentkit.memory._source import (
    _resolve_repo_file,
    mint_repo_source,
    parse_source_ref,
    resolve_source,
)
from agentkit.memory._yaml import parse_frontmatter_fields, split_frontmatter
from tools.rebuild_v3 import LegacyItem

LEGACY_SYNCED_ID_RE: re.Pattern[str] = re.compile(r"^s-\d{3,}\Z")
LEGACY_LOCAL_ID_RE: re.Pattern[str] = re.compile(r"^l-\d{3,}\Z")
LEGACY_ID_REF_RE: re.Pattern[str] = re.compile(r"\b([sl]-\d{3,})\b")
_V2_REQUIRED_KEYS: frozenset[str] = frozenset({"id", "keywords", "summary", "sources"})
_V2_SESSION_RE = re.compile(
    r"^session:([^\s@#]+?)(?:@([0-9a-f]{8}))?#L([1-9]\d*)(?:-L([1-9]\d*))?\Z"
)
_GIT_TIMEOUT_S = 20.0


def legacy_sort_key(item_id: str) -> tuple[int, int, str]:
    """Deterministic sort key: synced before local, ascending numeric ID."""
    if LEGACY_SYNCED_ID_RE.match(item_id):
        return (0, int(item_id[2:]), item_id)
    if LEGACY_LOCAL_ID_RE.match(item_id):
        return (1, int(item_id[2:]), item_id)
    return (2, 0, item_id)


def validate_legacy_item_id(item_id: str, *, pool: Pool) -> str:
    """Validate a legacy Flat v2 item ID (`s-NNN` or `l-NNN`)."""
    pattern = LEGACY_SYNCED_ID_RE if pool is Pool.SYNCED else LEGACY_LOCAL_ID_RE
    if not pattern.match(item_id):
        prefix = "s-" if pool is Pool.SYNCED else "l-"
        raise ValidationError(
            f"invalid legacy {pool.value} item id {item_id!r} (expected {prefix}NNN)"
        )
    return item_id


def extract_legacy_id_refs(text: str) -> tuple[set[str], set[str]]:
    """Return `(synced_legacy_ids, local_legacy_ids)` found as bare tokens in `text`."""
    synced: set[str] = set()
    local: set[str] = set()
    for token in LEGACY_ID_REF_RE.findall(text):
        (synced if token.startswith("s-") else local).add(token)
    return synced, local


def _git_item_dates(pool_root: Path) -> dict[str, str]:
    """Read last-commit UTC RFC 3339 timestamps for `items/*.md` (strictly for `recorded_at`)."""
    items_dir = pool_root / ITEMS_DIRNAME
    if not items_dir.is_dir():
        return {}
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(pool_root),
            "log",
            "--format=__COMMIT__%cI",
            "--name-only",
            "--",
            ITEMS_DIRNAME,
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=_GIT_TIMEOUT_S,
        check=False,
    )
    if proc.returncode != 0:
        return {}
    dates: dict[str, str] = {}
    current_ts: str | None = None
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("__COMMIT__"):
            raw_ts = line[len("__COMMIT__") :].strip()
            try:
                parsed = datetime.datetime.fromisoformat(raw_ts)
                if parsed.tzinfo is not None:
                    current_ts = (
                        parsed.astimezone(datetime.UTC)
                        .replace(microsecond=0)
                        .isoformat()
                        .replace("+00:00", "Z")
                    )
                else:
                    current_ts = None
            except ValueError:
                current_ts = None
            continue
        if current_ts is not None and line.endswith(".md"):
            stem = Path(line).stem
            if stem not in dates:
                dates[stem] = current_ts
    return dates


def load_v2_item(
    path: Path,
    *,
    pool: Pool,
    git_recorded_at: str | None = None,
) -> LegacyItem:
    """Parse one legacy Flat v2 Markdown item file from `<pool>/items/<id>.md`."""
    if path.is_symlink():
        raise ValidationError(f"legacy item file cannot be a symlink: {path.name}")
    if path.suffix != ".md":
        raise ValidationError(f"legacy item file must end with '.md': {path.name}")
    raw_bytes = read_regular_bytes(path)
    if raw_bytes is None:
        raise ValidationError(f"legacy item file must be a regular file: {path.name}")
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValidationError(f"legacy item file is not valid UTF-8: {exc}") from exc

    expected_id = validate_legacy_item_id(path.stem, pool=pool)
    fm_text, body_raw = split_frontmatter(raw_text)
    fields = parse_frontmatter_fields(
        fm_text, allowed_keys=_V2_REQUIRED_KEYS, list_keys=frozenset({"sources"})
    )
    missing = sorted(_V2_REQUIRED_KEYS - set(fields.keys()))
    if missing:
        raise ValidationError(
            f"legacy item {expected_id} missing keys: {', '.join(missing)}"
        )
    item_id = fields["id"]
    keywords = fields["keywords"]
    summary = fields["summary"]
    sources = fields["sources"]
    assert (
        isinstance(item_id, str)
        and isinstance(keywords, str)
        and isinstance(summary, str)
        and isinstance(sources, list)
    )
    if item_id != expected_id:
        raise ValidationError(
            f"legacy item frontmatter id {item_id!r} != filename stem {expected_id!r}"
        )
    clean_sources = tuple(
        s.strip() for s in sources if isinstance(s, str) and s.strip()
    )
    if not clean_sources:
        raise ValidationError(f"legacy item {expected_id} has empty sources")
    body = body_raw.strip()
    if not body:
        raise ValidationError(f"legacy item {expected_id} has empty body")
    return LegacyItem(
        id=expected_id,
        pool=pool,
        keywords=keywords.strip(),
        summary=summary.strip(),
        sources=clean_sources,
        body=body,
        path=path,
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        git_recorded_at=git_recorded_at,
    )


def load_v2_pool_items(
    pool_root: Path,
    pool: Pool,
    *,
    include_git_dates: bool = True,
) -> tuple[LegacyItem, ...]:
    """Load all legacy Flat v2 items from `<pool_root>/items/`, sorted canonically."""
    if pool_root.is_symlink():
        raise ValidationError(
            f"{pool.value} pool root cannot be a symlink: {pool_root}"
        )
    items_dir = pool_root / ITEMS_DIRNAME
    if not items_dir.is_dir():
        return ()
    git_dates = _git_item_dates(pool_root) if include_git_dates else {}
    md_files = sorted(
        (
            p
            for p in items_dir.iterdir()
            if p.suffix == ".md" and not p.is_symlink() and p.is_file()
        ),
        key=lambda p: legacy_sort_key(p.stem),
    )
    return tuple(
        load_v2_item(path, pool=pool, git_recorded_at=git_dates.get(path.stem))
        for path in md_files
    )


def load_all_v2_items(
    synced: Path | None,
    local: Path | None,
    *,
    include_git_dates: bool = True,
) -> tuple[LegacyItem, ...]:
    """Load all legacy Flat v2 items across configured pools, synced before local."""
    items: list[LegacyItem] = []
    if synced is not None:
        items.extend(
            load_v2_pool_items(synced, Pool.SYNCED, include_git_dates=include_git_dates)
        )
    if local is not None:
        items.extend(
            load_v2_pool_items(local, Pool.LOCAL, include_git_dates=include_git_dates)
        )
    return tuple(items)


def _wrap_legacy_source(raw: str, *, pool: Pool) -> str:
    clean = raw.strip()
    if clean.startswith("legacy:"):
        inner = clean[len("legacy:") :].strip()
    else:
        inner = clean
    if not inner:
        inner = "unanchored"
    if pool is Pool.SYNCED and any(
        pattern.search(inner) for pattern, _ in _DEFAULT_FORBIDDEN_PATTERNS
    ):
        digest = hashlib.sha256(inner.encode("utf-8")).hexdigest()[:12]
        return f"legacy:redacted-local-source#sha:{digest}"
    return f"legacy:{inner}"


def anchor_legacy_source(
    raw_source: str,
    *,
    pool: Pool,
    transcript_roots: Sequence[Path] = (),
    repo_root: Path | None = None,
) -> tuple[str, str | None, bool]:
    """Anchor one legacy source to v3 `#sha:<12hex>` if resolvable, else `legacy:<raw>`."""
    text = raw_source.strip()
    if not text:
        return "legacy:unanchored", None, False

    try:
        parsed = parse_source_ref(text)
    except ValidationError:
        parsed = None
    if parsed is not None and not parsed.is_legacy:
        resolved = resolve_source(
            parsed.raw, transcript_roots=transcript_roots, repo_root=repo_root
        )
        if resolved.verified:
            verified_date = (
                extract_latest_iso_date(resolved.excerpt)
                if parsed.kind in {"session", "file"}
                else None
            )
            return parsed.raw, verified_date, True
        return _wrap_legacy_source(parsed.raw, pool=pool), None, False
    if parsed is not None and parsed.is_legacy:
        return _wrap_legacy_source(parsed.raw, pool=pool), None, False

    sess_m = _V2_SESSION_RE.match(text)
    if sess_m is not None and transcript_roots:
        sid = sess_m.group(1)
        fh8 = sess_m.group(2)
        start = int(sess_m.group(3))
        end = int(sess_m.group(4)) if sess_m.group(4) else start
        cands = find_transcript_candidates(
            transcript_roots, file_hash8=fh8, filename_contains=sid
        )
        if len(cands) == 1:
            tr_path = cands[0]
            excerpt = slice_regular_file_lines(tr_path, start, end)
            if excerpt is not None and normalize_excerpt(excerpt):
                resolved_fh8 = fh8 if fh8 is not None else file_header_hash8(tr_path)
                anchored = format_file_source_locator(
                    resolved_fh8, start, end, excerpt, session_id=sid
                )
                return anchored, extract_latest_iso_date(excerpt), True

    if repo_root is not None:
        head = text
        line_start: int | None = None
        line_end: int | None = None
        line_m = LINE_RANGE_RE.search(head)
        if line_m is not None:
            line_start = int(line_m.group(1))
            line_end = int(line_m.group(2)) if line_m.group(2) else line_start
            head = head[: line_m.start()]
        rel = head.removeprefix("repo:")
        if not rel.startswith("session:"):
            try:
                rel = validate_repo_rel_path(rel, error_msg="invalid repo path")
            except ValueError:
                rel = ""
        if rel:
            candidate, _ = _resolve_repo_file(repo_root, rel)
            if candidate is not None:
                excerpt = slice_regular_file_lines(candidate, line_start, line_end)
                if excerpt is not None and normalize_excerpt(excerpt):
                    return (
                        mint_repo_source(rel, line_start, line_end, excerpt),
                        None,
                        True,
                    )

    return _wrap_legacy_source(text, pool=pool), None, False


__all__ = [
    "LEGACY_ID_REF_RE",
    "anchor_legacy_source",
    "extract_legacy_id_refs",
    "legacy_sort_key",
    "load_all_v2_items",
    "load_v2_item",
    "load_v2_pool_items",
    "validate_legacy_item_id",
]
