"""External transcript archive index and directory lookup for session views (stdlib only)."""

from __future__ import annotations

import os
import re
from itertools import groupby
from pathlib import Path, PurePosixPath

from agentkit.agent._errors import SessionViewError
from agentkit.agent._view_archive_config import (
    ARCHIVE_DIR_ENV,
    ARCHIVE_INDEX_ENV,
    UUID_RE,
    ArchiveConfig,
    ArchiveMatch,
    canonical_provider,
    extract_path_query,
    is_jsonl_name,
    provider_path,
    resolve_archive_config,
    validate_archive_inputs,
    view_provider_name,
)
from agentkit.agent._view_archive_dir import (
    check_unique_provider,
    is_stat_inside,
    lookup_in_archive_dir,
    pick_best_jsonl_in_dir,
    rank_rel,
    safe_rel_parts,
)
from agentkit.agent._view_archive_index import IndexMatches, IndexRow, read_index
from agentkit.agent._view_archive_pack import Group, Member, load_group

_VERSION_RE = re.compile(r"__v([0-9]+)$")

__all__ = [
    "ARCHIVE_DIR_ENV",
    "ARCHIVE_INDEX_ENV",
    "ArchiveConfig",
    "ArchiveMatch",
    "resolve_archive_config",
    "resolve_archived_attachments",
    "resolve_archived_for_path",
    "resolve_archived_for_session_id",
    "validate_archive_inputs",
]


def _strip_remote_prefix(remote_key: str) -> tuple[bool, str]:
    if remote_key.startswith("/"):
        return True, remote_key
    colon = remote_key.find(":")
    slash = remote_key.find("/")
    if colon > 0 and (slash == -1 or colon < slash):
        return False, remote_key[colon + 1 :]
    return False, remote_key


def _version_rank(remote_key: str) -> int:
    tail = remote_key.rstrip("/").rsplit("/", 1)[-1]
    match = _VERSION_RE.search(tail)
    return int(match.group(1)) if match is not None else 1


def _indexed_rel(row: IndexRow) -> str:
    if row.format:
        return row.rel
    _, key = _strip_remote_prefix(row.remote_key)
    path = PurePosixPath(key)
    member = row.rel or (path.name if is_jsonl_name(path.name) else "")
    parts = path.parts
    provider, relative = provider_path(parts)
    if provider == row.provider:
        parts = relative
    for idx in reversed(range(len(parts))):
        if _VERSION_RE.sub("", parts[idx]).lower() == row.uid.lower():
            parts = parts[idx + 1 :]
            break
    else:
        if row.rel or path.stem.lower() == row.uid.lower():
            return member
    if "subagents" in parts:
        return str(PurePosixPath(*parts, row.rel))
    return member


def _archive_base(row: IndexRow, archive_dir: Path | None) -> Path | None:
    is_abs, body = _strip_remote_prefix(row.remote_key)
    if is_abs:
        if "\0" in body or "\\" in body:
            return None
        local_base = Path(body)
        if ".." in local_base.parts:
            return None
        if archive_dir is not None:
            try:
                if not local_base.resolve().is_relative_to(archive_dir.resolve()):
                    return None
            except OSError:
                return None
        return local_base

    key_parts = safe_rel_parts(body)
    if archive_dir is None or key_parts is None:
        return None
    full = archive_dir.joinpath(*key_parts)
    if (
        len(key_parts) > 2
        and key_parts[1] == archive_dir.name
        and canonical_provider(key_parts[2]) == row.provider
    ):
        mounted = key_parts[2:]
    elif len(key_parts) > 1 and key_parts[0] == archive_dir.name:
        mounted = key_parts[1:]
    else:
        return full
    try:
        (archive_dir / key_parts[0]).lstat()
    except FileNotFoundError:
        return archive_dir.joinpath(*mounted)
    except OSError:
        return None
    return full


def _resolve_row_path(
    row: IndexRow,
    *,
    base: Path,
    root: Path,
    preferred_rel: str | None,
) -> Path | None:
    rel_parts = safe_rel_parts(row.rel, allow_empty=True)
    if rel_parts is None:
        return None
    if rel_parts or is_jsonl_name(base.name):
        candidate = base.joinpath(*rel_parts)
        return candidate if is_stat_inside(candidate, root, want_dir=False) else None
    return pick_best_jsonl_in_dir(
        base,
        root=root,
        provider=row.provider,
        uid=row.uid,
        preferred_rel=preferred_rel,
    )


def _lookup_in_index(
    session_id: str,
    *,
    config: ArchiveConfig,
    provider_hint: str | None,
    preferred_rel: str | None,
    origin: Path | None,
    rows: list[IndexRow],
    include_attachments: bool = False,
) -> ArchiveMatch | Group | None:
    if not rows:
        return None
    check_unique_provider(
        session_id,
        (row.provider for row in rows),
        provider_hint=provider_hint,
        include_attachments=include_attachments,
    )

    grouped: dict[tuple[str, str], list[tuple[tuple[int, str], IndexRow]]] = {}
    for row in rows:
        rank = rank_rel(
            _indexed_rel(row),
            provider=row.provider,
            uid=row.uid,
            preferred_rel=preferred_rel,
        )
        if rank is not None:
            grouped.setdefault((row.remote_key, row.provider), []).append((rank, row))

    candidates = []
    for group in grouped.values():
        group.sort(key=lambda item: item[0])
        candidates.append(group[0][1])
    candidates.sort(key=lambda row: row.mtime, reverse=True)
    for _, same_time in groupby(candidates, key=lambda row: row.mtime):
        choices: list[tuple[int, IndexRow, Group | None]] = []
        for row in same_time:
            if not row.format:
                choices.append((_version_rank(row.remote_key), row, None))
                continue
            packed = load_group(config, row, include_attachments=include_attachments)
            source = packed.indexed.source
            if origin is None or Path(source.origin) == origin:
                choices.append((source.version, row, packed))
        if not choices:
            continue
        version, row, selected = max(choices, key=lambda item: item[0])
        tied = [r.remote_key for v, r, _ in choices if v == version]
        if len(tied) > 1:
            raise SessionViewError(
                {"uid": session_id, "version": version, "batches": tied}
            )
        if selected is not None or include_attachments:
            return selected
        base = _archive_base(row, config.archive_dir)
        if base is None:
            break
        for _, candidate in grouped[row.remote_key, row.provider]:
            resolved = _resolve_row_path(
                candidate,
                base=base,
                root=config.archive_dir or base,
                preferred_rel=preferred_rel,
            )
            if resolved is not None:
                if any(
                    resolved == other_base / other.rel
                    or (not other.rel and resolved.is_relative_to(other_base))
                    for other in candidates
                    if not other.format
                    and other.remote_key != row.remote_key
                    and (other_base := _archive_base(other, config.archive_dir))
                ):
                    break
                return ArchiveMatch(
                    path=resolved, provider=view_provider_name(row.provider)
                )
        break
    else:
        single = next((r for r in rows if not r.format and not r.rel), None)
        if single is None:
            raise SessionViewError(
                f"archived session {session_id!r} has no readable full JSONL transcript "
                f"in {config.archive_index}"
            )
        row = single
    is_abs, _ = _strip_remote_prefix(row.remote_key)
    if not is_abs and config.archive_dir is None:
        raise SessionViewError(
            f"session {session_id!r} is in archive index ({row.remote_key}) "
            f"but no archive directory is configured; set --archive-dir, "
            f"{ARCHIVE_DIR_ENV}, or transcriptArchive.dir"
        )
    where = (
        f"under {config.archive_dir}"
        if config.archive_dir is not None
        else "at its indexed path"
    )
    raise SessionViewError(
        f"archived transcript for session {session_id!r} ({row.remote_key}) "
        f"was not found {where}"
    )


def resolve_archived_attachments(
    session_id: str, config: ArchiveConfig
) -> tuple[Member, ...]:
    if config.archive_index is None or not UUID_RE.fullmatch(session_id):
        raise SessionViewError({"pack1": session_id})
    rows = read_index(config.archive_index, (session_id,)).rows(session_id, None)
    selected = _lookup_in_index(
        session_id,
        rows=rows,
        config=config,
        provider_hint=None,
        preferred_rel=None,
        origin=None,
        include_attachments=True,
    )
    if not isinstance(selected, Group):
        raise SessionViewError({"pack1": session_id})
    return selected.attachments()


def resolve_archived_for_session_id(
    session_id: str,
    config: ArchiveConfig,
    *,
    provider_hint: str | None = None,
    preferred_rel: str | None = None,
    origin: Path | None = None,
    index: IndexMatches | None = None,
) -> ArchiveMatch | None:
    """Resolve an archived transcript for session_id using index first, else archive_dir."""
    if not config.enabled or not session_id:
        return None
    if config.archive_index is not None:
        matches = index or read_index(config.archive_index, (session_id,))
        selected = _lookup_in_index(
            session_id,
            rows=matches.rows(session_id, provider_hint),
            config=config,
            provider_hint=provider_hint,
            preferred_rel=preferred_rel,
            origin=origin,
        )
        if isinstance(selected, Group):
            return selected.indexed.match(config)
        return selected
    assert config.archive_dir is not None
    return lookup_in_archive_dir(
        session_id,
        archive_dir=config.archive_dir,
        provider_hint=provider_hint,
        preferred_rel=preferred_rel,
    )


def resolve_archived_for_path(
    file_path: Path,
    config: ArchiveConfig,
    *,
    index: IndexMatches | None = None,
) -> ArchiveMatch | None:
    """Resolve an archived transcript for a missing local transcript path."""
    if not config.enabled:
        return None
    file_path = Path(os.path.abspath(file_path))
    session_id, provider_hint, preferred_rel = extract_path_query(file_path)
    if file_path.name == "transcript.jsonl" and provider_hint == "antigravity":
        raise SessionViewError(
            "compact Antigravity transcript.jsonl rejected; "
            "pass transcript_full.jsonl instead"
        )
    if session_id is None:
        return None
    return resolve_archived_for_session_id(
        session_id,
        config,
        provider_hint=provider_hint,
        preferred_rel=preferred_rel,
        origin=file_path,
        index=index,
    )
