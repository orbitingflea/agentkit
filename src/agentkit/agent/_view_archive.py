"""External transcript archive index and directory lookup for session views (stdlib only)."""

from __future__ import annotations

import os
import re
import stat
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
from agentkit.agent._view_archive_index import IndexMatches, IndexRow, read_index
from agentkit.agent._view_archive_pack import Group, Member, load_group

_KNOWN_PROVIDERS = ("antigravity", "claude", "codex")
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


def _safe_rel_parts(raw: str, *, allow_empty: bool = False) -> tuple[str, ...] | None:
    if "\0" in raw or "\\" in raw or raw.startswith("/"):
        return None
    stripped = raw.strip("/")
    if not stripped:
        return () if allow_empty else None
    parts = tuple(stripped.split("/"))
    if any(part in {"", ".", ".."} for part in parts):
        return None
    return parts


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


def _is_compact_agy_file(provider: str, rel: str) -> bool:
    return provider == "antigravity" and PurePosixPath(rel).name == "transcript.jsonl"


def _subagent_preferred(preferred_rel: str | None) -> bool:
    return preferred_rel is not None and preferred_rel.startswith("subagents/")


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


def _rank_rel(
    rel: str,
    *,
    provider: str,
    uid: str,
    preferred_rel: str | None,
) -> tuple[int, str] | None:
    if not rel:
        return (6, "")
    if not is_jsonl_name(rel) or _is_compact_agy_file(provider, rel):
        return None
    posix = PurePosixPath(rel)
    name = posix.name
    is_top = len(posix.parts) == 1

    if "subagents" in posix.parts:
        child = "/".join(posix.parts[posix.parts.index("subagents") :])
        return (0, rel) if child == preferred_rel else None
    if _subagent_preferred(preferred_rel):
        return None

    if preferred_rel is not None and (
        rel == preferred_rel
        or rel.endswith(f"/{preferred_rel}")
        or name == preferred_rel
    ):
        return (0, rel)

    if provider in {"antigravity", ""} and name == "transcript_full.jsonl":
        return (1, rel)

    uid_low = uid.lower()
    name_low = name.lower()
    if is_top and (
        name_low in {f"{uid_low}.jsonl", f"{uid_low}.ndjson"}
        or (name_low.startswith("rollout-") and uid_low in name_low)
    ):
        return (2, rel)

    if is_top and provider == "" and name == "transcript.jsonl":
        return (5, rel)
    if is_top:
        return (3, rel)
    return (4, rel)


def _is_stat_inside(candidate: Path, root: Path | None, *, want_dir: bool) -> bool:
    try:
        st = os.stat(candidate)
    except OSError:
        return False
    mode_ok = stat.S_ISDIR(st.st_mode) if want_dir else stat.S_ISREG(st.st_mode)
    if not mode_ok:
        return False
    if root is None:
        return True
    try:
        return candidate.resolve().is_relative_to(root.resolve())
    except OSError:
        return False


def _pick_best_jsonl_in_dir(
    session_dir: Path,
    *,
    root: Path | None,
    provider: str,
    uid: str,
    preferred_rel: str | None,
) -> Path | None:
    if not _is_stat_inside(session_dir, root, want_dir=True):
        return None
    candidates: list[tuple[tuple[int, str], Path]] = []

    def _visit(base: Path, prefix: tuple[str, ...], depth: int) -> None:
        try:
            entries = sorted(os.scandir(base), key=lambda e: e.name)
        except OSError:
            return
        for entry in entries:
            rel_parts = (*prefix, entry.name)
            rel = "/".join(rel_parts)
            entry_path = Path(entry.path)
            if entry.is_file(follow_symlinks=True):
                if not _is_stat_inside(entry_path, root, want_dir=False):
                    continue
                rank = _rank_rel(
                    rel, provider=provider, uid=uid, preferred_rel=preferred_rel
                )
                if rank is not None:
                    candidates.append((rank, entry_path))
            elif depth < 3 and entry.is_dir(follow_symlinks=False):
                _visit(entry_path, rel_parts, depth + 1)

    _visit(session_dir, (), 0)
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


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

    key_parts = _safe_rel_parts(body)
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
    rel_parts = _safe_rel_parts(row.rel, allow_empty=True)
    if rel_parts is None:
        return None
    if rel_parts or is_jsonl_name(base.name):
        candidate = base.joinpath(*rel_parts)
        return candidate if _is_stat_inside(candidate, root, want_dir=False) else None
    return _pick_best_jsonl_in_dir(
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

    providers = sorted({row.provider for row in rows if row.provider})
    if provider_hint is None and len(providers) > 1:
        if include_attachments:
            raise SessionViewError({"uid": session_id, "providers": providers})
        raise SessionViewError(
            f"archived session {session_id!r} matched multiple providers "
            f"({', '.join(providers)}); pass a provider-qualified path"
        )

    grouped: dict[tuple[str, str], list[tuple[tuple[int, str], IndexRow]]] = {}
    for row in rows:
        rank = _rank_rel(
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


def _discover_provider_dirs(
    archive_dir: Path, provider_hint: str | None
) -> list[tuple[str, Path]]:
    wanted = (provider_hint,) if provider_hint is not None else _KNOWN_PROVIDERS
    found: list[tuple[str, Path]] = []
    seen: set[Path] = set()

    def _scan_root(base: Path) -> None:
        for prov in wanted:
            cand = base / prov
            if cand not in seen and _is_stat_inside(cand, archive_dir, want_dir=True):
                seen.add(cand)
                found.append((prov, cand))

    _scan_root(archive_dir)
    if not found:
        try:
            subdirs = sorted(os.scandir(archive_dir), key=lambda e: e.name)
        except OSError:
            subdirs = []
        for entry in subdirs:
            if entry.is_dir(follow_symlinks=False):
                _scan_root(Path(entry.path))
    return found


def _pick_session_in_parent(
    parent_dir: Path,
    *,
    root: Path,
    provider: str,
    session_id: str,
    preferred_rel: str | None,
) -> Path | None:
    session_dirs: list[tuple[int, Path]] = []
    try:
        entries = list(os.scandir(parent_dir))
    except OSError:
        entries = []
    prefix = f"{session_id}__v"
    for entry in entries:
        if not entry.is_dir(follow_symlinks=False):
            continue
        if entry.name == session_id:
            session_dirs.append((1, Path(entry.path)))
        elif entry.name.startswith(prefix) and entry.name[len(prefix) :].isdigit():
            session_dirs.append((int(entry.name[len(prefix) :]), Path(entry.path)))
    for _, sdir in sorted(session_dirs, key=lambda item: item[0], reverse=True):
        picked = _pick_best_jsonl_in_dir(
            sdir,
            root=root,
            provider=provider,
            uid=session_id,
            preferred_rel=preferred_rel,
        )
        if picked is not None:
            return picked
    if not _subagent_preferred(preferred_rel):
        for suffix in (".jsonl", ".ndjson"):
            single = parent_dir / f"{session_id}{suffix}"
            if _is_stat_inside(single, root, want_dir=False):
                return single
    return None


def _lookup_in_archive_dir(
    session_id: str,
    *,
    archive_dir: Path,
    provider_hint: str | None,
    preferred_rel: str | None,
) -> ArchiveMatch | None:
    if not archive_dir.is_dir():
        raise SessionViewError(f"archive directory not found: {archive_dir}")
    if _safe_rel_parts(session_id) != (session_id,):
        return None

    direct_pick = _pick_session_in_parent(
        archive_dir,
        root=archive_dir,
        provider=provider_hint or "",
        session_id=session_id,
        preferred_rel=preferred_rel,
    )
    if direct_pick is not None:
        return ArchiveMatch(
            path=direct_pick, provider=view_provider_name(provider_hint)
        )

    provider_matches: dict[str, tuple[str, Path]] = {}
    for prov, prov_dir in _discover_provider_dirs(archive_dir, provider_hint):
        try:
            date_dirs = sorted(
                (e for e in os.scandir(prov_dir) if e.is_dir(follow_symlinks=False)),
                key=lambda e: e.name,
                reverse=True,
            )
        except OSError:
            continue
        for date_entry in date_dirs:
            picked = _pick_session_in_parent(
                Path(date_entry.path),
                root=archive_dir,
                provider=prov,
                session_id=session_id,
                preferred_rel=preferred_rel,
            )
            if picked is not None:
                prev = provider_matches.get(prov)
                if prev is None or date_entry.name > prev[0]:
                    provider_matches[prov] = (date_entry.name, picked)
                break

    if not provider_matches:
        return None
    if provider_hint is None and len(provider_matches) > 1:
        provs = ", ".join(sorted(provider_matches))
        raise SessionViewError(
            f"archived session {session_id!r} matched multiple providers ({provs}); "
            f"pass a provider-qualified path"
        )
    prov, (_, matched_path) = next(iter(provider_matches.items()))
    return ArchiveMatch(path=matched_path, provider=view_provider_name(prov))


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
    return _lookup_in_archive_dir(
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
