"""Archive directory traversal and ranking helpers for session views (stdlib only)."""

from __future__ import annotations

import os
import stat
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

from agentkit.agent._errors import SessionViewError
from agentkit.agent._view_archive_config import (
    ArchiveMatch,
    is_jsonl_name,
    view_provider_name,
)

KNOWN_PROVIDERS = ("antigravity", "claude", "codex")


def safe_rel_parts(raw: str, *, allow_empty: bool = False) -> tuple[str, ...] | None:
    """Split a safe relative POSIX path without NUL, backslashes, or traversal."""
    if "\0" in raw or "\\" in raw or raw.startswith("/"):
        return None
    stripped = raw.strip("/")
    if not stripped:
        return () if allow_empty else None
    parts = tuple(stripped.split("/"))
    if any(part in {"", ".", ".."} for part in parts):
        return None
    return parts


def check_unique_provider(
    session_id: str,
    providers: Iterable[str],
    *,
    provider_hint: str | None,
    include_attachments: bool = False,
) -> None:
    """Raise SessionViewError when an unqualified lookup matches multiple providers."""
    unique = sorted({provider for provider in providers if provider})
    if provider_hint is None and len(unique) > 1:
        if include_attachments:
            raise SessionViewError({"uid": session_id, "providers": unique})
        raise SessionViewError(
            f"archived session {session_id!r} matched multiple providers "
            f"({', '.join(unique)}); pass a provider-qualified path"
        )


def _is_compact_agy_file(provider: str, rel: str) -> bool:
    return provider == "antigravity" and PurePosixPath(rel).name == "transcript.jsonl"


def _subagent_preferred(preferred_rel: str | None) -> bool:
    return preferred_rel is not None and preferred_rel.startswith("subagents/")


def rank_rel(
    rel: str,
    *,
    provider: str,
    uid: str,
    preferred_rel: str | None,
) -> tuple[int, str] | None:
    """Rank a relative transcript path for single-target archive lookup."""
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


def is_stat_inside(candidate: Path, root: Path | None, *, want_dir: bool) -> bool:
    """Check that candidate exists with the expected file mode and resolves inside root."""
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


def pick_best_jsonl_in_dir(
    session_dir: Path,
    *,
    root: Path | None,
    provider: str,
    uid: str,
    preferred_rel: str | None,
) -> Path | None:
    """Return the highest-ranked matching transcript under session_dir."""
    if not is_stat_inside(session_dir, root, want_dir=True):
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
                if not is_stat_inside(entry_path, root, want_dir=False):
                    continue
                rank = rank_rel(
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


def _discover_provider_dirs(
    archive_dir: Path, provider_hint: str | None
) -> list[tuple[str, Path]]:
    wanted = (provider_hint,) if provider_hint is not None else KNOWN_PROVIDERS
    found: list[tuple[str, Path]] = []
    seen: set[Path] = set()

    def _scan_root(base: Path) -> None:
        for prov in wanted:
            cand = base / prov
            if cand not in seen and is_stat_inside(cand, archive_dir, want_dir=True):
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
        picked = pick_best_jsonl_in_dir(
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
            if is_stat_inside(single, root, want_dir=False):
                return single
    return None


def lookup_in_archive_dir(
    session_id: str,
    *,
    archive_dir: Path,
    provider_hint: str | None,
    preferred_rel: str | None,
) -> ArchiveMatch | None:
    """Resolve one target stream for session_id directly from archive_dir."""
    if not archive_dir.is_dir():
        raise SessionViewError(f"archive directory not found: {archive_dir}")
    if safe_rel_parts(session_id) != (session_id,):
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
    check_unique_provider(session_id, provider_matches, provider_hint=provider_hint)
    prov, (_, matched_path) = next(iter(provider_matches.items()))
    return ArchiveMatch(path=matched_path, provider=view_provider_name(prov))
