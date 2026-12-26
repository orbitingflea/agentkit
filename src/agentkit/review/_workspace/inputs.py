"""Input and attachment validation and single-pass resolution for PREPARE."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from agentkit.review import (
    ATTACHMENTS_ROOT,
    Attachment,
    AttachmentInput,
    GitTarget,
    InputError,
    ReviewTarget,
)
from agentkit.review._git import RepoInfo, discover_repo, merge_base, resolve_commit

ATTACHMENT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


@dataclass(frozen=True, slots=True)
class GitSource:
    """Resolved git repository layout and pinned commit SHAs for one run."""

    repo: RepoInfo
    base_commit: str
    head_commit: str
    diff_base: str


@dataclass(frozen=True, slots=True)
class PathSource:
    """Resolved plain host file or directory target."""

    real_path: Path


@dataclass(frozen=True, slots=True)
class ResolvedAttachment:
    """Validated attachment virtual mount and resolved path or UTF-8 text."""

    mount: PurePosixPath
    source: Path | str
    inspect: bool


@dataclass(frozen=True, slots=True)
class ResolvedInputs:
    """All validated, resolved inputs for one run before any disk writes."""

    source: GitSource | PathSource
    attachments: Mapping[str, ResolvedAttachment]
    input_roots: frozenset[Path]
    raw_input_paths: tuple[Path, ...]


def validate_attachment_name(name: str) -> PurePosixPath:
    """Validate one attachment key and return its /attachments/<name> target."""
    if not ATTACHMENT_NAME_RE.fullmatch(name):
        raise InputError(f"invalid attachment name {name!r}")
    return ATTACHMENTS_ROOT / name


def _unwrap_attachment(raw: AttachmentInput) -> tuple[Path | str, bool]:
    if isinstance(raw, Attachment):
        if not isinstance(raw.inspect, bool):
            raise InputError("Attachment.inspect must be a bool")
        if not isinstance(raw.content, (Path, str)):
            raise InputError("Attachment.content must be a Path or str")
        return raw.content, raw.inspect
    if not isinstance(raw, (Path, str)):
        raise InputError("attachment value must be a Path, str, or Attachment")
    return raw, False


def repo_roots(info: RepoInfo) -> tuple[Path, ...]:
    """Return the boundary root paths for a discovered git repository."""
    if info.work_tree is not None:
        return (info.given, info.git_dir, info.common_dir, info.work_tree)
    return (info.given, info.git_dir, info.common_dir)


def _stat_real(raw: Path, label: str) -> Path:
    try:
        return Path(os.path.realpath(raw, strict=True))
    except FileNotFoundError as exc:
        raise InputError(f"{label} does not exist: {raw}") from exc
    except OSError as exc:
        raise InputError(f"cannot stat {label} {raw}: {exc}") from exc


def resolve_inputs(
    target: ReviewTarget,
    attachments: Mapping[str, AttachmentInput],
) -> ResolvedInputs:
    """Validate and resolve target commits/paths and attachments once without writes."""
    seen_folded: dict[str, str] = {}
    resolved_atts: dict[str, ResolvedAttachment] = {}
    input_roots: set[Path] = set()
    raw_paths: list[Path] = []
    for name in sorted(attachments):
        mp = validate_attachment_name(name)
        folded = name.casefold()
        if folded in seen_folded:
            raise InputError(
                f"attachment names {seen_folded[folded]!r} and {name!r} collide"
            )
        seen_folded[folded] = name
        src, inspect = _unwrap_attachment(attachments[name])
        if isinstance(src, Path):
            raw_paths.append(src)
            real_s = _stat_real(src, "attachment path")
            input_roots.add(real_s)
            resolved_src: Path | str = real_s
        else:
            try:
                src.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise InputError(
                    f"attachment {name!r} text is not valid UTF-8"
                ) from exc
            resolved_src = src
        resolved_atts[name] = ResolvedAttachment(
            mount=mp, source=resolved_src, inspect=inspect
        )

    if isinstance(target, GitTarget):
        raw_paths.append(target.repo)
        repo = discover_repo(target.repo)
        base_commit = resolve_commit(repo.git_dir, target.base)
        head_commit = resolve_commit(repo.git_dir, target.head)
        diff_base = merge_base(repo.git_dir, base_commit, head_commit)
        git_paths = repo_roots(repo)
        input_roots.update(git_paths)
        raw_paths.extend(git_paths)
        source: GitSource | PathSource = GitSource(
            repo=repo,
            base_commit=base_commit,
            head_commit=head_commit,
            diff_base=diff_base,
        )
    else:
        raw_paths.append(target.path)
        if target.project_file is not None:
            raw_paths.append(target.project_file)
        real_path = _stat_real(target.path, "path")
        input_roots.add(real_path)
        source = PathSource(real_path=real_path)

    return ResolvedInputs(
        source=source,
        attachments=MappingProxyType(resolved_atts),
        input_roots=frozenset(input_roots),
        raw_input_paths=tuple(raw_paths),
    )
