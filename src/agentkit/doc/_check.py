"""Deterministic OKF v0.2 conformance checker for standalone doc repositories."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from agentkit.doc._types import (
    RESERVED_FILENAMES,
    CheckIssue,
    RepoCheckResult,
    RepoConfig,
    ValidationError,
)
from agentkit.doc._yaml import parse_yaml_mapping, split_frontmatter

_FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})")
_FOOTNOTE_DEF_RE = re.compile(r"^\[\^([^\]\s]+)\]:", flags=re.MULTILINE)
_FOOTNOTE_REF_RE = re.compile(r"\[\^([^\]\s]+)\](?!:)")
_REF_LINK_DEF_RE = re.compile(
    r"^[ ]{0,3}\[(?!\^)([^\]\n]+)\]:[ \t]*(.+)$", flags=re.MULTILINE
)
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _iter_markdown_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        base = Path(dirpath)
        for name in sorted(filenames):
            if not name.startswith(".") and name.endswith(".md"):
                found.append(base / name)
    found.sort(key=lambda p: p.relative_to(root).as_posix())
    return found


def _strip_inline_code(line: str) -> str:
    out: list[str] = []
    idx = 0
    length = len(line)
    while idx < length:
        if line[idx] == "\\":
            out.append(line[idx : idx + 2])
            idx += 2
            continue
        if line[idx] == "`":
            end = idx
            while end < length and line[end] == "`":
                end += 1
            ticks = line[idx:end]
            close = line.find(ticks, end)
            if close != -1:
                out.append(" " * (close + len(ticks) - idx))
                idx = close + len(ticks)
                continue
            out.append(ticks)
            idx = end
            continue
        out.append(line[idx])
        idx += 1
    return "".join(out)


def _strip_code(body: str) -> str:
    cleaned: list[str] = []
    fence_char: str | None = None
    fence_len = 0
    for line in body.split("\n"):
        if fence_char is None:
            match = _FENCE_OPEN_RE.match(line)
            if match is not None:
                marker = match.group(1)
                if marker[0] == "~" or "`" not in line[match.end() :]:
                    fence_char = marker[0]
                    fence_len = len(marker)
                    cleaned.append("")
                    continue
            cleaned.append(_strip_inline_code(line))
        else:
            stripped = line.lstrip(" ")
            indent = len(line) - len(stripped)
            if (
                indent <= 3
                and stripped.startswith(fence_char * fence_len)
                and stripped.rstrip(" \t").strip(fence_char) == ""
            ):
                fence_char = None
                fence_len = 0
            cleaned.append("")
    return "\n".join(cleaned)


def _parse_link_destination(text: str, start: int) -> tuple[str | None, int]:
    idx = start
    length = len(text)
    while idx < length and text[idx] in " \t\n":
        idx += 1
    if idx >= length:
        return None, idx
    if text[idx] == "<":
        end = idx + 1
        while end < length:
            if text[end] == "\\":
                end += 2
                continue
            if text[end] == ">":
                dest = text[idx + 1 : end]
                close = text.find(")", end + 1)
                return dest, (close + 1 if close != -1 else end + 1)
            if text[end] == "\n":
                return None, end
            end += 1
        return None, length

    buf: list[str] = []
    depth = 0
    while idx < length:
        ch = text[idx]
        if ch == "\\" and idx + 1 < length:
            buf.append(text[idx + 1])
            idx += 2
            continue
        if ch == "(":
            depth += 1
            buf.append(ch)
            idx += 1
            continue
        if ch == ")":
            if depth == 0:
                return "".join(buf), idx + 1
            depth -= 1
            buf.append(ch)
            idx += 1
            continue
        if ch in " \t\n":
            dest = "".join(buf)
            while idx < length and text[idx] != ")":
                if text[idx] == "\\" and idx + 1 < length:
                    idx += 2
                    continue
                if text[idx] in ('"', "'"):
                    quote = text[idx]
                    idx += 1
                    while idx < length and text[idx] != quote:
                        if text[idx] == "\\" and idx + 1 < length:
                            idx += 2
                            continue
                        idx += 1
                idx += 1
            return dest, (idx + 1 if idx < length else length)
        buf.append(ch)
        idx += 1
    return None, length


def _extract_markdown_links(stripped_body: str) -> Iterator[str]:
    idx = 0
    length = len(stripped_body)
    while idx < length:
        ch = stripped_body[idx]
        if ch == "\\":
            idx += 2
            continue
        if ch == "[":
            if idx + 1 < length and stripped_body[idx + 1] == "^":
                idx += 1
                continue
            bracket_depth = 1
            pos = idx + 1
            while pos < length and bracket_depth > 0:
                if stripped_body[pos] == "\\":
                    pos += 2
                    continue
                if stripped_body[pos] == "[":
                    bracket_depth += 1
                elif stripped_body[pos] == "]":
                    bracket_depth -= 1
                pos += 1
            if bracket_depth == 0 and pos < length and stripped_body[pos] == "(":
                dest, next_idx = _parse_link_destination(stripped_body, pos + 1)
                if dest is not None:
                    yield dest
                idx = next_idx
                continue
        idx += 1

    for match in _REF_LINK_DEF_RE.finditer(stripped_body):
        raw = match.group(2).strip()
        if not raw:
            continue
        if raw.startswith("<"):
            end = raw.find(">")
            if end != -1:
                yield raw[1:end]
        else:
            yield raw.split()[0]


def _check_internal_links(
    rel_path: str,
    page_path: Path,
    repo_root: Path,
    stripped_body: str,
    issues: list[CheckIssue],
) -> None:
    for raw_target in _extract_markdown_links(stripped_body):
        target = raw_target.strip()
        if not target or target.startswith(("#", "//")):
            continue
        if _URI_SCHEME_RE.match(target):
            continue
        clean = target.split("#", 1)[0].split("?", 1)[0]
        if not clean:
            continue
        decoded = unquote(clean)
        expect_dir = decoded.endswith("/")
        if decoded.startswith("/"):
            candidate = repo_root / decoded.lstrip("/")
        else:
            candidate = page_path.parent / decoded
        resolved = candidate.resolve(strict=False)
        exists = resolved.is_relative_to(repo_root) and (
            resolved.is_dir() if expect_dir else resolved.exists()
        )
        if not exists:
            issues.append(
                CheckIssue(
                    file=rel_path,
                    code="broken_link",
                    message=f"broken internal link: {raw_target}",
                )
            )


def _check_sources_and_footnotes(
    rel_path: str,
    frontmatter: dict[str, Any],
    stripped_body: str,
    issues: list[CheckIssue],
) -> None:
    source_ids: list[str] = []
    seen_source_ids: set[str] = set()
    sources = frontmatter.get("sources")
    if sources is not None:
        if not isinstance(sources, list):
            issues.append(
                CheckIssue(
                    file=rel_path,
                    code="invalid_sources",
                    message="frontmatter 'sources' must be a list",
                )
            )
        else:
            for idx, entry in enumerate(sources):
                if not isinstance(entry, dict):
                    issues.append(
                        CheckIssue(
                            file=rel_path,
                            code="invalid_sources",
                            message=f"sources[{idx}] must be a mapping",
                        )
                    )
                    continue
                resource = entry.get("resource")
                if not isinstance(resource, str) or not resource.strip():
                    issues.append(
                        CheckIssue(
                            file=rel_path,
                            code="missing_source_resource",
                            message=f"sources[{idx}] missing non-empty 'resource'",
                        )
                    )
                if "id" in entry:
                    sid = entry["id"]
                    if not isinstance(sid, str) or not sid.strip():
                        issues.append(
                            CheckIssue(
                                file=rel_path,
                                code="invalid_source_id",
                                message=f"sources[{idx}].id must be a non-empty string",
                            )
                        )
                    else:
                        sid = sid.strip()
                        if sid in seen_source_ids:
                            issues.append(
                                CheckIssue(
                                    file=rel_path,
                                    code="duplicate_source_id",
                                    message=f"duplicate sources[].id: {sid!r}",
                                )
                            )
                        else:
                            seen_source_ids.add(sid)
                            source_ids.append(sid)

    def_ids: set[str] = set()
    for match in _FOOTNOTE_DEF_RE.finditer(stripped_body):
        label = match.group(1)
        if label in def_ids:
            issues.append(
                CheckIssue(
                    file=rel_path,
                    code="duplicate_footnote_definition",
                    message=f"duplicate footnote definition: [^{label}]",
                )
            )
        def_ids.add(label)

    ref_ids = {match.group(1) for match in _FOOTNOTE_REF_RE.finditer(stripped_body)}

    for sid in source_ids:
        if sid not in ref_ids:
            issues.append(
                CheckIssue(
                    file=rel_path,
                    code="uncited_source",
                    message=f"sources[].id {sid!r} is not cited in body footnotes",
                )
            )
        if sid not in def_ids:
            issues.append(
                CheckIssue(
                    file=rel_path,
                    code="missing_footnote_definition",
                    message=f"sources[].id {sid!r} is missing a body footnote definition",
                )
            )

    for label in sorted(ref_ids - seen_source_ids):
        issues.append(
            CheckIssue(
                file=rel_path,
                code="unknown_footnote_source",
                message=f"body footnote [^{label}] has no matching sources[].id",
            )
        )

    for label in sorted(ref_ids - def_ids):
        if label in seen_source_ids:
            continue
        issues.append(
            CheckIssue(
                file=rel_path,
                code="missing_footnote_definition",
                message=f"body footnote [^{label}] is missing a footnote definition",
            )
        )

    for label in sorted(def_ids - seen_source_ids):
        issues.append(
            CheckIssue(
                file=rel_path,
                code="unknown_footnote_definition",
                message=f"footnote definition [^{label}] has no matching sources[].id",
            )
        )

    for label in sorted(def_ids - ref_ids):
        if label in seen_source_ids:
            continue
        issues.append(
            CheckIssue(
                file=rel_path,
                code="unused_footnote_definition",
                message=f"footnote definition [^{label}] is never referenced in body",
            )
        )


def _check_file(page_path: Path, repo_root: Path, issues: list[CheckIssue]) -> None:
    rel_path = page_path.relative_to(repo_root).as_posix()
    try:
        raw = page_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        issues.append(
            CheckIssue(
                file=rel_path,
                code="unreadable_file",
                message=f"cannot read UTF-8 Markdown: {exc}",
            )
        )
        return

    try:
        fm_text, body = split_frontmatter(raw)
    except ValidationError as exc:
        issues.append(
            CheckIssue(file=rel_path, code="invalid_frontmatter", message=str(exc))
        )
        return

    stripped_body = _strip_code(body)
    is_reserved = page_path.name in RESERVED_FILENAMES
    is_root_index = rel_path == "index.md"

    if is_reserved:
        if fm_text is not None:
            if not is_root_index:
                issues.append(
                    CheckIssue(
                        file=rel_path,
                        code="unexpected_frontmatter",
                        message=f"reserved file {page_path.name} must not have YAML frontmatter",
                    )
                )
            else:
                try:
                    fm = parse_yaml_mapping(fm_text)
                except ValidationError as exc:
                    issues.append(
                        CheckIssue(
                            file=rel_path, code="invalid_frontmatter", message=str(exc)
                        )
                    )
                else:
                    extra = sorted(set(fm.keys()) - {"okf_version"})
                    if extra:
                        issues.append(
                            CheckIssue(
                                file=rel_path,
                                code="invalid_index_frontmatter",
                                message=f"root index.md frontmatter may only set 'okf_version'; found {', '.join(extra)}",
                            )
                        )
                    elif "okf_version" in fm and (
                        not isinstance(fm["okf_version"], str)
                        or not fm["okf_version"].strip()
                    ):
                        issues.append(
                            CheckIssue(
                                file=rel_path,
                                code="invalid_index_frontmatter",
                                message="root index.md 'okf_version' must be a non-empty string",
                            )
                        )
        _check_internal_links(rel_path, page_path, repo_root, stripped_body, issues)
        return

    if fm_text is None:
        issues.append(
            CheckIssue(
                file=rel_path,
                code="missing_frontmatter",
                message="non-reserved page must start with YAML frontmatter",
            )
        )
        _check_internal_links(rel_path, page_path, repo_root, stripped_body, issues)
        return

    try:
        frontmatter = parse_yaml_mapping(fm_text)
    except ValidationError as exc:
        issues.append(
            CheckIssue(file=rel_path, code="invalid_frontmatter", message=str(exc))
        )
        _check_internal_links(rel_path, page_path, repo_root, stripped_body, issues)
        return

    page_type = frontmatter.get("type")
    if not isinstance(page_type, str) or not page_type.strip():
        issues.append(
            CheckIssue(
                file=rel_path,
                code="missing_type",
                message="frontmatter must define a non-empty 'type' string",
            )
        )

    description = frontmatter.get("description")
    if not isinstance(description, str) or not description.strip():
        issues.append(
            CheckIssue(
                file=rel_path,
                code="missing_description",
                message="non-reserved page must define a non-empty 'description' string",
            )
        )

    _check_sources_and_footnotes(rel_path, frontmatter, stripped_body, issues)
    _check_internal_links(rel_path, page_path, repo_root, stripped_body, issues)


def check_directory(root: Path, *, repo_name: str = "") -> RepoCheckResult:
    """Run deterministic OKF v0.2 checks across all Markdown files under root."""
    if not root.is_dir():
        raise ValidationError(f"documentation repository directory not found: {root}")
    repo_root = root.resolve()
    files = _iter_markdown_files(repo_root)
    issues: list[CheckIssue] = []
    for page_path in files:
        _check_file(page_path, repo_root, issues)
    return RepoCheckResult(
        repo=repo_name or repo_root.name,
        path=repo_root,
        checked_files=len(files),
        issues=tuple(issues),
    )


def check_repo(repo: RepoConfig) -> RepoCheckResult:
    """Run deterministic OKF v0.2 checks on one configured repository."""
    return check_directory(repo.path, repo_name=repo.name)
