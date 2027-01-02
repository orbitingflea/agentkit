"""Deterministic OKF v0.2 lint checks for standalone documentation repositories."""

from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from agentkit.doc._config import RepoConfig
from agentkit.doc._git import ensure_git_repo, list_markdown_files

RESERVED_FILENAMES = frozenset({"index.md", "log.md"})
_BLOCK_MARKERS = frozenset({"", "|", ">", "|-", ">-", "|+", ">+"})
_NULL_LIKE = frozenset({"null", "~", "[]", "{}"})
_FENCE_OPEN_RE = re.compile(r"^[ \t]*(?:>[ \t]*|[-*+][ \t]+)?(`{3,}(?=[^`]*$)|~{3,})")
_INLINE_CODE_RE = re.compile(r"(`+)(?!`)(?:(?!\n\n).)+?(?<!`)\1(?!`)", re.DOTALL)
_FOOTNOTE_DEF_RE = re.compile(r"^[ \t]*\[\^[^\]\s]+\]:")
_FOOTNOTE_REF_RE = re.compile(r"\[\^([^\]\s]+)\]")
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_FLOW_ID_RE = re.compile(r"""(?:^|[,{])\s*id\s*:\s*("[^"]*"|'[^']*'|[^,}\n]+)""")


@dataclass(frozen=True, slots=True)
class CheckIssue:
    """One deterministic OKF v0.2 check violation."""

    file: str
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class RepoCheckResult:
    """Deterministic OKF v0.2 check summary for one repository."""

    repo: str
    path: Path
    checked_files: int
    issues: tuple[CheckIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues


@dataclass(frozen=True, slots=True)
class _Frontmatter:
    present: bool
    closed: bool
    page_type: str | None
    description: str | None
    source_ids: tuple[str, ...]


def _unquote(raw: str) -> str:
    text = raw.strip()
    if not text:
        return ""
    if text[0] == '"':
        if match := re.match(r'^"((?:[^"\\]|\\.)*)"(?:\s+#.*)?$', text):
            return match.group(1).replace('\\"', '"').replace("\\\\", "\\").strip()
        return ""
    if text[0] == "'":
        if match := re.match(r"^'((?:[^']|'')*)'(?:\s+#.*)?$", text):
            return match.group(1).replace("''", "'").strip()
        return ""
    plain = re.sub(r"(?:^|\s+)#.*$", "", text).strip()
    if not plain or plain.lower() in _NULL_LIKE or plain[0] in ("[", "{"):
        return ""
    return plain


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _parse_source_ids(rest: str, block: list[str]) -> tuple[str, ...]:
    head = rest.strip()
    if head == "[]":
        return ()
    if head.startswith("["):
        joined = " ".join([head, *(line.strip() for line in block if line.strip())])
        return tuple(
            val for raw in _FLOW_ID_RE.findall(joined) if (val := _unquote(raw))
        )
    item_lines = [
        line for line in block if line.strip() and not line.lstrip().startswith("#")
    ]
    dash_indents = [
        _indent(line) for line in item_lines if line.lstrip().startswith("-")
    ]
    if not dash_indents:
        return ()
    item_indent = min(dash_indents)
    items: list[list[str]] = []
    for line in item_lines:
        if _indent(line) == item_indent and line.lstrip().startswith("-"):
            items.append([line])
        elif items:
            items[-1].append(line)

    ids: list[str] = []
    for item in items:
        first_body = item[0].lstrip()[1:].strip()
        if first_body.startswith("{"):
            joined_item = " ".join([first_body, *(s.strip() for s in item[1:])])
            if (match := _FLOW_ID_RE.search(joined_item)) and (
                val := _unquote(match.group(1))
            ):
                ids.append(val)
            continue
        key_indent: int | None = None
        if first_body:
            k, sep, v = first_body.partition(":")
            if sep:
                key_indent = _indent(item[0]) + len(item[0].lstrip()) - len(first_body)
                if k.strip() == "id":
                    if val := _unquote(v):
                        ids.append(val)
                    continue
        for sub in item[1:]:
            ind = _indent(sub)
            if key_indent is None:
                key_indent = ind
            if ind != key_indent:
                continue
            k, sep, v = sub.strip().partition(":")
            if sep and k.strip() == "id":
                if val := _unquote(v):
                    ids.append(val)
                break
    return tuple(ids)


def _extract_frontmatter(text: str) -> tuple[_Frontmatter, str]:
    normalized = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if not lines or lines[0].rstrip() != "---":
        return _Frontmatter(False, False, None, None, ()), normalized
    close_idx = next(
        (i for i in range(1, len(lines)) if lines[i].rstrip() in ("---", "...")),
        None,
    )
    if close_idx is None:
        return _Frontmatter(True, False, None, None, ()), ""

    fm_lines = lines[1:close_idx]
    body = "\n".join(lines[close_idx + 1 :])
    page_type: str | None = None
    description: str | None = None
    source_ids: tuple[str, ...] = ()

    i = 0
    while i < len(fm_lines):
        line = fm_lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or line[:1].isspace():
            i += 1
            continue
        key, sep, rest = line.partition(":")
        i += 1
        if not sep:
            continue
        key = key.strip()
        block: list[str] = []
        while i < len(fm_lines) and (
            not fm_lines[i].strip()
            or fm_lines[i][:1].isspace()
            or (key == "sources" and fm_lines[i].startswith(("-", "#")))
        ):
            block.append(fm_lines[i])
            i += 1
        if key in ("type", "description"):
            head = rest.strip()
            if head in _BLOCK_MARKERS:
                val = " ".join(s.strip() for s in block if s.strip())
            else:
                cont = [
                    s.strip()
                    for s in block
                    if s.strip() and not s.lstrip().startswith("#")
                ]
                val = _unquote(" ".join([head, *cont]))
            if key == "type":
                page_type = val or None
            else:
                description = val or None
        elif key == "sources":
            source_ids = _parse_source_ids(rest, block)

    return _Frontmatter(True, True, page_type, description, source_ids), body


def _is_fence_close(line: str, fence_char: str, fence_len: int) -> bool:
    if fence_char not in line:
        return False
    stripped = line.strip(" \t")
    if stripped.startswith(">"):
        stripped = stripped[1:].lstrip(" \t")
    return (
        len(stripped) >= fence_len
        and stripped[0] == fence_char
        and not stripped.strip(fence_char)
    )


def _strip_code(body: str) -> list[str]:
    out: list[str] = []
    fence_char = ""
    fence_len = 0
    prev_blank = True
    in_indented = False
    has_backtick = False
    for line in body.split("\n"):
        if fence_char:
            if _is_fence_close(line, fence_char, fence_len):
                fence_char = ""
                fence_len = 0
            out.append("")
            continue
        if ("```" in line or "~~~" in line) and (match := _FENCE_OPEN_RE.match(line)):
            fence_char = match.group(1)[0]
            fence_len = len(match.group(1))
            prev_blank = False
            in_indented = False
            out.append("")
            continue
        if not line.strip():
            prev_blank = True
            out.append("")
            continue
        if (prev_blank or in_indented) and line.startswith(("    ", "\t")):
            in_indented = True
            prev_blank = False
            out.append("")
            continue
        in_indented = False
        prev_blank = False
        if "`" in line:
            has_backtick = True
        out.append(line)
    if not has_backtick:
        return out
    cleaned = _INLINE_CODE_RE.sub(
        lambda m: "\n" * m.group(0).count("\n"), "\n".join(out)
    )
    return cleaned.split("\n")


def _extract_links(lines: list[str]) -> list[str]:
    targets: list[str] = []
    for line in lines:
        pos = 0
        while True:
            idx = line.find("](", pos)
            if idx < 0:
                break
            pos = idx + 2
            if "[" not in line[:idx]:
                continue
            start = pos
            while start < len(line) and line[start] in (" ", "\t"):
                start += 1
            if start >= len(line):
                continue
            if line[start] == "<":
                end = line.find(">", start + 1)
                if end < 0:
                    continue
                targets.append(line[start + 1 : end].strip())
                pos = end + 1
                continue
            depth = 0
            cur = start
            while cur < len(line):
                ch = line[cur]
                if ch == "\\" and cur + 1 < len(line):
                    cur += 2
                    continue
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    if depth == 0:
                        break
                    depth -= 1
                elif ch in (" ", "\t") and depth == 0:
                    break
                cur += 1
            if cur > start and ")" in line[cur:]:
                targets.append(line[start:cur])
    return targets


def _check_link(
    repo_root: Path,
    page_path: Path,
    raw_target: str,
    link_cache: dict[Path, bool] | None = None,
) -> str | None:
    target = raw_target.strip()
    if not target or target.startswith(("#", "//", "$")) or _SCHEME_RE.match(target):
        return None
    path_part = target.split("#", 1)[0].split("?", 1)[0]
    if not path_part:
        return None
    decoded = urllib.parse.unquote(path_part)
    if not decoded or "\0" in decoded:
        return f"broken internal link: {raw_target}"
    candidate = (
        repo_root / decoded.lstrip("/")
        if decoded.startswith("/")
        else page_path.parent / decoded
    )
    if link_cache is not None and candidate in link_cache:
        return None if link_cache[candidate] else f"broken internal link: {raw_target}"
    try:
        resolved = candidate.resolve(strict=False)
        valid = resolved.is_relative_to(repo_root) and resolved.exists()
    except (OSError, ValueError):
        valid = False
    if link_cache is not None:
        link_cache[candidate] = valid
    return None if valid else f"broken internal link: {raw_target}"


def _check_page(
    repo_root: Path,
    rel_path: str,
    link_cache: dict[Path, bool],
) -> list[CheckIssue]:
    page_path = repo_root / rel_path
    try:
        text = page_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [CheckIssue(rel_path, "unreadable_file", f"cannot read page: {exc}")]

    fm, body = _extract_frontmatter(text)
    reserved = PurePosixPath(rel_path).name in RESERVED_FILENAMES
    issues: list[CheckIssue] = []

    if fm.present and not fm.closed:
        return [
            CheckIssue(
                rel_path, "unclosed_frontmatter", "frontmatter missing closing '---'"
            )
        ]
    if not reserved:
        if not fm.present:
            issues.append(
                CheckIssue(rel_path, "missing_frontmatter", "missing YAML frontmatter")
            )
        else:
            if not fm.page_type:
                issues.append(
                    CheckIssue(
                        rel_path, "missing_type", "frontmatter missing non-empty 'type'"
                    )
                )
            if not fm.description:
                issues.append(
                    CheckIssue(
                        rel_path,
                        "missing_description",
                        "frontmatter missing non-empty 'description'",
                    )
                )

    seen_ids: set[str] = set()
    for src_id in fm.source_ids:
        if src_id in seen_ids:
            issues.append(
                CheckIssue(
                    rel_path,
                    "duplicate_source_id",
                    f"duplicate sources[].id: {src_id!r}",
                )
            )
        seen_ids.add(src_id)

    body_lines = _strip_code(body)
    footnote_text = "\n".join(_FOOTNOTE_DEF_RE.sub("", line) for line in body_lines)
    cited_ids = set(_FOOTNOTE_REF_RE.findall(footnote_text))

    for unused in sorted(seen_ids - cited_ids):
        issues.append(
            CheckIssue(
                rel_path,
                "unused_source",
                f"sources[].id {unused!r} is not cited in body",
            )
        )
    for undefined in sorted(cited_ids - seen_ids):
        issues.append(
            CheckIssue(
                rel_path,
                "undefined_footnote",
                f"footnote [^{undefined}] has no matching sources[].id",
            )
        )

    for raw_target in _extract_links(body_lines):
        if err := _check_link(repo_root, page_path, raw_target, link_cache):
            issues.append(CheckIssue(rel_path, "broken_link", err))

    return issues


def check_page(repo_root: Path, rel_path: str) -> list[CheckIssue]:
    """Run deterministic OKF v0.2 checks on one Markdown page."""
    return _check_page(repo_root, rel_path, {})


def _check_size(repo: RepoConfig, root: Path, rel_path: str) -> list[CheckIssue]:
    name = PurePosixPath(rel_path).name
    if name == "log.md":
        return []
    limit = repo.max_index_bytes if name == "index.md" else repo.max_page_bytes
    try:
        size = (root / rel_path).stat().st_size
    except OSError as exc:
        return [CheckIssue(rel_path, "unreadable_file", f"cannot stat page: {exc}")]
    if size <= limit:
        return []
    message = f"{size} bytes exceeds the {limit}-byte limit; split or shorten it"
    return [CheckIssue(rel_path, "page_too_large", message)]


def check_repo(repo: RepoConfig) -> RepoCheckResult:
    """Run OKF v0.2 and size checks across the documentation tree of one repo."""
    root = ensure_git_repo(repo.path)
    files = list_markdown_files(repo)
    issues: list[CheckIssue] = []
    link_cache: dict[Path, bool] = {}
    for rel in files:
        size_issues = _check_size(repo, root, rel)
        issues.extend(size_issues)
        if any(issue.code == "unreadable_file" for issue in size_issues):
            continue
        issues.extend(_check_page(root, rel, link_cache))
    return RepoCheckResult(
        repo=repo.name,
        path=root,
        checked_files=len(files),
        issues=tuple(issues),
    )
