"""Base-commit REVIEW.md collection and include expansion."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

from agentkit._markdown import render
from agentkit.review import ConfigFileDigest
from agentkit.review._config.values import _sha256
from agentkit.review._git import BlobTooLargeError, read_blobs

REVIEW_MD_CAP_BYTES = 20_480
REVIEW_MD_NAME = "REVIEW.md"
_SKIPPED_DIRS: frozenset[str] = frozenset(
    [
        "test",
        "tests",
        "__tests__",
        "testdata",
        "fixtures",
        "__fixtures__",
        "golden",
        "corpus",
        "snapshots",
        "__snapshots__",
        "example",
        "examples",
        "sample",
        "samples",
        "demo",
        "demos",
        "generated",
        "vendor",
        "third_party",
        "third-party",
        "thirdparty",
        "node_modules",
        "bower_components",
        "external",
        "extern",
        "deps",
        "godeps",
        "pods",
        "carthage",
        "site-packages",
        "contrib",
    ]
)
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")


def _parse_include_lines(text: str) -> tuple[list[str], dict[int, str]]:
    """Return split lines and a map of line index to `@<path>` target outside fences."""
    lines = text.splitlines()
    includes: dict[int, str] = {}
    fence_char: str | None = None
    fence_len = 0
    for idx, line in enumerate(lines):
        m = _FENCE_RE.match(line)
        if m:
            tok = m.group(1)
            if fence_char is None:
                fence_char, fence_len = tok[0], len(tok)
            elif tok[0] == fence_char and len(tok) >= fence_len and line.strip() == tok:
                fence_char = None
            continue
        if fence_char is None and line.lstrip(" ").startswith("@"):
            leading = len(line) - len(line.lstrip(" "))
            if leading <= 3:
                includes[idx] = line.strip()[1:].strip()
    return lines, includes


def _expand_parsed_includes(
    lines: list[str],
    includes: dict[int, str],
    include_blobs: dict[str, bytes | BlobTooLargeError],
) -> str:
    """Expand one level of pre-fetched `@<path>` include targets."""
    if not includes:
        return "\n".join(lines)
    out: list[str] = []
    for idx, line in enumerate(lines):
        inc = includes.get(idx)
        if inc is not None:
            blob = include_blobs.get(inc)
            if isinstance(blob, bytes):
                out.append(blob.decode("utf-8", "replace").lstrip("\ufeff").rstrip())
                continue
        out.append(line)
    return "\n".join(out)


def collect_review_md(
    repo: Path, base_commit: str, changed_paths: Iterable[str]
) -> tuple[str | None, tuple[ConfigFileDigest, ...]]:
    """Collect root and ancestor REVIEW.md text and effective file digests strictly from base_commit."""
    seen_folders = {PurePosixPath(".")}
    for raw in changed_paths:
        for anc in reversed(PurePosixPath(raw).parents):
            if anc in seen_folders:
                continue
            if any(part.lower() in _SKIPPED_DIRS for part in anc.parts if part != "."):
                break
            seen_folders.add(anc)

    folders = sorted(
        seen_folders,
        key=lambda d: (len(d.parts) if d != PurePosixPath(".") else 0, d.as_posix()),
    )
    rel_by_folder = [
        (
            folder,
            (
                REVIEW_MD_NAME
                if folder == PurePosixPath(".")
                else f"{folder.as_posix()}/{REVIEW_MD_NAME}"
            ),
        )
        for folder in folders
    ]
    blobs = read_blobs(
        repo, base_commit, [rel for _, rel in rel_by_folder], REVIEW_MD_CAP_BYTES
    )
    parsed: dict[str, tuple[list[str], dict[int, str]]] = {}
    include_targets: list[str] = []
    for _, rel in rel_by_folder:
        item = blobs.get(rel)
        if isinstance(item, bytes):
            lines, includes = _parse_include_lines(
                item.decode("utf-8", "replace").lstrip("\ufeff")
            )
            parsed[rel] = (lines, includes)
            include_targets.extend(includes.values())
    include_blobs = (
        read_blobs(repo, base_commit, include_targets, REVIEW_MD_CAP_BYTES)
        if include_targets
        else {}
    )

    heading = render("review/repository#heading")
    kept: list[tuple[str, tuple[ConfigFileDigest, ...]]] = []
    budget = len(heading.encode("utf-8"))
    omitted = False
    for folder, rel in rel_by_folder:
        item = blobs.get(rel)
        if isinstance(item, BlobTooLargeError):
            omitted = True
            continue
        if item is None:
            continue
        lines, includes = parsed[rel]
        body = _expand_parsed_includes(lines, includes, include_blobs).strip()
        if not body:
            continue
        lead = (
            render("review/repository#root", file=json.dumps(rel))
            if folder == PurePosixPath(".")
            else render(
                "review/repository#folder",
                file=json.dumps(rel),
                prefix=json.dumps(folder.as_posix() + "/"),
            )
        )
        chunk = f"\n\n{lead}\n\n{body}"
        cost = len(chunk.encode("utf-8"))
        if budget + cost > REVIEW_MD_CAP_BYTES:
            omitted = True
            continue
        chunk_digests = [ConfigFileDigest(rel, _sha256(item))]
        for inc in includes.values():
            inc_blob = include_blobs.get(inc)
            if isinstance(inc_blob, bytes):
                chunk_digests.append(
                    ConfigFileDigest(PurePosixPath(inc).as_posix(), _sha256(inc_blob))
                )
        kept.append((chunk, tuple(chunk_digests)))
        budget += cost
    notice = "\n\n" + render("review/repository#omission", limit=REVIEW_MD_CAP_BYTES)
    notice_bytes = notice.encode("utf-8")
    if omitted:
        while kept and budget + len(notice_bytes) > REVIEW_MD_CAP_BYTES:
            evicted_chunk, _ = kept.pop()
            budget -= len(evicted_chunk.encode("utf-8"))
    if not kept and not omitted:
        return None, ()
    parts = [heading, *(chunk for chunk, _ in kept)]
    digests = [digest for _, chunk_digests in kept for digest in chunk_digests]
    if omitted:
        parts.append(notice)
        digests.append(
            ConfigFileDigest(f"{REVIEW_MD_NAME}#omitted", _sha256(notice_bytes))
        )
    return "".join(parts), tuple(dict.fromkeys(digests))
