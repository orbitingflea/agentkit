"""Enforce the 20 KiB per-file readability cap across the memory module."""

from __future__ import annotations

import subprocess
from pathlib import Path

MAX_FILE_BYTES = 20 * 1024
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SKIP_DIRS = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pyrefly",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "build",
        "dist",
    }
)


def _is_text_file(path: Path) -> bool:
    with path.open("rb") as fh:
        return b"\x00" not in fh.read(8192)


def _iter_repo_files(repo_root: Path) -> list[Path]:
    try:
        proc = subprocess.run(
            [
                "git",
                "-C",
                str(repo_root),
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
            ],
            capture_output=True,
            check=False,
        )
    except OSError:
        proc = None

    if proc is not None and proc.returncode == 0:
        paths: list[Path] = []
        for raw in proc.stdout.split(b"\x00"):
            if not raw:
                continue
            path = repo_root / raw.decode("utf-8", errors="surrogateescape")
            if not path.is_symlink() and path.is_file():
                paths.append(path)
        return sorted(paths)

    fallback: list[Path] = []
    for path in repo_root.rglob("*"):
        rel_parts = path.relative_to(repo_root).parts
        if any(part in _SKIP_DIRS or part.endswith(".egg-info") for part in rel_parts):
            continue
        if not path.is_symlink() and path.is_file():
            fallback.append(path)
    return sorted(fallback)


def _find_oversized_files(
    repo_root: Path,
    *,
    max_bytes: int = MAX_FILE_BYTES,
) -> list[tuple[str, int]]:
    oversized: list[tuple[str, int]] = []
    for path in _iter_repo_files(repo_root):
        size = path.stat().st_size
        if size <= max_bytes or not _is_text_file(path):
            continue
        oversized.append((path.relative_to(repo_root).as_posix(), size))
    return sorted(oversized, key=lambda entry: (-entry[1], entry[0]))


_GUIDANCE = """\
Keep every file small enough to read cleanly in one pass. Before splitting:
1. Delete or simplify first: remove dead, duplicate, or speculative code and redundant tests.
2. Reflect on responsibilities: ask whether this file is doing more than one job.
3. Split along natural logical seams into focused, cohesive modules with small interfaces.
   For tests, group by behavioral topic and parametrize repetitive cases.
Do not cram, minify, or chop code mechanically just to stay under the byte cap."""


def _format_failure(
    oversized: list[tuple[str, int]],
    *,
    max_bytes: int = MAX_FILE_BYTES,
) -> str:
    kib_cap = max_bytes / 1024
    lines = [
        f"Repository text files exceed the {kib_cap:g} KiB ({max_bytes:,} B) limit:",
    ]
    for rel, size in oversized:
        over = size - max_bytes
        lines.append(f"  - {rel}: {size:,} B ({size / 1024:.1f} KiB, +{over:,} B)")
    lines.append("")
    lines.append(_GUIDANCE)
    return "\n".join(lines)


def test_module_text_files_stay_within_20kib() -> None:
    paths = (
        "src/agentkit/memory",
        "src/agentkit/assets/memory",
        "tests/memory",
        "docs/memory.md",
        "hooks-rs/memory",
        "systemd/agentkit-memory-drain.service",
        "systemd/agentkit-memory-drain.timer",
    )
    oversized = [
        (path, size)
        for path, size in _find_oversized_files(_REPO_ROOT)
        if any(Path(path).is_relative_to(root) for root in paths)
    ]
    assert not oversized, _format_failure(oversized)
