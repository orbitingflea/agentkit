from __future__ import annotations

import os
import subprocess
from pathlib import Path

MAX_FILE_BYTES = 20 * 1024
REPO_ROOT = Path(__file__).resolve().parents[2]
SKIP_DIRS = frozenset(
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
REFLECTION = (
    "Keep each text file at or under 20 KiB so a reader can review it in one pass. "
    "First remove dead or duplicate code and simplify what remains. "
    "Then check whether the file mixes separate jobs and split along natural "
    "logical seams into focused units. Do not cram or minify code to fit the limit."
)


def _skipped(relative: Path) -> bool:
    return any(
        part in SKIP_DIRS or part.endswith(".egg-info") for part in relative.parts
    )


def _candidate_paths(root: Path) -> list[Path]:
    command = ["git", "-C", str(root), "ls-files", "-z"]
    command += ["--cached", "--others", "--exclude-standard"]
    try:
        listed = subprocess.run(command, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return [
            path for path in root.rglob("*") if not _skipped(path.relative_to(root))
        ]
    return [root / os.fsdecode(name) for name in listed.split(b"\0") if name]


def oversized_text_files(root: Path) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for path in _candidate_paths(root):
        if path.is_symlink() or not path.is_file():
            continue
        size = path.stat().st_size
        if size <= MAX_FILE_BYTES:
            continue
        with path.open("rb") as handle:
            if b"\0" in handle.read(8192):
                continue
        found.append((size, path.relative_to(root).as_posix()))
    return sorted(found, key=lambda item: (-item[0], item[1]))


def format_report(found: list[tuple[int, str]]) -> str:
    lines = [
        f"{path}: {size:,} bytes (+{size - MAX_FILE_BYTES:,} over {MAX_FILE_BYTES:,})"
        for size, path in found
    ]
    return "\n".join([*lines, "", REFLECTION])


def test_module_text_files_stay_within_20kib() -> None:
    paths = (
        "src/agentkit/task",
        "src/agentkit/assets/task",
        "tests/task",
        "docs/task.md",
    )
    found = [
        (size, path)
        for size, path in oversized_text_files(REPO_ROOT)
        if any(Path(path).is_relative_to(root) for root in paths)
    ]
    assert not found, format_report(found)


def test_cap_is_inclusive_and_report_guides_the_split(tmp_path: Path) -> None:
    (tmp_path / "at_cap.txt").write_bytes(b"a" * MAX_FILE_BYTES)
    assert oversized_text_files(tmp_path) == []

    (tmp_path / "over_cap.txt").write_bytes(b"a" * (MAX_FILE_BYTES + 1))
    found = oversized_text_files(tmp_path)
    assert found == [(MAX_FILE_BYTES + 1, "over_cap.txt")]
    report = format_report(found)
    assert "over_cap.txt: 20,481 bytes (+1 over 20,480)" in report
    assert "split along natural logical seams" in report


def test_binary_files_and_symlinks_are_skipped(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    big_text = outside / "big.txt"
    big_text.write_bytes(b"a" * (MAX_FILE_BYTES + 1))

    root = tmp_path / "root"
    root.mkdir()
    (root / "blob.bin").write_bytes(b"\0" + b"a" * MAX_FILE_BYTES)
    (root / "link.txt").symlink_to(big_text)

    assert oversized_text_files(root) == []
