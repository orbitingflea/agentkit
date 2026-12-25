from __future__ import annotations

import os
import subprocess
from collections.abc import Iterable
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CAP_BYTES = 20_480
LOCKFILE_NAMES = frozenset(
    {"package-lock.json", "pnpm-lock.yaml", "npm-shrinkwrap.json"}
)


def _git_env() -> dict[str, str]:
    # Strip inherited GIT_* repo-selection variables (e.g. from hooks or git rebase --exec).
    return {key: val for key, val in os.environ.items() if not key.startswith("GIT_")}


def _python_files() -> list[Path]:
    return sorted(
        [
            *(REPO_ROOT / "src/agentkit/agent").rglob("*.py"),
            *(REPO_ROOT / "tests/agent").rglob("*.py"),
        ]
    )


def _is_lockfile(rel: str) -> bool:
    name = Path(rel).name
    return name in LOCKFILE_NAMES or name.endswith(".lock")


def _text_file_size(path: Path) -> int | None:
    if path.is_symlink() or not path.is_file():
        return None
    raw = path.read_bytes()
    if b"\x00" in raw:
        return None
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return len(raw)


def _tracked_files(root: Path) -> list[str]:
    env = _git_env()
    proc = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
    )
    files = [entry.decode("utf-8") for entry in proc.stdout.split(b"\x00") if entry]
    if not files:
        fallback = subprocess.run(
            ["git", "ls-files", "-z", "--others", "--exclude-standard"],
            cwd=root,
            env=env,
            check=True,
            capture_output=True,
        )
        files = [
            entry.decode("utf-8") for entry in fallback.stdout.split(b"\x00") if entry
        ]
    return sorted(files)


def check_size_cap(
    root: Path,
    tracked_files: Iterable[str],
    *,
    cap: int = CAP_BYTES,
) -> list[str]:
    problems: list[str] = []
    for rel in sorted(set(tracked_files)):
        if _is_lockfile(rel):
            continue
        size = _text_file_size(root / rel)
        if size is not None and size >= cap:
            problems.append(f"{rel}: {size} bytes is at or over {cap}-byte cap")
    return problems


def test_python_files_under_20_kib() -> None:
    files = _python_files()
    assert len(files) >= 14
    over = {p.name: p.stat().st_size for p in files if p.stat().st_size >= CAP_BYTES}
    assert not over, f"files at or over {CAP_BYTES} bytes: {over}"


def test_tracked_text_files_under_20_kib() -> None:
    roots = (
        "src/agentkit/agent/",
        "tests/agent/",
        "hooks-rs/agent/",
        "hooks-rs/program/",
        "src/agentkit/_sync/",
        "src/agentkit/assets/agent/",
        "docs/agent.md",
    )
    files = [f for f in _tracked_files(REPO_ROOT) if f.startswith(roots)]
    assert len(files) >= 50
    problems = check_size_cap(REPO_ROOT, files)
    assert not problems, "\n".join(problems)


def test_size_cap_enforces_cap_and_exclusions(tmp_path: Path) -> None:
    (tmp_path / "ok.txt").write_bytes(b"a" * 99)
    (tmp_path / "at_cap.txt").write_bytes(b"a" * 100)
    (tmp_path / "over_cap.txt").write_bytes(b"a" * 150)
    (tmp_path / "package-lock.json").write_bytes(b"a" * 500)
    (tmp_path / "Cargo.lock").write_bytes(b"a" * 500)
    (tmp_path / "blob.bin").write_bytes(b"\x00" * 500)
    (tmp_path / "link.txt").symlink_to(tmp_path / "over_cap.txt")

    tracked = [
        "ok.txt",
        "at_cap.txt",
        "over_cap.txt",
        "package-lock.json",
        "Cargo.lock",
        "blob.bin",
        "link.txt",
    ]
    problems = check_size_cap(tmp_path, tracked, cap=100)
    assert problems == [
        "at_cap.txt: 100 bytes is at or over 100-byte cap",
        "over_cap.txt: 150 bytes is at or over 100-byte cap",
    ]


def test_tracked_files_uses_index_and_falls_back_when_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_DIR", str(REPO_ROOT / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(REPO_ROOT))
    monkeypatch.setenv("GIT_INDEX_FILE", str(REPO_ROOT / ".git" / "index"))
    env = _git_env()

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, env=env, check=True)
    (tmp_path / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    (tmp_path / "tracked.txt").write_text("hi\n", encoding="utf-8")
    (tmp_path / "untracked.txt").write_text("hi\n", encoding="utf-8")
    (tmp_path / "ignored.txt").write_text("hi\n", encoding="utf-8")

    assert _tracked_files(tmp_path) == [".gitignore", "tracked.txt", "untracked.txt"]

    subprocess.run(["git", "add", "tracked.txt"], cwd=tmp_path, env=env, check=True)
    assert _tracked_files(tmp_path) == ["tracked.txt"]


def test_no_lint_or_type_suppressions() -> None:
    banned = ("# " + "noqa", "# " + "type: ignore", "# " + "pyrefly: ignore")
    hits = [
        p.name
        for p in _python_files()
        if any(b in p.read_text("utf-8") for b in banned)
    ]
    assert not hits
