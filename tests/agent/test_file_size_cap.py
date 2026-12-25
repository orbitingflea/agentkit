from __future__ import annotations

import os
import subprocess
from collections.abc import Iterable
from pathlib import Path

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


def test_no_lint_or_type_suppressions() -> None:
    banned = ("# " + "noqa", "# " + "type: ignore", "# " + "pyrefly: ignore")
    hits = [
        p.name
        for p in _python_files()
        if any(b in p.read_text("utf-8") for b in banned)
    ]
    assert not hits
