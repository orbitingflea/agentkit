"""Shared set-up for the push check and proxy tests."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agentkit.review import RunnerFn, SeatRequest, SeatResult
from agentkit.review._egress import (
    render_git_wrapper,
    run_git_push_gate,
)

INLINE_CHECK = '[privacy_check]\nmode = "inline"\nclassifier = "fast"\n'
GATE_ALL_REMOTES = INLINE_CHECK + "gate_all_git_remotes = true\n"


def git(cwd: Path, *args: str, env: Mapping[str, str] | None = None) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return proc.stdout.strip()


def commit(repo: Path, filename: str, content: str, message: str) -> str:
    (repo / filename).write_text(content, encoding="utf-8")
    git(repo, "add", filename)
    git(repo, "commit", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def init_bare(path: Path) -> Path:
    subprocess.run(
        ["git", "init", "--bare", str(path)], check=True, capture_output=True
    )
    return path


def init_pair(root: Path) -> tuple[Path, Path]:
    """Make a bare repository and a working repository that has it as origin."""
    bare = init_bare(root / "remote.git")
    work = root / "work"
    subprocess.run(
        ["git", "init", "-b", "main", str(work)], check=True, capture_output=True
    )
    git(work, "config", "user.name", "Test")
    git(work, "config", "user.email", "test@example.com")
    git(work, "remote", "add", "origin", str(bare))
    return bare, work


def leak_runner(prompts: list[str] | None = None) -> RunnerFn:
    """Make a runner that reports SECRET_LEAK and records each prompt."""

    def _run(req: SeatRequest) -> SeatResult:
        if prompts is not None:
            prompts.append(req.prompt)
        if "SECRET_LEAK" in req.prompt:
            return SeatResult(reply='{"choice": "leak", "reason": "found SECRET_LEAK"}')
        return SeatResult(reply='{"choice": "clean", "reason": "clean"}')

    return _run


def check_git(
    host_config: Path, runner: RunnerFn, argv: list[str], **options: Any
) -> tuple[int, str]:
    """Run the push check on git arguments; return its exit code and its stderr."""
    err = io.StringIO()
    code = run_git_push_gate(
        argv,
        host_config=host_config,
        runner_override={"fake": runner},
        stderr=err,
        **options,
    )
    return code, err.getvalue()


def check_push(
    host_config: Path, runner: RunnerFn, repo: Path, *push_args: str, **options: Any
) -> tuple[int, str]:
    """Run the push check on `git -C <repo> push <push_args>`."""
    argv = ["-C", str(repo), "push", *push_args]
    return check_git(host_config, runner, argv, **options)


def install_git_wrapper(bin_dir: Path, host_config: Path) -> tuple[Path, str]:
    """Install the git wrapper and an `agentkit` script; return the wrapper and PATH."""
    bin_dir.mkdir()
    src_root = Path(__file__).resolve().parents[2] / "src"
    agentkit_script = bin_dir / "agentkit"
    agentkit_script.write_text(
        "#!/bin/sh\n"
        '[ "$1" = review ] || exit 2\nshift\n'
        f'PYTHONPATH="{src_root}${{PYTHONPATH:+:$PYTHONPATH}}" '
        f'exec "{sys.executable}" -m agentkit.review "$@"\n',
        encoding="utf-8",
    )
    git_wrapper = bin_dir / "git"
    git_wrapper.write_text(
        render_git_wrapper(host_config=host_config), encoding="utf-8"
    )
    for script in (agentkit_script, git_wrapper):
        script.chmod(0o755)
    real_git_dir = Path(shutil.which("git") or "/usr/bin/git").parent
    return git_wrapper, f"{bin_dir}{os.pathsep}{real_git_dir}:/usr/bin:/bin"
