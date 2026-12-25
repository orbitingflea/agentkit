"""Regression tests for PR #306 post-merge important follow-up (#353 auto-push pinning)."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from agentkit.memory import Pool, append_item, commit_v3_snapshot, init_v3_pool
from agentkit.memory._git_commit import _run_git as real_git_commit_run_git
from tests.memory._support import git


def _setup_synced_repo(tmp_path: Path) -> tuple[Path, Path, Path, str]:
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(bare)], check=True)
    repo = tmp_path / "repo"
    subprocess.run(["git", "clone", "-q", str(bare), str(repo)], check=True)
    git(repo, "config", "user.name", "host")
    git(repo, "config", "user.email", "host@test")
    pool = repo
    init_v3_pool(pool, Pool.SYNCED)
    (repo / "README.txt").write_text("root\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "init")
    branch = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    git(repo, "push", "-q", "-u", "origin", branch)
    return bare, repo, pool, branch


def test_353_auto_push_pins_inspected_commit_against_concurrent_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A concurrent user commit outside v3/ after inspection must not be pushed."""
    bare, repo, pool, branch = _setup_synced_repo(tmp_path)
    state = tmp_path / "state"
    append_item(
        pool,
        Pool.SYNCED,
        state_dir=state,
        host_tag="h3",
        keywords="pin",
        summary="V3-only memory commit",
        sources=("repo:m.md#L1#sha:111111111111",),
        body="Inspected v3-only commit.",
    )
    inspected_sha = git(repo, "rev-parse", "HEAD")
    injected = {"done": False, "secret_sha": ""}

    def _racy_run_git(
        repo_path: str, args: Sequence[str], env: Mapping[str, str]
    ) -> subprocess.CompletedProcess[str]:
        if args and args[0] == "push" and not injected["done"]:
            injected["done"] = True
            (repo / "secret_wip.py").write_text("SECRET = 1\n", encoding="utf-8")
            git(repo, "add", "secret_wip.py")
            git(repo, "commit", "-q", "-m", "concurrent private commit")
            injected["secret_sha"] = git(repo, "rev-parse", "HEAD")
        return real_git_commit_run_git(repo_path, args, env)

    monkeypatch.setattr("agentkit.memory._git_commit._run_git", _racy_run_git)
    res = commit_v3_snapshot(pool, Pool.SYNCED, state_dir=state, auto_push=True)
    assert injected["done"] is True
    assert res.pushed is True
    assert git(bare, "rev-parse", f"refs/heads/{branch}") == inspected_sha
    assert git(repo, "rev-parse", "HEAD") == injected["secret_sha"]
    remote_files = git(bare, "ls-tree", "-r", "--name-only", f"refs/heads/{branch}")
    assert "secret_wip.py" not in remote_files.splitlines()


@pytest.mark.parametrize("inject_point", ["before_push", "after_symbolic_ref"])
def test_353_auto_push_pins_branch_commit_against_concurrent_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inject_point: str
) -> None:
    """A concurrent branch switch during auto-push must not publish the other branch."""
    bare, repo, pool, branch = _setup_synced_repo(tmp_path)
    state = tmp_path / "state"
    init_sha = git(repo, "rev-parse", "HEAD")

    git(repo, "checkout", "-q", "-b", "private-wip", init_sha)
    (repo / "private.txt").write_text("do not publish\n", encoding="utf-8")
    git(repo, "add", "private.txt")
    git(repo, "commit", "-q", "-m", "private branch commit")
    git(repo, "checkout", "-q", branch)

    append_item(
        pool,
        Pool.SYNCED,
        state_dir=state,
        host_tag="h3",
        keywords="branch",
        summary="Main v3 commit",
        sources=("repo:m.md#L1#sha:222222222222",),
        body="Safe v3 commit on main branch.",
    )
    inspected_sha = git(repo, "rev-parse", "HEAD")
    switched = {"done": False}

    def _racy_run_git(
        repo_path: str, args: Sequence[str], env: Mapping[str, str]
    ) -> subprocess.CompletedProcess[str]:
        if (
            inject_point == "before_push"
            and args
            and args[0] == "push"
            and not switched["done"]
        ):
            switched["done"] = True
            git(repo, "checkout", "-q", "private-wip")
        proc = real_git_commit_run_git(repo_path, args, env)
        if (
            inject_point == "after_symbolic_ref"
            and args
            and args[0] == "symbolic-ref"
            and not switched["done"]
        ):
            switched["done"] = True
            git(repo, "checkout", "-q", "private-wip")
        return proc

    monkeypatch.setattr("agentkit.memory._git_commit._run_git", _racy_run_git)
    res = commit_v3_snapshot(pool, Pool.SYNCED, state_dir=state, auto_push=True)
    assert switched["done"] is True
    assert res.pushed is True
    assert git(bare, "rev-parse", f"refs/heads/{branch}") == inspected_sha
    remote_files = git(bare, "ls-tree", "-r", "--name-only", f"refs/heads/{branch}")
    assert "private.txt" not in remote_files.splitlines()
