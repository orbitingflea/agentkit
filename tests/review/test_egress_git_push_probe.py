"""Tests for live git fetch --negotiate-only commit probing and public GitHub isolation."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from agentkit.review._egress import git_push_commits
from agentkit.review._egress.git_push_commits import (
    negotiate_public_github_commits,
    negotiate_remote_commits,
)


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def test_negotiate_public_github_commits_isolated_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    subprocess.run(
        ["git", "init", "-b", "main", str(repo)], check=True, capture_output=True
    )
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "credential.helper", "!echo leaked-cred")
    _git(repo, "config", "http.extraHeader", "Authorization: Bearer secret")
    _git(
        repo,
        "config",
        "url.ssh://git@github.com/.insteadOf",
        "https://github.com/",
    )
    (repo / "a.txt").write_text("hello\n", encoding="utf-8")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-m", "c0")
    tip = _git(repo, "rev-parse", "HEAD")

    wt = tmp_path / "linked-wt"
    _git(repo, "worktree", "add", "-b", "wt-branch", str(wt), "HEAD")

    real_run = subprocess.run
    seen: list[dict[str, Any]] = []
    outcome: dict[str, Any] = {}

    def _fake_run(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        if "fetch" in cmd and "--negotiate-only" in cmd:
            probe_dir = Path(cmd[cmd.index("-C") + 1])
            alt_text = (
                (probe_dir / "objects" / "info" / "alternates")
                .read_text(encoding="utf-8")
                .strip()
            )
            seen.append(
                {
                    "cmd": list(cmd),
                    "env": dict(kwargs.get("env") or {}),
                    "timeout": kwargs.get("timeout"),
                    "alt": alt_text,
                    "probe_config": (probe_dir / "config").read_text(encoding="utf-8"),
                }
            )
            if "error" in outcome:
                raise outcome["error"]
            return outcome["proc"]
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(git_push_commits.subprocess, "run", _fake_run)

    other_oid = "b" * 40
    outcome["proc"] = subprocess.CompletedProcess(
        [],
        0,
        stdout=f"{tip}\nnot-a-sha\n{tip}\n{other_oid}\n".encode("ascii"),
        stderr=b"",
    )
    got = negotiate_public_github_commits(wt, "PingDotGG/t3code", tip)
    assert got == (tip, other_oid)
    assert len(seen) == 1
    rec = seen[0]
    assert rec["alt"] == str((repo / ".git" / "objects").resolve())
    assert "leaked-cred" not in rec["probe_config"]
    assert "Authorization" not in rec["probe_config"]
    assert "insteadOf" not in rec["probe_config"]
    assert rec["cmd"][-2:] == ["--", "https://github.com/pingdotgg/t3code.git"]
    assert f"--negotiation-tip={tip}" in rec["cmd"]
    assert "protocol.version=2" in rec["cmd"]
    assert "credential.helper=" in rec["cmd"]
    assert "core.askPass=" in rec["cmd"]
    assert "http.extraHeader=" in rec["cmd"]
    assert rec["env"]["GIT_CONFIG_GLOBAL"] == os.devnull
    assert rec["env"]["GIT_CONFIG_NOSYSTEM"] == "1"
    assert rec["env"]["GIT_TERMINAL_PROMPT"] == "0"
    assert rec["env"]["GIT_ASKPASS"] == ""
    assert rec["env"]["SSH_ASKPASS"] == ""
    assert rec["env"]["GIT_ALLOW_PROTOCOL"] == "https"
    assert rec["env"]["HOME"] != os.environ.get("HOME")

    outcome["proc"] = subprocess.CompletedProcess(
        [], 128, stdout=f"{tip}\n".encode("ascii"), stderr=b"auth required"
    )
    assert negotiate_public_github_commits(repo, "org/private", tip) == ()

    for exc in (
        OSError("missing git"),
        subprocess.TimeoutExpired(["git"], 5.0),
    ):
        outcome.clear()
        outcome["error"] = exc
        assert negotiate_public_github_commits(repo, "org/repo", tip) == ()

    before = len(seen)
    for invalid in ("", "noslash", "../bad", "a/b/c", "a/b?x=1"):
        assert negotiate_public_github_commits(repo, invalid, tip) == ()
    assert negotiate_public_github_commits(repo, "org/repo", "not-a-commit") == ()
    assert len(seen) == before


def test_negotiate_remote_commits_live_and_fail_closed(tmp_path: Path) -> None:
    bare = tmp_path / "bare.git"
    work = tmp_path / "work"
    subprocess.run(
        ["git", "init", "--bare", str(bare)], check=True, capture_output=True
    )
    subprocess.run(
        ["git", "init", "-b", "main", str(work)], check=True, capture_output=True
    )
    _git(work, "config", "user.name", "Test")
    _git(work, "config", "user.email", "test@example.com")
    _git(work, "remote", "add", "origin", str(bare))

    (work / "a.txt").write_text("base\n", encoding="utf-8")
    _git(work, "add", "a.txt")
    _git(work, "commit", "-m", "c0")
    c0 = _git(work, "rev-parse", "HEAD")

    assert negotiate_remote_commits("git", ("-C", str(work)), None, str(bare), c0) == ()

    _git(work, "push", "origin", "main")
    _git(work, "checkout", "-b", "side")
    (work / "side.txt").write_text("side\n", encoding="utf-8")
    _git(work, "add", "side.txt")
    _git(work, "commit", "-m", "side")
    side = _git(work, "rev-parse", "HEAD")
    _git(work, "push", "origin", "side")

    other = tmp_path / "other"
    subprocess.run(
        ["git", "clone", "-b", "main", str(bare), str(other)],
        check=True,
        capture_output=True,
    )
    _git(other, "config", "user.name", "Other")
    _git(other, "config", "user.email", "other@example.com")
    (other / "adv.txt").write_text("adv\n", encoding="utf-8")
    _git(other, "add", "adv.txt")
    _git(other, "commit", "-m", "remote advance")
    _git(other, "push", "origin", "main")

    _git(work, "checkout", "main")
    _git(work, "merge", "--no-ff", "side", "-m", "merge side")
    (work / "local.txt").write_text("local\n", encoding="utf-8")
    _git(work, "add", "local.txt")
    _git(work, "commit", "-m", "local")
    head = _git(work, "rev-parse", "HEAD")

    acks = negotiate_remote_commits("git", ("-C", str(work)), None, str(bare), head)
    assert c0 in acks and side in acks

    assert negotiate_remote_commits("git", ("-C", str(work)), None, "", head) == ()
    assert (
        negotiate_remote_commits("git", ("-C", str(work)), None, str(bare), "bad-oid")
        == ()
    )
    assert (
        negotiate_remote_commits(
            "nonexistent-git-bin", ("-C", str(work)), None, str(bare), head
        )
        == ()
    )
