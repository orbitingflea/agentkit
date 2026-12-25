"""Tests for live git fetch --negotiate-only commit probing and public GitHub isolation."""

from __future__ import annotations

import io
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from agentkit.review import SeatRequest, SeatResult
from agentkit.review._egress import git_push_commits, run_git_push_gate
from agentkit.review._egress.git_push_commits import (
    negotiate_public_github_commits,
    negotiate_remote_commits,
)


def _git(cwd: Path, *args: str, env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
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


def _dated_commit(
    repo: Path, filename: str, content: str, message: str, ts: int
) -> str:
    (repo / filename).write_text(content, encoding="utf-8")
    _git(repo, "add", filename)
    env = {
        **os.environ,
        "GIT_AUTHOR_DATE": f"{ts} +0000",
        "GIT_COMMITTER_DATE": f"{ts} +0000",
    }
    _git(repo, "commit", "-m", message, env=env)
    return _git(repo, "rev-parse", "HEAD")


def test_push_gate_excludes_all_published_merge_parents_on_new_and_existing_branches(
    tmp_path: Path, host_config_writer: Any
) -> None:
    bare = tmp_path / "origin.git"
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

    base = _dated_commit(work, "base.txt", "base\n", "base", 1700000000)
    _dated_commit(
        work,
        "fork_old.txt",
        "published fork SECRET_LEAK\n",
        "fork published SECRET_LEAK",
        1700001000,
    )
    for idx in range(4):
        _dated_commit(work, f"f{idx}.txt", f"f{idx}\n", f"fork {idx}", 1700001001 + idx)
    fork_tip = _git(work, "rev-parse", "HEAD")
    _git(work, "push", "origin", "main")

    _git(work, "checkout", "-b", "upstream-main", base)
    _dated_commit(
        work,
        "up_old.txt",
        "published upstream SECRET_LEAK\n",
        "upstream published SECRET_LEAK",
        1700002000,
    )
    for idx in range(25):
        _dated_commit(
            work, f"u{idx}.txt", f"u{idx}\n", f"upstream {idx}", 1700002001 + idx
        )
    up_tip = _git(work, "rev-parse", "HEAD")
    _git(work, "push", "origin", "upstream-main")

    staging = tmp_path / "new" / "staging"
    host_toml = host_config_writer(
        "host.toml",
        limits={"staging_dir": staging},
        runs_database=tmp_path / "runs.sqlite",
        profiles={"fast": ("fake", "m-fast"), "judge": ("fake", "m-judge")},
        panel={"finders": ["fast"], "voters": ["fast"], "classifier": "judge"},
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            "gate_all_git_remotes = true\n"
            "[classifiers.gate]\n"
            'question = "Allow?"\n'
            'choices = [{name="pass",meaning="ok"},{name="reject",meaning="bad"}]\n'
            "[[push_gate.checks]]\n"
            'classifier = "gate"\n'
            'block_choices = ["reject"]\n'
        ),
    )

    def _run_gate(*push_args: str) -> tuple[int, str, list[str], list[str]]:
        prompts: list[str] = []
        diffs: list[str] = []

        def _runner(req: SeatRequest) -> SeatResult:
            assert len(list(staging.glob("agentkit-review-push-gate-*"))) == 1
            if req.seat.name == "fast":
                prompts.append(req.prompt)
                if "SECRET_LEAK" in req.prompt:
                    return SeatResult(
                        reply='{"choice": "leak", "reason": "found SECRET_LEAK"}'
                    )
                return SeatResult(reply='{"choice": "clean", "reason": "clean"}')
            code = next(iter(req.mounts.values()))
            diffs.append(_git(code, "diff", "--cached", "--name-only", "HEAD"))
            return SeatResult(reply='{"choice": "pass", "reason": "ok"}')

        err = io.StringIO()
        rc = run_git_push_gate(
            ["-C", str(work), "push", *push_args],
            host_config=host_toml,
            runner_override={"fake": _runner},
            stderr=err,
        )
        assert list(staging.iterdir()) == []
        return rc, err.getvalue(), prompts, diffs

    merge_env = {
        **os.environ,
        "GIT_AUTHOR_DATE": "1700003000 +0000",
        "GIT_COMMITTER_DATE": "1700003000 +0000",
    }

    _git(work, "checkout", "-b", "catch-up", fork_tip)
    _git(
        work, "merge", "--no-ff", "upstream-main", "-m", "merge upstream", env=merge_env
    )
    rc, err, prompts, diffs = _run_gate("origin", "catch-up")
    assert rc == 0, err
    assert len(prompts) == 1
    assert "SECRET_LEAK" not in prompts[0]
    assert "merge upstream" in prompts[0]
    assert diffs == []

    _git(work, "checkout", "-b", "catch-up-plus")
    _dated_commit(work, "local_top.txt", "clean local\n", "clean follow-up", 1700003010)
    rc, err, prompts, diffs = _run_gate("origin", "catch-up-plus")
    assert rc == 0, err
    assert len(prompts) == 1
    assert "SECRET_LEAK" not in prompts[0]
    assert "clean follow-up" in prompts[0]
    assert diffs == ["local_top.txt"]

    _git(work, "checkout", "-b", "diamond-right", up_tip)
    _dated_commit(work, "right_local.txt", "right\n", "right local", 1700002500)
    _git(work, "checkout", "-b", "diamond", fork_tip)
    _dated_commit(work, "left_local.txt", "left\n", "left local", 1700001500)
    _git(
        work,
        "merge",
        "--no-ff",
        "diamond-right",
        "-m",
        "diamond merge",
        env=merge_env,
    )
    rc, err, prompts, diffs = _run_gate("origin", "diamond")
    assert rc == 0, err
    assert len(prompts) == 1
    assert "SECRET_LEAK" not in prompts[0]
    assert "left local" in prompts[0] and "right local" in prompts[0]
    assert sorted(diffs[0].splitlines()) == ["left_local.txt", "right_local.txt"]

    _git(work, "checkout", "upstream-main")
    _git(work, "merge", "--no-ff", "main", "-m", "merge older main", env=merge_env)
    rc, err, prompts, diffs = _run_gate("origin", "upstream-main")
    assert rc == 0, err
    assert len(prompts) == 1
    assert "SECRET_LEAK" not in prompts[0]
    assert "merge older main" in prompts[0]
    assert diffs == []

    _git(work, "checkout", "-b", "unpublished-side", base)
    _dated_commit(
        work,
        "unpub.txt",
        "unpublished SECRET_LEAK\n",
        "unpublished leak",
        1700001200,
    )
    _git(work, "checkout", "-b", "catch-up-unpub", up_tip)
    _git(
        work,
        "merge",
        "--no-ff",
        "unpublished-side",
        "-m",
        "merge unpublished",
        env=merge_env,
    )
    rc, err, _prompts, _diffs = _run_gate("origin", "catch-up-unpub")
    assert rc == 1 and "SECRET_LEAK" in err

    _git(work, "checkout", "-b", "catch-up-evil", fork_tip)
    _git(work, "merge", "--no-ff", "--no-commit", "upstream-main", env=merge_env)
    _dated_commit(
        work,
        "base.txt",
        "evil resolution SECRET_LEAK\n",
        "evil merge",
        1700003020,
    )
    rc, err, _prompts, _diffs = _run_gate("origin", "catch-up-evil")
    assert rc == 1 and "SECRET_LEAK" in err


@pytest.mark.parametrize("staging", ["/proc", "/dev/null/stage"])
def test_push_gate_prints_why_staging_dir_is_unusable(
    tmp_path: Path, host_config_writer: Any, staging: str
) -> None:
    bare = tmp_path / "origin.git"
    work = tmp_path / "work"
    for args in (["--bare", str(bare)], ["-b", "main", str(work)]):
        subprocess.run(["git", "init", *args], check=True, capture_output=True)
    _git(work, "config", "user.name", "Test")
    _git(work, "config", "user.email", "test@example.com")
    _git(work, "remote", "add", "origin", str(bare))
    _dated_commit(work, "a.txt", "a\n", "a", 1700000000)
    err = io.StringIO()
    rc = run_git_push_gate(
        ["-C", str(work), "push", "origin", "main"],
        host_config=host_config_writer.sample(
            limits={"staging_dir": staging},
            extra_toml="[privacy_check]\ngate_all_git_remotes = true\n",
        ),
        stderr=err,
    )
    assert rc == 1
    assert "git push blocked" in err.getvalue() and staging in err.getvalue()


def test_push_gate_negotiates_both_merge_parents_sharing_common_base(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    bare = tmp_path / "origin.git"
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

    base = _dated_commit(work, "base.txt", "base\n", "base", 1700000000)
    left_pub = _dated_commit(
        work, "left_pub.txt", "published left SECRET_LEAK\n", "left pub", 1700001000
    )
    _git(work, "push", "origin", "main")

    _git(work, "checkout", "-b", "right", base)
    _dated_commit(
        work, "right_pub.txt", "published right SECRET_LEAK\n", "right pub", 1700001100
    )
    _git(work, "push", "origin", "right")
    right_local = _dated_commit(work, "r_loc.txt", "r\n", "right local", 1700001200)

    _git(work, "checkout", "-b", "topic", left_pub)
    left_local = _dated_commit(work, "l_loc.txt", "l\n", "left local", 1700001300)
    merge_env = {
        **os.environ,
        "GIT_AUTHOR_DATE": "1700001400 +0000",
        "GIT_COMMITTER_DATE": "1700001400 +0000",
    }
    _git(work, "merge", "--no-ff", "right", "-m", "merge topic", env=merge_env)
    head = _git(work, "rev-parse", "HEAD")

    probed: list[str] = []
    real_negotiate = git_push_commits.negotiate_remote_commits

    def _only_base_on_head(
        real_git: str,
        global_opts: Any,
        cwd: Path | None,
        remote_url: str,
        tip_commit: str,
        **kw: Any,
    ) -> tuple[str, ...]:
        probed.append(tip_commit)
        if tip_commit == head:
            return (base,)
        return real_negotiate(real_git, global_opts, cwd, remote_url, tip_commit, **kw)

    monkeypatch.setattr(
        git_push_commits, "negotiate_remote_commits", _only_base_on_head
    )

    host_toml = host_config_writer(
        "host.toml",
        limits={"staging_dir": tmp_path / "stage"},
        runs_database=tmp_path / "runs.sqlite",
        profiles={"fast": ("fake", "m-fast")},
        panel={"finders": ["fast"], "voters": ["fast"], "classifier": "fast"},
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            "gate_all_git_remotes = true\n"
        ),
    )

    prompts: list[str] = []

    def _runner(req: SeatRequest) -> SeatResult:
        prompts.append(req.prompt)
        if "SECRET_LEAK" in req.prompt:
            return SeatResult(reply='{"choice": "leak", "reason": "found SECRET_LEAK"}')
        return SeatResult(reply='{"choice": "clean", "reason": "clean"}')

    err = io.StringIO()
    rc = run_git_push_gate(
        ["-C", str(work), "push", "origin", "topic"],
        host_config=host_toml,
        runner_override={"fake": _runner},
        stderr=err,
    )
    assert rc == 0, err.getvalue()
    assert left_local in probed and right_local in probed
    assert len(prompts) == 1
    assert "SECRET_LEAK" not in prompts[0]
    assert "left local" in prompts[0] and "right local" in prompts[0]


def test_push_gate_skips_stacked_local_merges_above_published_merge(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    bare = tmp_path / "origin.git"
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

    base = _dated_commit(work, "base.txt", "base\n", "base", 1700000000)
    main_tip = _dated_commit(work, "main.txt", "main\n", "main advance", 1700000100)
    _git(work, "push", "origin", "main")

    _git(work, "checkout", "-b", "side", base)
    _dated_commit(work, "pub1.txt", "published side SECRET_LEAK\n", "pub1", 1700000200)
    _dated_commit(work, "pub2.txt", "pub2\n", "pub2", 1700000300)
    side_pub = _dated_commit(work, "pub3.txt", "pub3\n", "pub3", 1700000400)
    _git(work, "push", "origin", "side")

    _git(work, "checkout", "-b", "topic", main_tip)
    merge_env = {
        **os.environ,
        "GIT_AUTHOR_DATE": "1700000500 +0000",
        "GIT_COMMITTER_DATE": "1700000500 +0000",
    }
    _git(work, "merge", "--no-ff", "side", "-m", "merge side", env=merge_env)

    ts = 1700000600
    for idx in range(5):
        cur = _git(work, "rev-parse", "HEAD")
        _git(work, "checkout", "-b", f"local-{idx}", cur)
        _dated_commit(work, f"lb{idx}.txt", f"b{idx}\n", f"local b {idx}", ts)
        ts += 10
        _git(work, "checkout", "topic")
        _dated_commit(work, f"la{idx}.txt", f"a{idx}\n", f"local a {idx}", ts)
        ts += 10
        env = {
            **os.environ,
            "GIT_AUTHOR_DATE": f"{ts} +0000",
            "GIT_COMMITTER_DATE": f"{ts} +0000",
        }
        _git(
            work,
            "merge",
            "--no-ff",
            f"local-{idx}",
            "-m",
            f"local merge {idx}",
            env=env,
        )
        ts += 10

    probed: list[str] = []
    real_negotiate = git_push_commits.negotiate_remote_commits

    def _main_only_above_merge(
        real_git: str,
        global_opts: Any,
        cwd: Path | None,
        remote_url: str,
        tip_commit: str,
        **kw: Any,
    ) -> tuple[str, ...]:
        probed.append(tip_commit)
        if tip_commit != side_pub:
            return (main_tip,)
        return real_negotiate(real_git, global_opts, cwd, remote_url, tip_commit, **kw)

    monkeypatch.setattr(
        git_push_commits, "negotiate_remote_commits", _main_only_above_merge
    )

    host_toml = host_config_writer(
        "host_stacked.toml",
        limits={"staging_dir": tmp_path / "stage"},
        runs_database=tmp_path / "runs.sqlite",
        profiles={"fast": ("fake", "m-fast")},
        panel={"finders": ["fast"], "voters": ["fast"], "classifier": "fast"},
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            "gate_all_git_remotes = true\n"
        ),
    )

    prompts: list[str] = []

    def _runner(req: SeatRequest) -> SeatResult:
        prompts.append(req.prompt)
        if "SECRET_LEAK" in req.prompt:
            return SeatResult(reply='{"choice": "leak", "reason": "found SECRET_LEAK"}')
        return SeatResult(reply='{"choice": "clean", "reason": "clean"}')

    err = io.StringIO()
    rc = run_git_push_gate(
        ["-C", str(work), "push", "origin", "topic"],
        host_config=host_toml,
        runner_override={"fake": _runner},
        stderr=err,
    )
    assert rc == 0, err.getvalue()
    assert len(probed) == 2
    assert side_pub in probed
    assert len(prompts) == 1
    assert "SECRET_LEAK" not in prompts[0]


def test_next_negotiation_frontier_linear_memory_on_repeated_merges() -> None:
    import tracemalloc

    n = 2000
    commits = [f"c{i}" for i in range(n)]
    parents: dict[str, tuple[str, ...]] = {"c0": ("pub0",)}
    for i in range(1, n):
        parents[f"c{i}"] = (f"c{i - 1}", f"pub{i}")
    tried = {f"c{i}" for i in range(n - 1)}

    tracemalloc.start()
    try:
        assert (
            git_push_commits._next_negotiation_frontier(commits, parents, tried) is None
        )
        assert (
            git_push_commits._next_negotiation_frontier(commits, parents, set())
            == f"c{n - 2}"
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 2 * 1024 * 1024
