"""Tests that git-push-gate checks exactly the commits that are not published yet."""

from __future__ import annotations

import io
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from egress_support import (
    GATE_ALL_REMOTES,
    check_push,
    commit,
    git,
    init_bare,
    init_pair,
    leak_runner,
)

from agentkit.review import SeatRequest, SeatResult
from agentkit.review._egress import git_push_commits, run_git_push_gate


def _make_remote_with_commit(
    root: Path,
    name: str,
    filename: str,
    content: str,
    message: str,
    branch: str = "main",
) -> Path:
    src = root / f"{name}_src"
    bare = init_bare(root / f"{name}.git")
    subprocess.run(
        ["git", "init", "-b", branch, str(src)], check=True, capture_output=True
    )
    git(src, "config", "user.name", "Upstream")
    git(src, "config", "user.email", "up@example.com")
    commit(src, filename, content, message)
    git(src, "remote", "add", "origin", str(bare))
    git(src, "push", "origin", branch)
    return bare


def _bind_public_github_bares(
    monkeypatch: pytest.MonkeyPatch, public_bares: dict[str, Path], asked: list[str]
) -> None:
    """Answer https://github.com/<slug>.git from local repositories."""
    real_fetch = git_push_commits._fetch_tips

    def _fetch(
        git: list[str], url: str, *, cwd: Path | None, env: dict[str, str]
    ) -> frozenset[str] | None:
        if not url.startswith("https://github.com/"):
            return real_fetch(git, url, cwd=cwd, env=env)
        slug = url.removeprefix("https://github.com/").removesuffix(".git")
        # The user's config and credentials must not reach a request for public commits.
        assert Path(git[-1]).name == "published.git"
        assert env["GIT_CONFIG_GLOBAL"] == os.devnull and env["GIT_ASKPASS"] == ""
        assert env["HOME"] != os.environ.get("HOME")
        assert env["GIT_ALLOW_PROTOCOL"] == "https"
        asked.append(slug)
        if slug not in public_bares:
            return None
        local_env = {**env, "GIT_ALLOW_PROTOCOL": "file"}
        return real_fetch(git, str(public_bares[slug]), cwd=cwd, env=local_env)

    monkeypatch.setattr(git_push_commits, "_fetch_tips", _fetch)


def _gate(
    work: Path,
    host_toml: Path,
    *push_args: str,
    prompts: list[str] | None = None,
) -> tuple[int, str]:
    return check_push(host_toml, leak_runner(prompts), work, *push_args)


def test_existing_ref_update_excludes_same_remote_commits(
    tmp_path: Path, host_config_writer: Any
) -> None:
    bare, work = init_pair(tmp_path / "same")
    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite", extra_toml=GATE_ALL_REMOTES
    )

    commit(work, "base.txt", "base\n", "base")
    git(work, "push", "origin", "main")

    git(work, "checkout", "-b", "temp-published")
    commit(
        work,
        "old.txt",
        "SECRET_LEAK already published on temp\n",
        "already published SECRET_LEAK",
    )
    git(work, "push", "origin", "temp-published")

    git(work, "checkout", "main")
    git(work, "merge", "--no-ff", "temp-published", "-m", "merge published temp")
    commit(work, "clean.txt", "new clean change\n", "clean local follow-up")

    prompts: list[str] = []
    rc, _ = _gate(work, host_toml, "origin", "main", prompts=prompts)
    assert rc == 0 and len(prompts) == 1
    assert "SECRET_LEAK" not in prompts[0]
    assert "clean local follow-up" in prompts[0]
    git(work, "push", "origin", "main")

    commit(work, "new_leak.txt", "fresh SECRET_LEAK\n", "fresh leak")
    rc, err = _gate(work, host_toml, "origin", "main")
    assert rc == 1 and "SECRET_LEAK" in err

    git(work, "reset", "--hard", "HEAD~1")
    other = tmp_path / "same" / "other"
    subprocess.run(
        ["git", "clone", "-b", "main", str(bare), str(other)],
        check=True,
        capture_output=True,
    )
    git(other, "config", "user.name", "Other")
    git(other, "config", "user.email", "other@example.com")
    commit(other, "remote_only.txt", "remote move\n", "unfetched remote commit")
    git(other, "push", "origin", "main")

    commit(work, "local_force.txt", "clean force push\n", "clean force push")
    force_prompts: list[str] = []
    rc, _ = _gate(work, host_toml, "--force", "origin", "main", prompts=force_prompts)
    assert rc == 0 and len(force_prompts) == 1
    assert "SECRET_LEAK" not in force_prompts[0]
    assert "clean force push" in force_prompts[0]


def test_public_github_other_remote_excluded_for_new_and_existing_refs(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _bare, work = init_pair(tmp_path / "pub")
    up_bare = _make_remote_with_commit(
        tmp_path / "pub",
        "upstream",
        "up.txt",
        "upstream SECRET_LEAK comment\n",
        "upstream SECRET_LEAK commit",
    )
    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite", extra_toml=GATE_ALL_REMOTES
    )

    commit(work, "base.txt", "fork base\n", "fork base")
    git(work, "push", "origin", "main")

    git(work, "remote", "add", "upstream", str(up_bare))
    git(work, "fetch", "upstream")
    git(
        work,
        "remote",
        "set-url",
        "upstream",
        "https://github.com/PublicOrg/Upstream.git",
    )

    asked: list[str] = []
    _bind_public_github_bares(monkeypatch, {"publicorg/upstream": up_bare}, asked)

    git(work, "checkout", "-b", "catch-up")
    git(
        work,
        "merge",
        "--allow-unrelated-histories",
        "upstream/main",
        "-m",
        "sync upstream",
    )
    commit(work, "fork.txt", "clean fork work\n", "clean fork commit")

    prompts_new: list[str] = []
    rc, _ = _gate(work, host_toml, "origin", "catch-up", prompts=prompts_new)
    assert rc == 0
    assert asked == ["publicorg/upstream"]
    assert len(prompts_new) == 1
    assert "SECRET_LEAK" not in prompts_new[0]
    assert "clean fork commit" in prompts_new[0]

    asked.clear()
    git(work, "checkout", "main")
    git(work, "merge", "--ff-only", "catch-up")
    git(work, "branch", "catch-up-2", "catch-up")
    prompts_multi: list[str] = []
    rc, _ = _gate(
        work, host_toml, "origin", "main", "catch-up-2", prompts=prompts_multi
    )
    assert rc == 0
    assert asked == ["publicorg/upstream"]
    assert len(prompts_multi) == 2
    assert all("SECRET_LEAK" not in p for p in prompts_multi)

    git(work, "push", "origin", "main")
    commit(work, "up.txt", "fork conflict edit\n", "fork edits up.txt")
    git(work, "push", "origin", "main")

    up_src = tmp_path / "pub" / "upstream_src"
    commit(up_src, "up.txt", "upstream v2 edit\n", "upstream v2")
    git(up_src, "push", "origin", "main")
    git(work, "remote", "set-url", "upstream", str(up_bare))
    git(work, "fetch", "upstream")
    git(
        work,
        "remote",
        "set-url",
        "upstream",
        "https://github.com/PublicOrg/Upstream.git",
    )

    subprocess.run(
        ["git", "-C", str(work), "merge", "--no-commit", "upstream/main"],
        capture_output=True,
        check=False,
    )
    commit(work, "up.txt", "evil resolution SECRET_LEAK\n", "merge upstream v2")
    rc, err = _gate(work, host_toml, "origin", "main")
    assert rc == 1 and "SECRET_LEAK" in err


def test_private_unconfirmed_non_github_and_triangular_remotes_stay_scanned(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite", extra_toml=GATE_ALL_REMOTES
    )
    empty_public_bare = _make_remote_with_commit(
        tmp_path, "empty_pub", "pub.txt", "public only\n", "public commit"
    )
    asked: list[str] = []
    _bind_public_github_bares(
        monkeypatch, {"aaa-public/public-repo": empty_public_bare}, asked
    )

    cases = [
        (
            "priv-gh",
            "git@github.com:private-org/secret-repo.git",
            None,
            ["private-org/secret-repo"],
        ),
        ("gitlab-up", "https://gitlab.com/other-org/repo.git", None, []),
        ("local-up", None, None, []),
        (
            "tri-up",
            "https://github.com/aaa-public/public-repo.git",
            "git@github.com:private-org/secret-repo.git",
            ["aaa-public/public-repo"],
        ),
    ]
    for remote_name, fetch_url, push_url, expected in cases:
        asked.clear()
        case_dir = tmp_path / remote_name
        _bare, work = init_pair(case_dir)
        other_bare = _make_remote_with_commit(
            case_dir, "other", "priv.txt", "private SECRET_LEAK\n", "private commit"
        )
        commit(work, "base.txt", "base\n", "base")
        git(work, "push", "origin", "main")

        git(work, "remote", "add", remote_name, str(other_bare))
        git(work, "fetch", remote_name)
        if fetch_url is not None:
            git(work, "remote", "set-url", remote_name, fetch_url)
        if push_url is not None:
            git(work, "remote", "set-url", "--push", remote_name, push_url)

        git(
            work,
            "merge",
            "--allow-unrelated-histories",
            f"{remote_name}/main",
            "-m",
            f"merge {remote_name}",
        )
        rc, err = _gate(work, host_toml, "origin", "main")
        assert rc == 1 and "SECRET_LEAK" in err, remote_name
        assert asked == expected, remote_name


def test_pr180_regressions_i01_i02_i03_i04_stay_scanned(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite", extra_toml=GATE_ALL_REMOTES
    )
    pub_bare = _make_remote_with_commit(
        tmp_path / "pub_seed", "pub", "p.txt", "public\n", "public only"
    )
    asked: list[str] = []
    _bind_public_github_bares(monkeypatch, {"public-org/repo": pub_bare}, asked)

    # I01: Private remote URL changed to public GitHub repo while stale tracking refs remain.
    _b1, w1 = init_pair(tmp_path / "i01")
    priv1 = _make_remote_with_commit(
        tmp_path / "i01", "priv", "s.txt", "I01 SECRET_LEAK\n", "i01 private"
    )
    commit(w1, "base.txt", "base\n", "base")
    git(w1, "push", "origin", "main")
    git(w1, "remote", "add", "upstream", str(priv1))
    git(w1, "fetch", "upstream")
    git(w1, "remote", "set-url", "upstream", "https://github.com/public-org/repo.git")
    git(w1, "merge", "--allow-unrelated-histories", "upstream/main", "-m", "merge i01")
    rc1, err1 = _gate(w1, host_toml, "origin", "main")
    assert rc1 == 1 and "SECRET_LEAK" in err1

    # I02: Force-push after remote set-url when new remote tip is missing locally.
    _old2, w2 = init_pair(tmp_path / "i02")
    new2 = _make_remote_with_commit(
        tmp_path / "i02", "new_remote", "n.txt", "unrelated tip\n", "unfetched tip"
    )
    commit(w2, "s.txt", "I02 SECRET_LEAK\n", "i02 old private")
    git(w2, "push", "origin", "main")
    git(w2, "remote", "set-url", "origin", str(new2))
    rc2, err2 = _gate(w2, host_toml, "--force", "origin", "main")
    assert rc2 == 1 and "SECRET_LEAK" in err2

    # I03: Overlapping remote names (private `upstream` branch `public/main` vs `upstream/public`).
    _b3, w3 = init_pair(tmp_path / "i03")
    priv3 = _make_remote_with_commit(
        tmp_path / "i03",
        "priv3",
        "s.txt",
        "I03 SECRET_LEAK\n",
        "i03 private on public/main",
        branch="public/main",
    )
    git(w3, "remote", "add", "upstream", str(priv3))
    git(w3, "fetch", "upstream")
    git(w3, "remote", "set-url", "upstream", "git@github.com:private-org/secret.git")
    git(
        w3, "remote", "add", "upstream/public", "https://github.com/public-org/repo.git"
    )
    git(
        w3,
        "checkout",
        "--no-track",
        "-B",
        "main",
        "refs/remotes/upstream/public/main",
    )
    rc3, err3 = _gate(w3, host_toml, "origin", "main")
    assert rc3 == 1 and "SECRET_LEAK" in err3

    # I04: Old and new repos share main tip while stale other branch holds private commits.
    _old4, w4 = init_pair(tmp_path / "i04")
    new4 = tmp_path / "i04" / "new4.git"
    init_bare(new4)
    commit(w4, "base.txt", "shared main\n", "shared main")
    git(w4, "push", "origin", "main")
    git(w4, "push", str(new4), "main")
    git(w4, "checkout", "-b", "priv-branch")
    commit(w4, "s.txt", "I04 SECRET_LEAK\n", "i04 private commit")
    git(w4, "push", "origin", "priv-branch")
    git(w4, "remote", "set-url", "origin", str(new4))
    git(w4, "checkout", "main")
    git(w4, "merge", "--no-ff", "priv-branch", "-m", "merge old private branch")
    rc4, err4 = _gate(w4, host_toml, "origin", "main")
    assert rc4 == 1 and "SECRET_LEAK" in err4


def test_ref_name_and_tag_message_leaks_stay_blocked_when_commits_excluded(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite", extra_toml=GATE_ALL_REMOTES
    )
    _bare, work = init_pair(tmp_path / "meta")
    up_bare = _make_remote_with_commit(
        tmp_path / "meta", "upstream", "up.txt", "public upstream\n", "upstream commit"
    )
    asked: list[str] = []
    _bind_public_github_bares(monkeypatch, {"public-org/repo": up_bare}, asked)

    git(work, "remote", "add", "upstream", str(up_bare))
    git(work, "fetch", "upstream")
    git(work, "remote", "set-url", "upstream", "https://github.com/public-org/repo.git")
    git(work, "checkout", "-b", "from-public", "upstream/main")

    rc, err = _gate(work, host_toml, "origin", "HEAD:refs/heads/feat/SECRET_LEAK")
    assert rc == 1 and "SECRET_LEAK" in err

    git(work, "tag", "-a", "v-leak", "-m", "tag body SECRET_LEAK")
    rc, err = _gate(work, host_toml, "origin", "v-leak")
    assert rc == 1 and "SECRET_LEAK" in err

    git(work, "tag", "-a", "v-clean", "-m", "clean release tag")
    rc, _ = _gate(work, host_toml, "origin", "v-clean")
    assert rc == 0

    git(work, "push", "origin", "from-public")
    rc, _ = _gate(work, host_toml, "origin", "from-public:refs/heads/mirror-clean")
    assert rc == 0


@pytest.mark.parametrize("merge", [False, True])
def test_classifier_sees_only_original_changes(
    tmp_path: Path,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
    merge: bool,
) -> None:
    bare, work = init_pair(tmp_path)
    upstream = tmp_path / "upstream.git"
    commit(work, "base", "common\n", "base")
    git(work, "branch", "fork")
    commit(work, "public", "published upstream\n", "public")
    git(work, "clone", "--bare", ".", str(upstream))
    git(work, "remote", "add", "upstream", "https://github.com/public/repo.git")
    _bind_public_github_bares(monkeypatch, {"public/repo": upstream}, [])
    git(work, "checkout", "fork")
    if merge:
        commit(work, "published", "published fork work\n", "fork")
    git(work, "push", "origin", "fork")
    if merge:
        commit(work, "local", "original\n", "local")
    git(work, "merge", "main", "-m", "merge upstream")
    if not merge:
        commit(work, "local", "original\n", "local")

    # The remote also has a tag that this repository has never fetched. Git's older
    # protocol serves only the tag itself by ID, not the commit that it points to.
    _make_remote_with_commit(tmp_path, "other", "o.txt", "other\n", "other", "other")
    git(tmp_path / "other_src", "tag", "-a", "v1", "-m", "v1")
    git(tmp_path / "other_src", "push", str(bare), "v1")
    git(work, "config", "protocol.version", "0")

    host = host_config_writer.sample(
        panel={"classifier": "b"},
        extra_toml=(
            '[privacy_check]\nmode = "inline"\nclassifier = "a"\n'
            "gate_all_git_remotes = true\n"
            '[classifiers.gate]\nquestion = "Allow?"\n'
            'choices = [{name="pass",meaning="ok"},{name="reject",meaning="bad"}]\n'
            '[[push_gate.checks]]\nclassifier = "gate"\nblock_choices = ["reject"]\n'
        ),
    )
    diffs: list[str] = []

    def runner(req: SeatRequest) -> SeatResult:
        if req.seat.name == "a":
            return SeatResult(reply='{"choice":"clean","reason":"ok"}')
        code = next(iter(req.mounts.values()))
        diffs.append(git(code, "diff", "--cached", "--name-only", "HEAD"))
        return SeatResult(reply='{"choice":"pass","reason":"ok"}')

    err = io.StringIO()
    rc = run_git_push_gate(
        ["-C", str(work), "push", "origin", "fork"],
        host_config=host,
        runner_override={"fake": runner},
        stderr=err,
    )
    assert rc == 0, err.getvalue()
    assert diffs == ["local"]


def _dated_commit(
    repo: Path, filename: str, content: str, message: str, ts: int
) -> str:
    (repo / filename).write_text(content, encoding="utf-8")
    git(repo, "add", filename)
    env = {
        **os.environ,
        "GIT_AUTHOR_DATE": f"{ts} +0000",
        "GIT_COMMITTER_DATE": f"{ts} +0000",
    }
    git(repo, "commit", "-m", message, env=env)
    return git(repo, "rev-parse", "HEAD")


def test_push_gate_excludes_all_published_merge_parents_on_new_and_existing_branches(
    tmp_path: Path, host_config_writer: Any
) -> None:
    _, work = init_pair(tmp_path)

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
    fork_tip = git(work, "rev-parse", "HEAD")
    git(work, "push", "origin", "main")

    git(work, "checkout", "-b", "upstream-main", base)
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
    up_tip = git(work, "rev-parse", "HEAD")
    git(work, "push", "origin", "upstream-main")

    staging = tmp_path / "new" / "staging"
    host_toml = host_config_writer(
        "host.toml",
        limits={"staging_dir": staging},
        runs_database=tmp_path / "runs.sqlite",
        profiles={"fast": ("fake", "m-fast"), "judge": ("fake", "m-judge")},
        panel={"finders": ["fast"], "voters": ["fast"], "classifier": "judge"},
        extra_toml=(
            GATE_ALL_REMOTES + "[classifiers.gate]\n"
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
            diffs.append(git(code, "diff", "--cached", "--name-only", "HEAD"))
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

    git(work, "checkout", "-b", "catch-up", fork_tip)
    git(
        work, "merge", "--no-ff", "upstream-main", "-m", "merge upstream", env=merge_env
    )
    rc, err, prompts, diffs = _run_gate("origin", "catch-up")
    assert rc == 0, err
    assert len(prompts) == 1
    assert "SECRET_LEAK" not in prompts[0]
    assert "merge upstream" in prompts[0]
    assert diffs == []

    git(work, "checkout", "-b", "catch-up-plus")
    _dated_commit(work, "local_top.txt", "clean local\n", "clean follow-up", 1700003010)
    rc, err, prompts, diffs = _run_gate("origin", "catch-up-plus")
    assert rc == 0, err
    assert len(prompts) == 1
    assert "SECRET_LEAK" not in prompts[0]
    assert "clean follow-up" in prompts[0]
    assert diffs == ["local_top.txt"]

    git(work, "checkout", "-b", "diamond-right", up_tip)
    _dated_commit(work, "right_local.txt", "right\n", "right local", 1700002500)
    git(work, "checkout", "-b", "diamond", fork_tip)
    _dated_commit(work, "left_local.txt", "left\n", "left local", 1700001500)
    git(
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

    git(work, "checkout", "upstream-main")
    git(work, "merge", "--no-ff", "main", "-m", "merge older main", env=merge_env)
    rc, err, prompts, diffs = _run_gate("origin", "upstream-main")
    assert rc == 0, err
    assert len(prompts) == 1
    assert "SECRET_LEAK" not in prompts[0]
    assert "merge older main" in prompts[0]
    assert diffs == []

    git(work, "checkout", "-b", "unpublished-side", base)
    _dated_commit(
        work,
        "unpub.txt",
        "unpublished SECRET_LEAK\n",
        "unpublished leak",
        1700001200,
    )
    git(work, "checkout", "-b", "catch-up-unpub", up_tip)
    git(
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

    git(work, "checkout", "-b", "catch-up-evil", fork_tip)
    git(work, "merge", "--no-ff", "--no-commit", "upstream-main", env=merge_env)
    _dated_commit(
        work,
        "base.txt",
        "evil resolution SECRET_LEAK\n",
        "evil merge",
        1700003020,
    )
    rc, err, _prompts, _diffs = _run_gate("origin", "catch-up-evil")
    assert rc == 1 and "SECRET_LEAK" in err


def _import_history(work: Path, history: list[tuple[str, int, list[str]]]) -> None:
    """Create one tagged commit per (name, date, parents) entry."""
    stream = ""
    for name, ts, parents in history:
        links = [f"from refs/tags/{p}" for p in parents[:1]]
        links += [f"merge refs/tags/{p}" for p in parents[1:]]
        stream += (
            f"commit refs/tags/{name}\ncommitter T <t@example.com> {ts} +0000\n"
            f"data <<E\nmsg-{name}-end\nE\n"
            + "".join(f"{link}\n" for link in links)
            + f"M 100644 inline {name}.txt\ndata 1\nx\n\n"
        )
    subprocess.run(
        ["git", "-C", str(work), "fast-import", "--quiet"],
        input=stream.encode(),
        check=True,
    )


def _chain(
    name: str, count: int, ts: int, parent: str
) -> list[tuple[str, int, list[str]]]:
    names = [parent, *(f"{name}{i}" for i in range(count))]
    return [(names[i + 1], ts + i, [names[i]]) for i in range(count)]


def _stacked_merges_beside_a_published_merge() -> tuple[Any, list[str], list[str]]:
    history = [
        ("base", 0, []),
        *_chain("a", 6, 10, "base"),
        *_chain("b", 6, 20, "base"),
    ]
    history += [("published", 300, ["a5", "b5"]), *_chain("main", 30, 1000, "base")]
    published = [name for name, _, _ in history]
    tip = "main29"
    for i in range(10):
        ts = 2000 + 10 * i
        history += [(f"left{i}", ts, [tip]), (f"right{i}", ts + 1, [tip])]
        tip = f"join{i}"
        history.append((tip, ts + 2, [f"left{i}", f"right{i}"]))
    return (
        [*history, ("head", 3000, [tip, "published"])],
        published,
        ["main29", "published"],
    )


def _sides_with_an_unnamed_published_fork_point() -> tuple[Any, list[str], list[str]]:
    history = [("base", 0, []), ("fork", 5000, ["base"]), *_chain("up", 5, 100, "fork")]
    published = [name for name, _, _ in history]
    history += _chain("local", 14, 6000, "fork")
    return [*history, ("head", 9000, ["local13", "up4"])], published, ["base", "up4"]


@pytest.mark.parametrize(
    "graph",
    [
        _stacked_merges_beside_a_published_merge,
        _sides_with_an_unnamed_published_fork_point,
    ],
)
def test_check_reads_published_commits_exactly_and_leaves_the_repository_alone(
    tmp_path: Path, host_config_writer: Any, graph: Any
) -> None:
    bare, work = init_pair(tmp_path)
    history, published, remote_tips = graph()
    _import_history(work, history)
    refs = [f"refs/tags/{tip}:refs/heads/{tip}" for tip in remote_tips]
    git(work, "push", "origin", *refs)
    # The remote also has history and tags that this repository has never fetched.
    other = _make_remote_with_commit(tmp_path, "other", "o.txt", "other\n", "other")
    git(other, "tag", "-a", "head", "-m", "not the local tag", "main")
    git(other, "push", str(bare), "main", "refs/tags/head")

    for key, value in {
        "fetch.negotiationAlgorithm": "skipping",
        "fetch.prune": "true",
        "fetch.pruneTags": "true",
    }.items():
        git(work, "config", key, value)

    def state() -> tuple[str, str, list[str]]:
        files = sorted(str(p.relative_to(work)) for p in work.rglob("*"))
        return git(work, "for-each-ref"), git(work, "config", "-l", "--local"), files

    before = state()
    prompts: list[str] = []
    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite", extra_toml=GATE_ALL_REMOTES
    )
    rc, err = _gate(
        work, host_toml, "origin", "head^{commit}:refs/heads/new", prompts=prompts
    )
    assert rc == 0, err
    assert state() == before
    checked = {name for name, _, _ in history if f"msg-{name}-end" in "".join(prompts)}
    assert checked == {name for name, _, _ in history} - set(published)


@pytest.mark.parametrize(
    ("depth", "change"),
    [
        (1, None),
        (1, "amended"),
        (1, "fetched again"),
        (2, "fetched again"),
        (1, "other remote"),
    ],
)
def test_push_from_a_shallow_clone_checks_only_new_commits_or_asks_for_history(
    tmp_path: Path, host_config_writer: Any, depth: int, change: str | None
) -> None:
    bare, work = init_pair(tmp_path)
    commit(work, "old.txt", "old\n", "published SECRET_LEAK")
    commit(work, "tip.txt", "tip\n", "published tip")
    git(work, "push", "origin", "main")
    shallow = tmp_path / "shallow"
    git(
        tmp_path, "clone", f"--depth={depth}", "-b", "main", bare.as_uri(), str(shallow)
    )
    git(shallow, "config", "user.name", "Test")
    git(shallow, "config", "user.email", "test@example.com")
    if change == "amended":
        git(shallow, "commit", "--amend", "-m", "new work")
    else:
        commit(shallow, "new.txt", "new\n", "new work")
    if change == "fetched again":  # Local main has no link to the new tip of main.
        commit(work, "more.txt", "more\n", "published SECRET_LEAK again")
        commit(work, "last.txt", "last\n", "published last")
        git(work, "push", "origin", "main")
        git(shallow, "fetch", "--depth=1", "origin", "main")
    elif change == "other remote":
        other = _make_remote_with_commit(tmp_path, "other", "o.txt", "o\n", "other")
        git(shallow, "remote", "set-url", "origin", str(other))

    prompts: list[str] = []
    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite", extra_toml=GATE_ALL_REMOTES
    )
    rc, err = _gate(shallow, host_toml, "origin", "HEAD:new", prompts=prompts)
    if change in {"fetched again", "other remote"}:
        assert rc == 1 and "git fetch --unshallow" in err and not prompts
        return
    assert rc == 0, err
    assert "new work" in prompts[0] and "published tip" not in prompts[0]


@pytest.mark.parametrize("staging", ["/proc", "/dev/null/stage"])
def test_push_gate_prints_why_staging_dir_is_unusable(
    tmp_path: Path, host_config_writer: Any, staging: str
) -> None:
    _, work = init_pair(tmp_path)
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


def test_push_gate_locks_and_reaps_staging_dir(
    tmp_path: Path, host_config_writer: Any
) -> None:
    import sys

    from agentkit.agent import try_lock_file
    from agentkit.review._workspace.stage import _SENTINEL

    _, work = init_pair(tmp_path)
    _dated_commit(work, "a.txt", "a\n", "a", 1700000000)

    staging = tmp_path / "staging"
    stale_pg = staging / "agentkit-review-push-gate-stale"
    stale_pg.mkdir(parents=True)
    (stale_pg / _SENTINEL).write_text("", encoding="ascii")
    (stale_pg / "leftover.txt").write_text("old\n", encoding="utf-8")

    observed: dict[str, bool] = {}

    def _is_stage_locked(stage_dir: Path) -> bool:
        if sys.platform == "win32":
            lock_fd = try_lock_file(stage_dir / _SENTINEL)
            if lock_fd is None:
                return True
            os.close(lock_fd)
            return False
        import fcntl

        from agentkit.review._workspace.stage import _DIR_FLAGS

        fd = os.open(stage_dir, _DIR_FLAGS)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return False
            except BlockingIOError:
                return True
        finally:
            os.close(fd)

    def _runner(_req: SeatRequest) -> SeatResult:
        dirs = list(staging.glob("agentkit-review-push-gate-*"))
        observed["reaped_stale"] = not stale_pg.exists()
        observed["one_stage"] = len(dirs) == 1
        if dirs:
            stage = dirs[0]
            observed["has_sentinel"] = (stage / _SENTINEL).is_file()
            observed["locked"] = _is_stage_locked(stage)
        return SeatResult(reply='{"choice": "clean", "reason": "ok"}')

    host_toml = host_config_writer.privacy(
        limits={"staging_dir": staging},
        runs_database=tmp_path / "runs.sqlite",
        extra_toml=GATE_ALL_REMOTES,
    )
    err = io.StringIO()
    rc = run_git_push_gate(
        ["-C", str(work), "push", "origin", "main"],
        host_config=host_toml,
        runner_override={"fake": _runner},
        stderr=err,
    )
    assert rc == 0, err.getvalue()
    assert observed == {
        "reaped_stale": True,
        "one_stage": True,
        "has_sentinel": True,
        "locked": True,
    }
    assert list(staging.iterdir()) == []

    nested_stage = staging / "agentkit-review-pr-repo-held"
    nested_stage.mkdir(parents=True)
    (nested_stage / _SENTINEL).write_text("", encoding="ascii")
    _, nested_work = init_pair(nested_stage)
    _dated_commit(nested_work, "b.txt", "b\n", "b", 1700000001)
    rc2 = run_git_push_gate(
        ["-C", str(nested_work), "push", "origin", "main"],
        host_config=host_toml,
        runner_override={"fake": _runner},
        stderr=io.StringIO(),
    )
    assert rc2 == 0
    assert (nested_work / "b.txt").is_file()


def test_push_gate_preserves_host_owned_paths(
    tmp_path: Path, host_config_writer: Any
) -> None:
    from agentkit.review._workspace.stage import _SENTINEL

    staging = tmp_path / "staging"

    def _holder(name: str) -> Path:
        holder = staging / name
        holder.mkdir(parents=True)
        (holder / _SENTINEL).write_text("", encoding="ascii")
        return holder

    stale = _holder("agentkit-review-push-gate-stale")
    (stale / "leftover.txt").write_text("stale\n", encoding="utf-8")

    _, work = init_pair(tmp_path)
    _dated_commit(work, "a.txt", "a\n", "a", 1700000000)

    runs_db = _holder("agentkit-review-push-gate-runsdb") / "runs.sqlite"
    runs_marker = runs_db.parent / "keep.txt"
    runs_marker.write_text("keep\n", encoding="utf-8")
    calls_db = _holder("agentkit-review-push-gate-callsdb") / "calls.sqlite"
    calls_marker = calls_db.parent / "keep.txt"
    calls_marker.write_text("keep\n", encoding="utf-8")
    runner_py = _holder("agentkit-review-push-gate-runner") / "custom_runner.py"
    runner_py.write_text(
        "from agentkit.review import SeatResult\n"
        "def run(req):\n"
        '    return SeatResult(reply=\'{"choice": "clean", "reason": "ok"}\')\n',
        encoding="utf-8",
    )
    auth_file = _holder("agentkit-review-push-gate-auth") / "creds.json"
    auth_file.write_text(
        '{"token": "secret-token-value-1234567890"}\n', encoding="utf-8"
    )

    host_toml = host_config_writer(
        "push_host.toml",
        limits={"staging_dir": staging},
        runs_database=runs_db,
        calls_database=calls_db,
        runners={"custom": (runner_py, "run")},
        profiles={"fast": ("custom", "m-fast")},
        panel={"finders": ["fast"], "voters": ["fast"], "classifier": "fast"},
        extra_toml=(
            GATE_ALL_REMOTES
            + f'[harnesses.claude]\nauth_files = ["{auth_file.as_posix()}"]\n'
        ),
    )

    err = io.StringIO()
    rc = run_git_push_gate(
        ["-C", str(work), "push", "origin", "main"],
        host_config=host_toml,
        stderr=err,
    )
    assert rc == 0, err.getvalue()
    assert not stale.exists()
    assert runs_db.is_file()
    assert runs_marker.is_file()
    assert calls_db.is_file()
    assert calls_marker.is_file()
    assert runner_py.is_file()
    assert auth_file.is_file()


def test_push_gate_preserves_linked_worktree_in_sentinel_stage(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentkit.review._workspace.stage import _SENTINEL

    staging = tmp_path / "staging"

    def _holder(name: str) -> Path:
        holder = staging / name
        holder.mkdir(parents=True)
        (holder / _SENTINEL).write_text("", encoding="ascii")
        return holder

    bare, main_work = init_pair(tmp_path / "outside")
    _dated_commit(main_work, "base.txt", "base\n", "base", 1700000000)
    git(main_work, "push", "origin", "main")

    wt_stage = _holder("agentkit-review-run-wt")
    wt = wt_stage / "wt"
    git(main_work, "worktree", "add", "-b", "wt-branch", str(wt))
    _dated_commit(wt, "wt.txt", "wt commit\n", "wt commit", 1700000010)
    uncommitted = wt / "uncommitted.txt"
    uncommitted.write_text("keep wip\n", encoding="utf-8")

    stale = _holder("agentkit-review-push-gate-stale")
    (stale / "leftover.txt").write_text("old\n", encoding="utf-8")

    host_toml = host_config_writer.privacy(
        limits={"staging_dir": staging},
        runs_database=tmp_path / "runs.sqlite",
        extra_toml=GATE_ALL_REMOTES,
    )

    err = io.StringIO()
    rc = run_git_push_gate(
        ["-C", str(wt), "push", "origin", "wt-branch"],
        host_config=host_toml,
        cwd=tmp_path,
        runner_override={"fake": leak_runner()},
        stderr=err,
        execute=True,
    )
    assert rc == 0, err.getvalue()
    assert not stale.exists()
    assert wt.is_dir()
    assert uncommitted.read_text(encoding="utf-8") == "keep wip\n"
    assert git(bare, "rev-parse", "refs/heads/wt-branch") == git(
        wt, "rev-parse", "HEAD"
    )

    # Process cwd inside linked worktree (cwd=None, no -C).
    _dated_commit(wt, "wt2.txt", "wt2\n", "wt2 commit", 1700000020)
    stale2 = _holder("agentkit-review-push-gate-stale2")
    with monkeypatch.context() as mp:
        mp.chdir(wt)
        err2 = io.StringIO()
        rc2 = run_git_push_gate(
            ["push", "origin", "wt-branch"],
            host_config=host_toml,
            runner_override={"fake": leak_runner()},
            stderr=err2,
            execute=True,
        )
    assert rc2 == 0, err2.getvalue()
    assert not stale2.exists()
    assert uncommitted.read_text(encoding="utf-8") == "keep wip\n"
    assert git(bare, "rev-parse", "refs/heads/wt-branch") == git(
        wt, "rev-parse", "HEAD"
    )

    # Raw -C symlink inside a sentinel-marked stage pointing to an external worktree.
    ext_wt = tmp_path / "outside" / "ext-wt"
    git(main_work, "worktree", "add", "-b", "ext-branch", str(ext_wt))
    _dated_commit(ext_wt, "ext.txt", "ext\n", "ext commit", 1700000030)
    sym_stage = _holder("agentkit-review-run-sym")
    wt_link = sym_stage / "wt-link"
    try:
        os.symlink(ext_wt, wt_link)
    except OSError:
        wt_link = None
    if wt_link is not None:
        stale3 = _holder("agentkit-review-push-gate-stale3")
        err3 = io.StringIO()
        rc3 = run_git_push_gate(
            ["-C", str(wt_link), "push", "origin", "ext-branch"],
            host_config=host_toml,
            cwd=tmp_path,
            runner_override={"fake": leak_runner()},
            stderr=err3,
            execute=True,
        )
        assert rc3 == 0, err3.getvalue()
        assert not stale3.exists()
        assert wt_link.is_symlink()
        assert git(bare, "rev-parse", "refs/heads/ext-branch") == git(
            ext_wt, "rev-parse", "HEAD"
        )

    # Detached --git-dir outside staging with --work-tree inside a sentinel-marked stage.
    det_git = tmp_path / "outside" / "detached.git"
    det_stage = _holder("agentkit-review-run-detwt")
    det_wt = det_stage / "wt"
    det_wt.mkdir()
    det_base = ["git", f"--git-dir={det_git}", f"--work-tree={det_wt}"]
    subprocess.run([*det_base, "init", "-b", "det"], check=True, capture_output=True)
    subprocess.run(
        ["git", f"--git-dir={det_git}", "config", "user.name", "Test"], check=True
    )
    subprocess.run(
        ["git", f"--git-dir={det_git}", "config", "user.email", "t@e"], check=True
    )
    subprocess.run(
        ["git", f"--git-dir={det_git}", "remote", "add", "origin", str(bare)],
        check=True,
    )
    (det_wt / "det.txt").write_text("det\n", encoding="utf-8")
    subprocess.run([*det_base, "add", "det.txt"], check=True)
    subprocess.run(
        [*det_base, "commit", "-m", "det commit"], check=True, capture_output=True
    )
    det_wip = det_wt / "wip.txt"
    det_wip.write_text("det wip\n", encoding="utf-8")
    stale4 = _holder("agentkit-review-push-gate-stale4")

    err4 = io.StringIO()
    rc4 = run_git_push_gate(
        [f"--git-dir={det_git}", f"--work-tree={det_wt}", "push", "origin", "det"],
        host_config=host_toml,
        cwd=tmp_path,
        runner_override={"fake": leak_runner()},
        stderr=err4,
        execute=True,
    )
    assert rc4 == 0, err4.getvalue()
    assert not stale4.exists()
    assert det_wip.read_text(encoding="utf-8") == "det wip\n"
    assert (
        git(bare, "rev-parse", "refs/heads/det")
        == subprocess.run(
            ["git", f"--git-dir={det_git}", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )


def test_push_gate_preserves_local_destination_in_sentinel_stage(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentkit.review._workspace.stage import _SENTINEL

    staging = tmp_path / "staging"

    def _holder(name: str) -> Path:
        holder = staging / name
        holder.mkdir(parents=True)
        (holder / _SENTINEL).write_text("", encoding="ascii")
        return holder

    _, work = init_pair(tmp_path / "source")
    head_sha = _dated_commit(work, "a.txt", "clean\n", "init", 1700000000)

    host_toml = host_config_writer.privacy(
        limits={"staging_dir": staging},
        runs_database=tmp_path / "runs.sqlite",
        extra_toml=GATE_ALL_REMOTES,
    )

    # 1. Direct local bare destination inside a sentinel-marked stage.
    dest_stage = _holder("agentkit-review-push-gate-dest")
    dest_bare = init_bare(dest_stage / "remote.git")
    git(work, "remote", "set-url", "origin", str(dest_bare))
    stale = _holder("agentkit-review-push-gate-stale")
    (stale / "old.txt").write_text("old\n", encoding="utf-8")

    err = io.StringIO()
    rc = run_git_push_gate(
        ["-C", str(work), "push", "origin", "main"],
        host_config=host_toml,
        runner_override={"fake": leak_runner()},
        stderr=err,
        execute=True,
    )
    assert rc == 0, err.getvalue()
    assert not stale.exists()
    assert dest_bare.is_dir()
    assert git(dest_bare, "rev-parse", "refs/heads/main") == head_sha

    # 2. file:// URL with percent-encoded spaces inside a sentinel-marked stage.
    file_stage = _holder("agentkit-review-run-filedest")
    space_bare = init_bare(file_stage / "dest repo.git")
    err_file = io.StringIO()
    rc_file = run_git_push_gate(
        ["-C", str(work), "push", space_bare.as_uri(), "main"],
        host_config=host_toml,
        runner_override={"fake": leak_runner()},
        stderr=err_file,
        execute=True,
    )
    assert rc_file == 0, err_file.getvalue()
    assert space_bare.is_dir()
    assert git(space_bare, "rev-parse", "refs/heads/main") == head_sha

    # 3. Local path omitting the .git suffix.
    noext_stage = _holder("agentkit-review-run-noext")
    noext_bare = init_bare(noext_stage / "target.git")
    err_noext = io.StringIO()
    rc_noext = run_git_push_gate(
        ["-C", str(work), "push", str(noext_stage / "target"), "main"],
        host_config=host_toml,
        runner_override={"fake": leak_runner()},
        stderr=err_noext,
        execute=True,
    )
    assert rc_noext == 0, err_noext.getvalue()
    assert noext_bare.is_dir()
    assert git(noext_bare, "rev-parse", "refs/heads/main") == head_sha

    # 4. Relative local destination path.
    rel_stage = _holder("agentkit-review-run-reldest")
    rel_bare = init_bare(rel_stage / "rel.git")
    rel_url = os.path.relpath(rel_bare, work)
    err_rel = io.StringIO()
    rc_rel = run_git_push_gate(
        ["-C", str(work), "push", rel_url, "main"],
        host_config=host_toml,
        runner_override={"fake": leak_runner()},
        stderr=err_rel,
        execute=True,
    )
    assert rc_rel == 0, err_rel.getvalue()
    assert rel_bare.is_dir()
    assert git(rel_bare, "rev-parse", "refs/heads/main") == head_sha

    # 5. Multi-pushurl remote where the second pushurl lives inside a sentinel-marked stage.
    out_bare = init_bare(tmp_path / "outside-first.git")
    multi_stage = _holder("agentkit-review-push-gate-multi")
    second_bare = init_bare(multi_stage / "second.git")
    git(work, "remote", "add", "multi", str(out_bare))
    git(work, "remote", "set-url", "--add", "--push", "multi", str(out_bare))
    git(work, "remote", "set-url", "--add", "--push", "multi", str(second_bare))
    stale2 = _holder("agentkit-review-push-gate-stale2")

    err_multi = io.StringIO()
    rc_multi = run_git_push_gate(
        ["-C", str(work), "push", "multi", "main"],
        host_config=host_toml,
        runner_override={"fake": leak_runner()},
        stderr=err_multi,
        execute=True,
    )
    assert rc_multi == 0, err_multi.getvalue()
    assert not stale2.exists()
    assert git(out_bare, "rev-parse", "refs/heads/main") == head_sha
    assert second_bare.is_dir()
    assert git(second_bare, "rev-parse", "refs/heads/main") == head_sha

    # 6. Named remote whose first pushurl equals its name still protects later pushurls.
    mirror_first = init_bare(work / "mirror")
    mirror_stage = _holder("agentkit-review-push-gate-mirror")
    mirror_second = init_bare(mirror_stage / "second.git")
    git(work, "remote", "add", "mirror", "mirror")
    git(work, "remote", "set-url", "--add", "--push", "mirror", "mirror")
    git(work, "remote", "set-url", "--add", "--push", "mirror", str(mirror_second))
    stale3 = _holder("agentkit-review-push-gate-stale3")

    err_mirror = io.StringIO()
    rc_mirror = run_git_push_gate(
        ["-C", str(work), "push", "mirror", "main"],
        host_config=host_toml,
        runner_override={"fake": leak_runner()},
        stderr=err_mirror,
        execute=True,
    )
    assert rc_mirror == 0, err_mirror.getvalue()
    assert not stale3.exists()
    assert git(mirror_first, "rev-parse", "refs/heads/main") == head_sha
    assert mirror_second.is_dir()
    assert git(mirror_second, "rev-parse", "refs/heads/main") == head_sha

    # 7. Linked worktree `.git` pointer file outside staging whose repo lives in a stage.
    gitfile_stage = _holder("agentkit-review-push-gate-gitfile")
    dest_main = gitfile_stage / "dest-main"
    subprocess.run(
        ["git", "init", "-b", "other", str(dest_main)], check=True, capture_output=True
    )
    git(dest_main, "config", "user.name", "Test")
    git(dest_main, "config", "user.email", "test@example.com")
    _dated_commit(dest_main, "d.txt", "d\n", "dest init", 1700000000)
    ext_dest_wt = tmp_path / "outside-dest-wt"
    git(dest_main, "worktree", "add", "-b", "wt-other", str(ext_dest_wt))
    stale4 = _holder("agentkit-review-push-gate-stale4")

    err_gitfile = io.StringIO()
    rc_gitfile = run_git_push_gate(
        ["-C", str(work), "push", str(ext_dest_wt / ".git"), "main"],
        host_config=host_toml,
        runner_override={"fake": leak_runner()},
        stderr=err_gitfile,
        execute=True,
    )
    assert rc_gitfile == 0, err_gitfile.getvalue()
    assert not stale4.exists()
    assert dest_main.is_dir()
    assert git(dest_main, "rev-parse", "refs/heads/main") == head_sha

    # 8. file:// URL with percent-encoded non-UTF-8 bytes inside a sentinel-marked stage.
    if os.name != "nt":
        nonutf8_stage = _holder("agentkit-review-run-nonutf8")
        nonutf8_bare = Path(os.fsdecode(os.fsencode(nonutf8_stage) + b"/dest\xff.git"))
        init_bare(nonutf8_bare)
        nonutf8_url = f"file://{nonutf8_stage}/dest%ff.git"
        stale5 = _holder("agentkit-review-push-gate-stale5")

        err_nonutf8 = io.StringIO()
        rc_nonutf8 = run_git_push_gate(
            ["-C", str(work), "push", nonutf8_url, "main"],
            host_config=host_toml,
            runner_override={"fake": leak_runner()},
            stderr=err_nonutf8,
            execute=True,
        )
        assert rc_nonutf8 == 0, err_nonutf8.getvalue()
        assert not stale5.exists()
        assert nonutf8_bare.is_dir()
        assert git(nonutf8_bare, "rev-parse", "refs/heads/main") == head_sha

    # 9. Tilde-prefixed local destination (~/...) inside a sentinel-marked stage under HOME.
    tilde_home = tmp_path / "tilde-home"
    tilde_staging = tilde_home / "staging"
    tilde_stage = tilde_staging / "agentkit-review-push-gate-tilde"
    tilde_stage.mkdir(parents=True)
    (tilde_stage / _SENTINEL).write_text("", encoding="ascii")
    tilde_bare = init_bare(tilde_stage / "dest.git")
    tilde_stale = tilde_staging / "agentkit-review-push-gate-stale-tilde"
    tilde_stale.mkdir(parents=True)
    (tilde_stale / _SENTINEL).write_text("", encoding="ascii")
    tilde_host = host_config_writer.privacy(
        "tilde_host.toml",
        limits={"staging_dir": tilde_staging},
        runs_database=tmp_path / "runs-tilde.sqlite",
        extra_toml=GATE_ALL_REMOTES,
    )
    git(
        work,
        "remote",
        "add",
        "tilde-dest",
        "~/staging/agentkit-review-push-gate-tilde/dest.git",
    )
    with monkeypatch.context() as mp:
        mp.setenv("HOME", str(tilde_home))
        mp.setenv("USERPROFILE", str(tilde_home))
        err_tilde = io.StringIO()
        rc_tilde = run_git_push_gate(
            ["-C", str(work), "push", "tilde-dest", "main"],
            host_config=tilde_host,
            runner_override={"fake": leak_runner()},
            stderr=err_tilde,
            execute=True,
        )
    assert rc_tilde == 0, err_tilde.getvalue()
    assert not tilde_stale.exists()
    assert tilde_bare.is_dir()
    assert git(tilde_bare, "rev-parse", "refs/heads/main") == head_sha

    # 10. Path ending in .git that resolves to <name>.git.git inside a sentinel-marked stage.
    dbl_stage = _holder("agentkit-review-run-dblgit")
    dbl_bare = init_bare(dbl_stage / "repo.git.git")
    stale6 = _holder("agentkit-review-push-gate-stale6")
    err_dbl = io.StringIO()
    rc_dbl = run_git_push_gate(
        ["-C", str(work), "push", str(dbl_stage / "repo.git"), "main"],
        host_config=host_toml,
        runner_override={"fake": leak_runner()},
        stderr=err_dbl,
        execute=True,
    )
    assert rc_dbl == 0, err_dbl.getvalue()
    assert not stale6.exists()
    assert dbl_bare.is_dir()
    assert git(dbl_bare, "rev-parse", "refs/heads/main") == head_sha

    # 11. Destination outside staging borrowing alternate objects from a sentinel-marked stage.
    alt_stage = _holder("agentkit-review-run-alt")
    alt_bare = init_bare(alt_stage / "shared.git")
    git(work, "push", str(alt_bare), "main")
    borrowed = tmp_path / "outside-borrowed.git"
    subprocess.run(
        ["git", "clone", "--bare", "--shared", str(alt_bare), str(borrowed)],
        check=True,
        capture_output=True,
    )
    head_sha2 = _dated_commit(work, "b.txt", "clean 2\n", "second", 1700000010)
    stale7 = _holder("agentkit-review-push-gate-stale7")
    err_alt = io.StringIO()
    rc_alt = run_git_push_gate(
        ["-C", str(work), "push", str(borrowed), "main"],
        host_config=host_toml,
        runner_override={"fake": leak_runner()},
        stderr=err_alt,
        execute=True,
    )
    assert rc_alt == 0, err_alt.getvalue()
    assert not stale7.exists()
    assert (alt_bare / "objects").is_dir()
    assert git(borrowed, "rev-parse", "refs/heads/main") == head_sha2

    # 12. Destination outside staging with a symlinked objects directory inside a stage.
    symobj_stage = _holder("agentkit-review-run-symobj")
    symobj_dest = init_bare(tmp_path / "outside-symobj.git")
    symobj_target = symobj_stage / "objects"
    (symobj_dest / "objects").rename(symobj_target)
    try:
        os.symlink(symobj_target, symobj_dest / "objects")
    except OSError:
        symobj_target = None
    if symobj_target is not None:
        stale8 = _holder("agentkit-review-push-gate-stale8")
        err_symobj = io.StringIO()
        rc_symobj = run_git_push_gate(
            ["-C", str(work), "push", str(symobj_dest), "main"],
            host_config=host_toml,
            runner_override={"fake": leak_runner()},
            stderr=err_symobj,
            execute=True,
        )
        assert rc_symobj == 0, err_symobj.getvalue()
        assert not stale8.exists()
        assert symobj_target.is_dir()
        assert git(symobj_dest, "rev-parse", "refs/heads/main") == head_sha2

    # 13. Destination main repo outside staging with a linked worktree inside a stage.
    dest_wt_main = tmp_path / "outside-wt-dest"
    subprocess.run(
        ["git", "init", "-b", "other", str(dest_wt_main)],
        check=True,
        capture_output=True,
    )
    git(dest_wt_main, "config", "user.name", "Test")
    git(dest_wt_main, "config", "user.email", "test@example.com")
    _dated_commit(dest_wt_main, "init.txt", "init\n", "dest init", 1700000000)
    dest_wt_stage = _holder("agentkit-review-run-destwt")
    dest_linked_wt = dest_wt_stage / "wt"
    git(dest_wt_main, "worktree", "add", "-b", "side", str(dest_linked_wt))
    dest_wip = dest_linked_wt / "wip.txt"
    dest_wip.write_text("keep dest wt\n", encoding="utf-8")
    stale9 = _holder("agentkit-review-push-gate-stale9")

    err_destwt = io.StringIO()
    rc_destwt = run_git_push_gate(
        ["-C", str(work), "push", str(dest_wt_main), "main"],
        host_config=host_toml,
        runner_override={"fake": leak_runner()},
        stderr=err_destwt,
        execute=True,
    )
    assert rc_destwt == 0, err_destwt.getvalue()
    assert not stale9.exists()
    assert dest_wip.read_text(encoding="utf-8") == "keep dest wt\n"
    assert git(dest_wt_main, "rev-parse", "refs/heads/main") == head_sha2

    # 14. Destination outside staging with a symlinked objects/pack directory inside a stage.
    sympack_stage = _holder("agentkit-review-run-sympack")
    sympack_dest = init_bare(tmp_path / "outside-sympack.git")
    git(work, "push", str(sympack_dest), "main")
    git(sympack_dest, "repack", "-a", "-d")
    sympack_target = sympack_stage / "pack"
    (sympack_dest / "objects" / "pack").rename(sympack_target)
    try:
        os.symlink(sympack_target, sympack_dest / "objects" / "pack")
    except OSError:
        sympack_target = None
    if sympack_target is not None:
        head_sha3 = _dated_commit(work, "c.txt", "clean 3\n", "third", 1700000020)
        stale10 = _holder("agentkit-review-push-gate-stale10")
        err_sympack = io.StringIO()
        rc_sympack = run_git_push_gate(
            ["-C", str(work), "push", str(sympack_dest), "main"],
            host_config=host_toml,
            runner_override={"fake": leak_runner()},
            stderr=err_sympack,
            execute=True,
        )
        assert rc_sympack == 0, err_sympack.getvalue()
        assert not stale10.exists()
        assert sympack_target.is_dir()
        assert any(sympack_target.glob("*.pack"))
        assert git(sympack_dest, "rev-parse", "refs/heads/main") == head_sha3

    # 15. Source repo using GIT_OBJECT_DIRECTORY / GIT_ALTERNATE_OBJECT_DIRECTORIES in a stage.
    envobj_stage = _holder("agentkit-review-run-envobj")
    envobj_dir = envobj_stage / "objects"
    envobj_dir.mkdir()
    env_dest = init_bare(tmp_path / "outside-envobj-dest.git")
    stale11 = _holder("agentkit-review-push-gate-stale11")
    with monkeypatch.context() as mp:
        mp.setenv("GIT_ALTERNATE_OBJECT_DIRECTORIES", str(envobj_dir))
        err_envobj = io.StringIO()
        rc_envobj = run_git_push_gate(
            ["-C", str(work), "push", str(env_dest), "main"],
            host_config=host_toml,
            runner_override={"fake": leak_runner()},
            stderr=err_envobj,
            execute=True,
        )
    assert rc_envobj == 0, err_envobj.getvalue()
    assert not stale11.exists()
    assert envobj_dir.is_dir()
    assert git(env_dest, "rev-parse", "refs/heads/main") == git(
        work, "rev-parse", "HEAD"
    )

    # 16. safe.bareRepository=explicit still protects bare destination's external storage.
    explicit_cfg = tmp_path / "explicit.gitconfig"
    explicit_cfg.write_text("[safe]\n\tbareRepository = explicit\n", encoding="utf-8")
    exp_alt_stage = _holder("agentkit-review-run-expalt")
    exp_alt_bare = init_bare(exp_alt_stage / "shared.git")
    git(work, "push", str(exp_alt_bare), "main")
    exp_dest = tmp_path / "outside-explicit-borrowed.git"
    subprocess.run(
        ["git", "clone", "--bare", "--shared", str(exp_alt_bare), str(exp_dest)],
        check=True,
        capture_output=True,
    )
    head_sha4 = _dated_commit(work, "d.txt", "clean 4\n", "fourth", 1700000030)
    stale12 = _holder("agentkit-review-push-gate-stale12")
    with monkeypatch.context() as mp:
        mp.setenv("GIT_CONFIG_GLOBAL", str(explicit_cfg))
        err_exp = io.StringIO()
        rc_exp = run_git_push_gate(
            ["-C", str(work), "push", str(exp_dest), "main"],
            host_config=host_toml,
            runner_override={"fake": leak_runner()},
            stderr=err_exp,
            execute=True,
        )
    assert rc_exp == 0, err_exp.getvalue()
    assert not stale12.exists()
    assert (exp_alt_bare / "objects").is_dir()
    assert git(exp_dest, "rev-parse", "refs/heads/main") == head_sha4

    # 17. Symlinked refs directory and symlinked objects/info/alternates inside a stage.
    symrefs_stage = _holder("agentkit-review-run-symrefs")
    symrefs_dest = init_bare(tmp_path / "outside-symrefs.git")
    symrefs_target = symrefs_stage / "refs"
    (symrefs_dest / "refs").rename(symrefs_target)
    symalt_stage = _holder("agentkit-review-run-symaltfile")
    symalt_file = symalt_stage / "alternates"
    symalt_file.write_text("", encoding="utf-8")
    try:
        os.symlink(symrefs_target, symrefs_dest / "refs")
        os.symlink(symalt_file, symrefs_dest / "objects" / "info" / "alternates")
    except OSError:
        symrefs_target = None
    if symrefs_target is not None:
        stale13 = _holder("agentkit-review-push-gate-stale13")
        err_symrefs = io.StringIO()
        rc_symrefs = run_git_push_gate(
            ["-C", str(work), "push", str(symrefs_dest), "main"],
            host_config=host_toml,
            runner_override={"fake": leak_runner()},
            stderr=err_symrefs,
            execute=True,
        )
        assert rc_symrefs == 0, err_symrefs.getvalue()
        assert not stale13.exists()
        assert symrefs_target.is_dir()
        assert symalt_file.is_file()
        assert git(symrefs_dest, "rev-parse", "refs/heads/main") == head_sha4

    # 18. C-escaped alternate path (vertical tab) inside a stage.
    if os.name != "nt":
        cesc_stage = _holder("agentkit-review-run-cesc")
        cesc_alt = init_bare(cesc_stage / "alt\x0bdir.git")
        git(work, "push", str(cesc_alt), "main")
        cesc_dest = init_bare(tmp_path / "outside-cesc.git")
        rel_alt = os.path.relpath(cesc_alt / "objects", cesc_dest / "objects")
        quoted = '"' + rel_alt.replace("\\", "\\\\").replace("\x0b", "\\v") + '"\n'
        (cesc_dest / "objects" / "info" / "alternates").write_text(
            quoted, encoding="utf-8"
        )
        stale14 = _holder("agentkit-review-push-gate-stale14")
        err_cesc = io.StringIO()
        rc_cesc = run_git_push_gate(
            ["-C", str(work), "push", str(cesc_dest), "main"],
            host_config=host_toml,
            runner_override={"fake": leak_runner()},
            stderr=err_cesc,
            execute=True,
        )
        assert rc_cesc == 0, err_cesc.getvalue()
        assert not stale14.exists()
        assert (cesc_alt / "objects").is_dir()
        assert git(cesc_dest, "rev-parse", "refs/heads/main") == head_sha4

    # 19. Individual symlinked pack/idx files inside objects/pack pointing into a stage.
    sympackfile_stage = _holder("agentkit-review-run-sympackfile")
    sympackfile_dest = init_bare(tmp_path / "outside-sympackfile.git")
    git(work, "push", str(sympackfile_dest), "main")
    git(sympackfile_dest, "repack", "-a", "-d")
    moved_packs: list[Path] = []
    try:
        for pf in (sympackfile_dest / "objects" / "pack").iterdir():
            dst = sympackfile_stage / pf.name
            pf.rename(dst)
            os.symlink(dst, pf)
            moved_packs.append(dst)
    except OSError:
        moved_packs = []
    if moved_packs:
        head_sha5 = _dated_commit(work, "e.txt", "clean 5\n", "fifth", 1700000040)
        stale15 = _holder("agentkit-review-push-gate-stale15")
        err_spf = io.StringIO()
        rc_spf = run_git_push_gate(
            ["-C", str(work), "push", str(sympackfile_dest), "main"],
            host_config=host_toml,
            runner_override={"fake": leak_runner()},
            stderr=err_spf,
            execute=True,
        )
        assert rc_spf == 0, err_spf.getvalue()
        assert not stale15.exists()
        assert all(p.is_file() for p in moved_packs)
        assert git(sympackfile_dest, "rev-parse", "refs/heads/main") == head_sha5

    # 20. Multi-pushurl remote where a later push URL contains a carriage return on POSIX.
    if os.name != "nt":
        cr_first = init_bare(tmp_path / "outside-cr-first.git")
        cr_stage = _holder("agentkit-review-run-crdest")
        cr_second = init_bare(cr_stage / "dest\rrepo.git")
        git(work, "remote", "add", "cr-multi", str(cr_first))
        git(work, "remote", "set-url", "--add", "--push", "cr-multi", str(cr_first))
        git(work, "remote", "set-url", "--add", "--push", "cr-multi", str(cr_second))
        stale16 = _holder("agentkit-review-push-gate-stale16")
        err_cr = io.StringIO()
        rc_cr = run_git_push_gate(
            ["-C", str(work), "push", "cr-multi", "main"],
            host_config=host_toml,
            runner_override={"fake": leak_runner()},
            stderr=err_cr,
            execute=True,
        )
        assert rc_cr == 0, err_cr.getvalue()
        assert not stale16.exists()
        assert cr_second.is_dir()
        assert git(cr_second, "rev-parse", "refs/heads/main") == git(
            work, "rev-parse", "HEAD"
        )
