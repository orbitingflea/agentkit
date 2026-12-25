"""Tests that git-push-gate checks exactly the commits that are not published yet."""

from __future__ import annotations

import io
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from agentkit.review import SeatRequest, SeatResult
from agentkit.review._egress import git_push_commits, run_git_push_gate


def _git(cwd: Path, *args: str, env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return proc.stdout.strip()


def _commit(repo: Path, filename: str, content: str, message: str) -> None:
    (repo / filename).write_text(content, encoding="utf-8")
    _git(repo, "add", filename)
    _git(repo, "commit", "-m", message)


def _init_repo_with_origin(root: Path) -> tuple[Path, Path]:
    bare = root / "origin.git"
    work = root / "work"
    subprocess.run(
        ["git", "init", "--bare", str(bare)], check=True, capture_output=True
    )
    subprocess.run(
        ["git", "init", "-b", "main", str(work)], check=True, capture_output=True
    )
    _git(work, "config", "user.name", "Test")
    _git(work, "config", "user.email", "test@example.com")
    _git(work, "remote", "add", "origin", str(bare))
    return bare, work


def _make_remote_with_commit(
    root: Path,
    name: str,
    filename: str,
    content: str,
    message: str,
    branch: str = "main",
) -> Path:
    bare = root / f"{name}.git"
    src = root / f"{name}_src"
    subprocess.run(
        ["git", "init", "--bare", str(bare)], check=True, capture_output=True
    )
    subprocess.run(
        ["git", "init", "-b", branch, str(src)], check=True, capture_output=True
    )
    _git(src, "config", "user.name", "Upstream")
    _git(src, "config", "user.email", "up@example.com")
    _commit(src, filename, content, message)
    _git(src, "remote", "add", "origin", str(bare))
    _git(src, "push", "origin", branch)
    return bare


def _write_gate_host(hcw: Any, runs_db: Path) -> Path:
    return hcw(
        "host.toml",
        runs_database=runs_db,
        profiles={"fast": ("fake", "m-fast")},
        panel={"finders": ["fast"], "voters": ["fast"], "classifier": "fast"},
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            "gate_all_git_remotes = true\n"
        ),
    )


def _leak_runner(prompts: list[str] | None = None) -> Any:
    def _run(req: SeatRequest) -> SeatResult:
        if prompts is not None:
            prompts.append(req.prompt)
        if "SECRET_LEAK" in req.prompt:
            return SeatResult(reply='{"choice": "leak", "reason": "found SECRET_LEAK"}')
        return SeatResult(reply='{"choice": "clean", "reason": "clean"}')

    return _run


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
    err = io.StringIO()
    rc = run_git_push_gate(
        ["-C", str(work), "push", *push_args],
        host_config=host_toml,
        runner_override={"fake": _leak_runner(prompts)},
        stderr=err,
    )
    return rc, err.getvalue()


def test_existing_ref_update_excludes_same_remote_commits(
    tmp_path: Path, host_config_writer: Any
) -> None:
    bare, work = _init_repo_with_origin(tmp_path / "same")
    host_toml = _write_gate_host(host_config_writer, tmp_path / "runs.sqlite")

    _commit(work, "base.txt", "base\n", "base")
    _git(work, "push", "origin", "main")

    _git(work, "checkout", "-b", "temp-published")
    _commit(
        work,
        "old.txt",
        "SECRET_LEAK already published on temp\n",
        "already published SECRET_LEAK",
    )
    _git(work, "push", "origin", "temp-published")

    _git(work, "checkout", "main")
    _git(work, "merge", "--no-ff", "temp-published", "-m", "merge published temp")
    _commit(work, "clean.txt", "new clean change\n", "clean local follow-up")

    prompts: list[str] = []
    rc, _ = _gate(work, host_toml, "origin", "main", prompts=prompts)
    assert rc == 0 and len(prompts) == 1
    assert "SECRET_LEAK" not in prompts[0]
    assert "clean local follow-up" in prompts[0]
    _git(work, "push", "origin", "main")

    _commit(work, "new_leak.txt", "fresh SECRET_LEAK\n", "fresh leak")
    rc, err = _gate(work, host_toml, "origin", "main")
    assert rc == 1 and "SECRET_LEAK" in err

    _git(work, "reset", "--hard", "HEAD~1")
    other = tmp_path / "same" / "other"
    subprocess.run(
        ["git", "clone", "-b", "main", str(bare), str(other)],
        check=True,
        capture_output=True,
    )
    _git(other, "config", "user.name", "Other")
    _git(other, "config", "user.email", "other@example.com")
    _commit(other, "remote_only.txt", "remote move\n", "unfetched remote commit")
    _git(other, "push", "origin", "main")

    _commit(work, "local_force.txt", "clean force push\n", "clean force push")
    force_prompts: list[str] = []
    rc, _ = _gate(work, host_toml, "--force", "origin", "main", prompts=force_prompts)
    assert rc == 0 and len(force_prompts) == 1
    assert "SECRET_LEAK" not in force_prompts[0]
    assert "clean force push" in force_prompts[0]


def test_public_github_other_remote_excluded_for_new_and_existing_refs(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _bare, work = _init_repo_with_origin(tmp_path / "pub")
    up_bare = _make_remote_with_commit(
        tmp_path / "pub",
        "upstream",
        "up.txt",
        "upstream SECRET_LEAK comment\n",
        "upstream SECRET_LEAK commit",
    )
    host_toml = _write_gate_host(host_config_writer, tmp_path / "runs.sqlite")

    _commit(work, "base.txt", "fork base\n", "fork base")
    _git(work, "push", "origin", "main")

    _git(work, "remote", "add", "upstream", str(up_bare))
    _git(work, "fetch", "upstream")
    _git(
        work,
        "remote",
        "set-url",
        "upstream",
        "https://github.com/PublicOrg/Upstream.git",
    )

    asked: list[str] = []
    _bind_public_github_bares(monkeypatch, {"publicorg/upstream": up_bare}, asked)

    _git(work, "checkout", "-b", "catch-up")
    _git(
        work,
        "merge",
        "--allow-unrelated-histories",
        "upstream/main",
        "-m",
        "sync upstream",
    )
    _commit(work, "fork.txt", "clean fork work\n", "clean fork commit")

    prompts_new: list[str] = []
    rc, _ = _gate(work, host_toml, "origin", "catch-up", prompts=prompts_new)
    assert rc == 0
    assert asked == ["publicorg/upstream"]
    assert len(prompts_new) == 1
    assert "SECRET_LEAK" not in prompts_new[0]
    assert "clean fork commit" in prompts_new[0]

    asked.clear()
    _git(work, "checkout", "main")
    _git(work, "merge", "--ff-only", "catch-up")
    _git(work, "branch", "catch-up-2", "catch-up")
    prompts_multi: list[str] = []
    rc, _ = _gate(
        work, host_toml, "origin", "main", "catch-up-2", prompts=prompts_multi
    )
    assert rc == 0
    assert asked == ["publicorg/upstream"]
    assert len(prompts_multi) == 2
    assert all("SECRET_LEAK" not in p for p in prompts_multi)

    _git(work, "push", "origin", "main")
    _commit(work, "up.txt", "fork conflict edit\n", "fork edits up.txt")
    _git(work, "push", "origin", "main")

    up_src = tmp_path / "pub" / "upstream_src"
    _commit(up_src, "up.txt", "upstream v2 edit\n", "upstream v2")
    _git(up_src, "push", "origin", "main")
    _git(work, "remote", "set-url", "upstream", str(up_bare))
    _git(work, "fetch", "upstream")
    _git(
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
    _commit(work, "up.txt", "evil resolution SECRET_LEAK\n", "merge upstream v2")
    rc, err = _gate(work, host_toml, "origin", "main")
    assert rc == 1 and "SECRET_LEAK" in err


def test_private_unconfirmed_non_github_and_triangular_remotes_stay_scanned(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    host_toml = _write_gate_host(host_config_writer, tmp_path / "runs.sqlite")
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
        _bare, work = _init_repo_with_origin(case_dir)
        other_bare = _make_remote_with_commit(
            case_dir, "other", "priv.txt", "private SECRET_LEAK\n", "private commit"
        )
        _commit(work, "base.txt", "base\n", "base")
        _git(work, "push", "origin", "main")

        _git(work, "remote", "add", remote_name, str(other_bare))
        _git(work, "fetch", remote_name)
        if fetch_url is not None:
            _git(work, "remote", "set-url", remote_name, fetch_url)
        if push_url is not None:
            _git(work, "remote", "set-url", "--push", remote_name, push_url)

        _git(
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
    host_toml = _write_gate_host(host_config_writer, tmp_path / "runs.sqlite")
    pub_bare = _make_remote_with_commit(
        tmp_path / "pub_seed", "pub", "p.txt", "public\n", "public only"
    )
    asked: list[str] = []
    _bind_public_github_bares(monkeypatch, {"public-org/repo": pub_bare}, asked)

    # I01: Private remote URL changed to public GitHub repo while stale tracking refs remain.
    _b1, w1 = _init_repo_with_origin(tmp_path / "i01")
    priv1 = _make_remote_with_commit(
        tmp_path / "i01", "priv", "s.txt", "I01 SECRET_LEAK\n", "i01 private"
    )
    _commit(w1, "base.txt", "base\n", "base")
    _git(w1, "push", "origin", "main")
    _git(w1, "remote", "add", "upstream", str(priv1))
    _git(w1, "fetch", "upstream")
    _git(w1, "remote", "set-url", "upstream", "https://github.com/public-org/repo.git")
    _git(w1, "merge", "--allow-unrelated-histories", "upstream/main", "-m", "merge i01")
    rc1, err1 = _gate(w1, host_toml, "origin", "main")
    assert rc1 == 1 and "SECRET_LEAK" in err1

    # I02: Force-push after remote set-url when new remote tip is missing locally.
    _old2, w2 = _init_repo_with_origin(tmp_path / "i02")
    new2 = _make_remote_with_commit(
        tmp_path / "i02", "new_remote", "n.txt", "unrelated tip\n", "unfetched tip"
    )
    _commit(w2, "s.txt", "I02 SECRET_LEAK\n", "i02 old private")
    _git(w2, "push", "origin", "main")
    _git(w2, "remote", "set-url", "origin", str(new2))
    rc2, err2 = _gate(w2, host_toml, "--force", "origin", "main")
    assert rc2 == 1 and "SECRET_LEAK" in err2

    # I03: Overlapping remote names (private `upstream` branch `public/main` vs `upstream/public`).
    _b3, w3 = _init_repo_with_origin(tmp_path / "i03")
    priv3 = _make_remote_with_commit(
        tmp_path / "i03",
        "priv3",
        "s.txt",
        "I03 SECRET_LEAK\n",
        "i03 private on public/main",
        branch="public/main",
    )
    _git(w3, "remote", "add", "upstream", str(priv3))
    _git(w3, "fetch", "upstream")
    _git(w3, "remote", "set-url", "upstream", "git@github.com:private-org/secret.git")
    _git(
        w3, "remote", "add", "upstream/public", "https://github.com/public-org/repo.git"
    )
    _git(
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
    _old4, w4 = _init_repo_with_origin(tmp_path / "i04")
    new4 = tmp_path / "i04" / "new4.git"
    subprocess.run(
        ["git", "init", "--bare", str(new4)], check=True, capture_output=True
    )
    _commit(w4, "base.txt", "shared main\n", "shared main")
    _git(w4, "push", "origin", "main")
    _git(w4, "push", str(new4), "main")
    _git(w4, "checkout", "-b", "priv-branch")
    _commit(w4, "s.txt", "I04 SECRET_LEAK\n", "i04 private commit")
    _git(w4, "push", "origin", "priv-branch")
    _git(w4, "remote", "set-url", "origin", str(new4))
    _git(w4, "checkout", "main")
    _git(w4, "merge", "--no-ff", "priv-branch", "-m", "merge old private branch")
    rc4, err4 = _gate(w4, host_toml, "origin", "main")
    assert rc4 == 1 and "SECRET_LEAK" in err4


def test_ref_name_and_tag_message_leaks_stay_blocked_when_commits_excluded(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    host_toml = _write_gate_host(host_config_writer, tmp_path / "runs.sqlite")
    _bare, work = _init_repo_with_origin(tmp_path / "meta")
    up_bare = _make_remote_with_commit(
        tmp_path / "meta", "upstream", "up.txt", "public upstream\n", "upstream commit"
    )
    asked: list[str] = []
    _bind_public_github_bares(monkeypatch, {"public-org/repo": up_bare}, asked)

    _git(work, "remote", "add", "upstream", str(up_bare))
    _git(work, "fetch", "upstream")
    _git(
        work, "remote", "set-url", "upstream", "https://github.com/public-org/repo.git"
    )
    _git(work, "checkout", "-b", "from-public", "upstream/main")

    rc, err = _gate(work, host_toml, "origin", "HEAD:refs/heads/feat/SECRET_LEAK")
    assert rc == 1 and "SECRET_LEAK" in err

    _git(work, "tag", "-a", "v-leak", "-m", "tag body SECRET_LEAK")
    rc, err = _gate(work, host_toml, "origin", "v-leak")
    assert rc == 1 and "SECRET_LEAK" in err

    _git(work, "tag", "-a", "v-clean", "-m", "clean release tag")
    rc, _ = _gate(work, host_toml, "origin", "v-clean")
    assert rc == 0

    _git(work, "push", "origin", "from-public")
    rc, _ = _gate(work, host_toml, "origin", "from-public:refs/heads/mirror-clean")
    assert rc == 0


@pytest.mark.parametrize("merge", [False, True])
def test_classifier_sees_only_original_changes(
    tmp_path: Path,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
    merge: bool,
) -> None:
    _, work = _init_repo_with_origin(tmp_path)
    upstream = tmp_path / "upstream.git"
    _commit(work, "base", "common\n", "base")
    _git(work, "branch", "fork")
    _commit(work, "public", "published upstream\n", "public")
    _git(work, "clone", "--bare", ".", str(upstream))
    _git(work, "remote", "add", "upstream", "https://github.com/public/repo.git")
    _bind_public_github_bares(monkeypatch, {"public/repo": upstream}, [])
    _git(work, "checkout", "fork")
    if merge:
        _commit(work, "published", "published fork work\n", "fork")
    _git(work, "push", "origin", "fork")
    if merge:
        _commit(work, "local", "original\n", "local")
    _git(work, "merge", "main", "-m", "merge upstream")
    if not merge:
        _commit(work, "local", "original\n", "local")

    # The remote also has a tag that this repository has never fetched. Git's older
    # protocol serves only the tag itself by ID, not the commit that it points to.
    _make_remote_with_commit(tmp_path, "other", "o.txt", "other\n", "other", "other")
    _git(tmp_path / "other_src", "tag", "-a", "v1", "-m", "v1")
    _git(tmp_path / "other_src", "push", str(tmp_path / "origin.git"), "v1")
    _git(work, "config", "protocol.version", "0")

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
        diffs.append(_git(code, "diff", "--cached", "--name-only", "HEAD"))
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
    _, work = _init_repo_with_origin(tmp_path)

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
    bare, work = _init_repo_with_origin(tmp_path)
    history, published, remote_tips = graph()
    _import_history(work, history)
    refs = [f"refs/tags/{tip}:refs/heads/{tip}" for tip in remote_tips]
    _git(work, "push", "origin", *refs)
    # The remote also has history and tags that this repository has never fetched.
    other = _make_remote_with_commit(tmp_path, "other", "o.txt", "other\n", "other")
    _git(other, "tag", "-a", "head", "-m", "not the local tag", "main")
    _git(other, "push", str(bare), "main", "refs/tags/head")

    for key, value in {
        "fetch.negotiationAlgorithm": "skipping",
        "fetch.prune": "true",
        "fetch.pruneTags": "true",
    }.items():
        _git(work, "config", key, value)

    def state() -> tuple[str, str, list[str]]:
        files = sorted(str(p.relative_to(work)) for p in work.rglob("*"))
        return _git(work, "for-each-ref"), _git(work, "config", "-l", "--local"), files

    before = state()
    prompts: list[str] = []
    host_toml = _write_gate_host(host_config_writer, tmp_path / "runs.sqlite")
    rc, err = _gate(
        work, host_toml, "origin", "head^{commit}:refs/heads/new", prompts=prompts
    )
    assert rc == 0, err
    assert state() == before
    checked = {name for name, _, _ in history if f"msg-{name}-end" in "".join(prompts)}
    assert checked == {name for name, _, _ in history} - set(published)


def test_push_from_a_shallow_clone_checks_only_new_commits(
    tmp_path: Path, host_config_writer: Any
) -> None:
    bare, work = _init_repo_with_origin(tmp_path)
    _commit(work, "old.txt", "old\n", "published SECRET_LEAK")
    _commit(work, "tip.txt", "tip\n", "published tip")
    _git(work, "push", "origin", "main")
    shallow = tmp_path / "shallow"
    _git(tmp_path, "clone", "--depth=1", "-b", "main", bare.as_uri(), str(shallow))
    _git(shallow, "config", "user.name", "Test")
    _git(shallow, "config", "user.email", "test@example.com")
    _commit(shallow, "new.txt", "new\n", "new work")

    prompts: list[str] = []
    host_toml = _write_gate_host(host_config_writer, tmp_path / "runs.sqlite")
    rc, err = _gate(shallow, host_toml, "origin", "HEAD:new", prompts=prompts)
    assert rc == 0, err
    assert "new work" in prompts[0] and "published tip" not in prompts[0]


@pytest.mark.parametrize("staging", ["/proc", "/dev/null/stage"])
def test_push_gate_prints_why_staging_dir_is_unusable(
    tmp_path: Path, host_config_writer: Any, staging: str
) -> None:
    _, work = _init_repo_with_origin(tmp_path)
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
