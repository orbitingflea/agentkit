"""Tests for same-remote and confirmed-public GitHub commit exclusion in git-push-gate."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path
from typing import Any

import pytest

from agentkit.review import SeatRequest, SeatResult
from agentkit.review._egress import git_push_commits, run_git_push_gate


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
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
    monkeypatch: pytest.MonkeyPatch,
    public_bares: dict[str, Path],
    probed: list[tuple[str, str]],
) -> None:
    def _fake_pub(
        repo_path: Path,
        repo_slug: str,
        tip_commit: str,
        *,
        real_git: str = "git",
        scratch_root: Path | None = None,
        timeout: float = 15.0,
    ) -> tuple[str, ...]:
        del scratch_root
        slug = repo_slug.lower()
        probed.append((slug, tip_commit))
        bare = public_bares.get(slug)
        if bare is None:
            return ()
        return git_push_commits.negotiate_remote_commits(
            real_git,
            ("-C", str(repo_path)),
            None,
            str(bare),
            tip_commit,
            timeout=timeout,
        )

    monkeypatch.setattr(git_push_commits, "negotiate_public_github_commits", _fake_pub)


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

    probed: list[tuple[str, str]] = []
    _bind_public_github_bares(monkeypatch, {"publicorg/upstream": up_bare}, probed)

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
    assert [slug for slug, _ in probed] == ["publicorg/upstream"]
    assert len(prompts_new) == 1
    assert "SECRET_LEAK" not in prompts_new[0]
    assert "clean fork commit" in prompts_new[0]

    probed.clear()
    _git(work, "checkout", "main")
    _git(work, "merge", "--ff-only", "catch-up")
    _git(work, "branch", "catch-up-2", "catch-up")
    prompts_multi: list[str] = []
    rc, _ = _gate(
        work, host_toml, "origin", "main", "catch-up-2", prompts=prompts_multi
    )
    assert rc == 0
    assert [slug for slug, _ in probed] == ["publicorg/upstream"]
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
    probed: list[tuple[str, str]] = []
    _bind_public_github_bares(
        monkeypatch, {"aaa-public/public-repo": empty_public_bare}, probed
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
    for remote_name, fetch_url, push_url, expected_probes in cases:
        probed.clear()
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
        assert sorted(slug for slug, _ in probed) == sorted(
            expected_probes
        ), remote_name


def test_pr180_regressions_i01_i02_i03_i04_stay_scanned(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    host_toml = _write_gate_host(host_config_writer, tmp_path / "runs.sqlite")
    pub_bare = _make_remote_with_commit(
        tmp_path / "pub_seed", "pub", "p.txt", "public\n", "public only"
    )
    probed: list[tuple[str, str]] = []
    _bind_public_github_bares(monkeypatch, {"public-org/repo": pub_bare}, probed)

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
    probed: list[tuple[str, str]] = []
    _bind_public_github_bares(monkeypatch, {"public-org/repo": up_bare}, probed)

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
    probed.clear()
    rc, _ = _gate(work, host_toml, "origin", "from-public:refs/heads/mirror-clean")
    assert rc == 0 and probed == []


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
