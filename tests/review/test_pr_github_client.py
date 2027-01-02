"""Offline unit tests for GhCliGitHubClient API error mapping and bare repo fetching."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from test_pr_issues import FakeGitHubClient, _make_pr

from agentkit.review import InputError
from agentkit.review._pr.github import GhCliGitHubClient
from agentkit.review._pr.models import PrRef


def _proc(
    returncode: int = 0, stdout: str = "", stderr: str = ""
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.CompletedProcess(
        args=["gh"],
        returncode=returncode,
        stdout=stdout.encode("utf-8"),
        stderr=stderr.encode("utf-8"),
    )


def test_gh_cli_client_get_pr_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = GhCliGitHubClient()
    ref = PrRef("alice/demo", 7)

    monkeypatch.setattr(
        "agentkit.review._pr.github.subprocess.run",
        lambda *_a, **_kw: _proc(1, stderr="not logged in"),
    )
    with pytest.raises(InputError, match="not logged in"):
        client.get_pr(ref)

    pr_payload = {
        "html_url": "https://github.com/ExternalOrg/Moved/pull/7",
        "title": "Fix bug",
        "body": "Details",
        "state": "closed",
        "merged": True,
        "base": {
            "sha": "a" * 40,
            "ref": "main",
            "repo": {"full_name": "ExternalOrg/Moved"},
        },
        "head": {"sha": "b" * 40, "ref": "fix"},
        "user": {"login": "alice"},
    }
    monkeypatch.setattr(
        "agentkit.review._pr.github.subprocess.run",
        lambda *_a, **_kw: _proc(0, json.dumps(pr_payload)),
    )
    meta = client.get_pr(ref)
    assert meta.repo_slug == "externalorg/moved"
    assert meta.state == "merged"
    assert meta.base_sha == "a" * 40
    assert meta.head_sha == "b" * 40


def test_gh_cli_ensure_pr_repo_reuses_local_or_fetches_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_repo: Any
) -> None:
    base_sha = git_repo.commit("base", files={"a.py": "x = 1\n"})
    git_repo.branch("feat")
    head_sha = git_repo.commit("head", files={"a.py": "x = 2\n"})
    git_repo.git("remote", "add", "origin", "https://github.com/alice/demo.git")

    pr = _make_pr(base_sha, head_sha, number=1)
    client = GhCliGitHubClient()

    # Local repo already has both commits -> returned read-only without cloning.
    dest = tmp_path / "dest1"
    dest.mkdir()
    assert client.ensure_pr_repo(pr, dest_dir=dest, local_repo=git_repo.path) == (
        git_repo.path
    )
    assert not (dest / "pr-repo.git").exists()

    # Missing commit triggers clean InputError when remote fetch fails (offline mocked).
    bad_pr = _make_pr(base_sha, "f" * 40, number=2)
    monkeypatch.setattr(
        "agentkit.review._pr.github._run_remote_git",
        lambda *_a, **_kw: _proc(128, stderr="remote object not found"),
    )
    dest2 = tmp_path / "dest2"
    dest2.mkdir()
    with pytest.raises(InputError, match="remote object not found"):
        client.ensure_pr_repo(bad_pr, dest_dir=dest2, local_repo=git_repo.path)

    # Option-like revision names are rejected before reaching git fetch.
    with pytest.raises(InputError, match="invalid git revision"):
        client.ensure_pr_repo(pr, dest_dir=dest2, extra_revs=("--upload-pack=false",))


def test_gh_cli_ensure_pr_repo_fetches_named_refs_with_git_dir_stripped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_repo: Any
) -> None:
    from agentkit.review._git import resolve_commit

    base_sha = git_repo.commit("base", files={"a.py": "x = 1\n"})
    git_repo.git("tag", "-a", "v1.0", "-m", "release tag")
    git_repo.branch("feat")
    head_sha = git_repo.commit("head", files={"a.py": "x = 2\n"})

    empty_local = type(git_repo).init(tmp_path / "empty_local")
    empty_local.git("remote", "add", "origin", "https://github.com/alice/demo.git")

    # Set an unrelated inherited GIT_DIR right before calling ensure_pr_repo.
    unrelated = tmp_path / "unrelated.git"
    subprocess.run(["git", "init", "--bare", "-q", str(unrelated)], check=True)
    monkeypatch.setenv("GIT_DIR", str(unrelated))

    pr = _make_pr(base_sha, head_sha, number=5)
    client = GhCliGitHubClient()
    monkeypatch.setattr(
        "agentkit.review._pr.github.origin_url", lambda _p: str(git_repo.path)
    )

    dest = tmp_path / "dest_refs"
    dest.mkdir()
    bare = client.ensure_pr_repo(
        pr,
        dest_dir=dest,
        local_repo=empty_local.path,
        extra_revs=("main", "v1.0"),
    )
    assert bare == dest / "pr-repo.git"
    assert resolve_commit(bare, "main") == base_sha
    assert resolve_commit(bare, "v1.0") == base_sha
    assert resolve_commit(bare, head_sha) == head_sha


def test_gh_cli_ensure_pr_repo_shares_local_objects_via_alternates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_repo: Any
) -> None:
    from agentkit.review._git import (
        discover_repo,
        resolve_commit,
        run_git,
    )
    from agentkit.review._workspace.history import copy_history

    files = {f"f{i}.txt": f"payload-{i}\n" for i in range(110)}
    base_sha = git_repo.commit("base", files=files)
    git_repo.git("repack", "-adq")

    def _clone_with_origin(dest_path: Path, *clone_args: str) -> Path:
        subprocess.run(["git", "clone", "-q", *clone_args, str(dest_path)], check=True)
        type(git_repo)(dest_path).git(
            "remote", "set-url", "origin", "https://github.com/alice/demo.git"
        )
        return dest_path

    def _assert_staged_copy(src_bare: Path, stage_name: str) -> None:
        dest_stage = tmp_path / stage_name
        run_git(
            tmp_path,
            "init",
            "-q",
            "--bare",
            "--template=",
            str(dest_stage),
            safe_config=False,
        )
        copy_history(discover_repo(src_bare), base_sha, dest_stage)
        run_git(dest_stage, "fsck", "--full", "--strict")
        assert (
            run_git(dest_stage, "cat-file", "-p", f"{base_sha}:f0.txt").stdout
            == b"payload-0\n"
        )

    local_clone = _clone_with_origin(tmp_path / "local_clone", str(git_repo.path))
    type(git_repo)(local_clone).git("repack", "-adq")
    local_packs = {
        p.name for p in (local_clone / ".git" / "objects" / "pack").glob("pack-*.pack")
    }
    assert local_packs

    git_repo.branch("feat")
    head_sha = git_repo.commit("feat", files={"f0.txt": "updated\n"})

    pr = _make_pr(base_sha, head_sha, number=9)
    client = GhCliGitHubClient()
    monkeypatch.setattr(
        "agentkit.review._pr.github.origin_url", lambda _p: str(git_repo.path)
    )

    dest = tmp_path / "dest_alt"
    dest.mkdir()
    bare = client.ensure_pr_repo(pr, dest_dir=dest, local_repo=local_clone)

    alt_file = bare / "objects" / "info" / "alternates"
    assert alt_file.is_file()
    bare_packs = {p.name for p in (bare / "objects" / "pack").glob("pack-*.pack")}
    assert not (bare_packs & local_packs)
    assert resolve_commit(bare, base_sha) == base_sha
    assert resolve_commit(bare, head_sha) == head_sha
    _assert_staged_copy(bare, "stage_git")

    git_repo.git("config", "uploadpack.allowFilter", "true")
    partial_clone = _clone_with_origin(
        tmp_path / "partial_clone",
        "--no-checkout",
        "--filter=blob:none",
        "--single-branch",
        "--branch",
        "main",
        git_repo.path.as_uri(),
    )
    dest_partial = tmp_path / "dest_partial"
    dest_partial.mkdir()
    bare_partial = client.ensure_pr_repo(
        pr, dest_dir=dest_partial, local_repo=partial_clone
    )
    assert not (bare_partial / "objects" / "info" / "alternates").exists()
    _assert_staged_copy(bare_partial, "stage_partial_git")

    shared_partial = _clone_with_origin(
        tmp_path / "shared_partial", "--no-checkout", "--shared", str(partial_clone)
    )
    dest_shared = tmp_path / "dest_shared_partial"
    dest_shared.mkdir()
    bare_shared = client.ensure_pr_repo(
        pr, dest_dir=dest_shared, local_repo=shared_partial
    )
    assert not (bare_shared / "objects" / "info" / "alternates").exists()
    _assert_staged_copy(bare_shared, "stage_shared_partial_git")


def test_execute_pr_review_uses_host_staging_dir_for_temp_pr_repo(
    tmp_path: Path, git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    from agentkit.review import RefusalError
    from agentkit.review._pr.run import execute_pr_review

    base_sha = git_repo.commit(
        "base",
        files={
            "rules.md": "No bugs.\n",
            "agentkit.review.toml": (
                '[code_review]\nrules = ["rules.md"]\nvote_quantile = 0\n'
                'verdicts = ["not_real", "pre_existing", "nit", "important"]\n'
                'blocking = ["important"]\ndrop_verdict = "not_real"\n'
                'pass_reminder = "Review passed"\n'
            ),
            "a.py": "x = 1\n",
        },
    )
    git_repo.branch("feat")
    head_sha = git_repo.commit("feat", files={"a.py": "x = 2\n"})
    pr = _make_pr(base_sha, head_sha, number=11)
    seen_dest_dirs: list[Path] = []

    class _RecordingClient(FakeGitHubClient):
        def ensure_pr_repo(self, pr: Any, *, dest_dir: Path, **kw: Any) -> Path:
            seen_dest_dirs.append(dest_dir)
            return super().ensure_pr_repo(pr, dest_dir=dest_dir, **kw)

    fake_client = _RecordingClient(repo_path=git_repo.path, pr=pr)
    stage_root = tmp_path / "custom_staging"
    host = host_config_writer(
        "pr_stage.toml",
        limits={"staging_dir": stage_root},
        profiles={"a": ("fake", "m1")},
        panel={"finders": ["a"], "voters": ["a"], "classifier": "a"},
    )
    runner = scripted_runner({"issues": []})
    res = execute_pr_review(
        pr.url,
        repo=git_repo.path,
        host_config=host,
        runner_override=runner.override(),
        github_client=fake_client,
    )
    assert res.status == "ok"
    assert len(seen_dest_dirs) == 1
    assert seen_dest_dirs[0].parent == stage_root

    nested_stage = git_repo.path / "nested_pr_stage"
    bad_host = host_config_writer(
        "pr_bad_stage.toml",
        limits={"staging_dir": nested_stage},
        profiles={"a": ("fake", "m1")},
        panel={"finders": ["a"], "voters": ["a"], "classifier": "a"},
    )
    with pytest.raises(RefusalError, match="staging_dir"):
        execute_pr_review(
            pr.url,
            repo=git_repo.path,
            host_config=bad_host,
            runner_override=runner.override(),
            github_client=fake_client,
        )
    assert not nested_stage.exists()


def test_execute_pr_review_boundary_checks_skip_unrelated_cwd_and_cover_full_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    git_repo: Any,
    host_config_writer: Any,
    scripted_runner: Any,
) -> None:
    from agentkit.review import RefusalError
    from agentkit.review._pr.run import execute_pr_review

    base_sha = git_repo.commit(
        "base",
        files={
            "rules.md": "No bugs.\n",
            "agentkit.review.toml": '[code_review]\nrules = ["rules.md"]\n',
            "sub/a.py": "x = 1\n",
        },
    )
    git_repo.branch("feat")
    head_sha = git_repo.commit("feat", files={"sub/a.py": "x = 2\n"})
    git_repo.git("remote", "add", "origin", "https://github.com/alice/demo.git")
    pr = _make_pr(base_sha, head_sha, number=12)

    seen_local_repos: list[Path | None] = []

    class _BareCloneClient(FakeGitHubClient):
        def ensure_pr_repo(
            self, pr: Any, *, dest_dir: Path, local_repo: Path | None = None, **kw: Any
        ) -> Path:
            seen_local_repos.append(local_repo)
            bare = dest_dir / "pr-repo.git"
            subprocess.run(
                ["git", "clone", "-q", "--bare", str(git_repo.path), str(bare)],
                check=True,
            )
            return bare

    bare_client = _BareCloneClient(repo_path=git_repo.path, pr=pr)

    dotfiles = type(git_repo).init(tmp_path / "dotfiles_home")
    dotfiles.commit("init", files={".bashrc": "export X=1\n"})
    dotfiles.git("remote", "add", "origin", "https://github.com/alice/dotfiles.git")
    host_dotfiles = host_config_writer(
        "pr_dotfiles.toml",
        runs_database=dotfiles.path / "runs.sqlite",
        limits={"staging_dir": tmp_path / "stage_ok"},
        profiles={"a": ("fake", "m1")},
        panel={"finders": ["a"], "voters": ["a"], "classifier": "a"},
    )
    monkeypatch.chdir(dotfiles.path)
    runner = scripted_runner({"issues": []})
    res = execute_pr_review(
        pr.url,
        host_config=host_dotfiles,
        runner_override=runner.override(),
        github_client=bare_client,
    )
    assert res.status == "ok"
    assert seen_local_repos == [None]

    sibling_stage = git_repo.path / "sibling_stage"
    host_sub = host_config_writer(
        "pr_sub_stage.toml",
        limits={"staging_dir": sibling_stage},
        profiles={"a": ("fake", "m1")},
        panel={"finders": ["a"], "voters": ["a"], "classifier": "a"},
    )
    monkeypatch.chdir(git_repo.path / "sub")
    with pytest.raises(RefusalError, match="staging_dir"):
        execute_pr_review(
            pr.url,
            host_config=host_sub,
            runner_override=runner.override(),
            github_client=bare_client,
        )
    assert not sibling_stage.exists()

    wt = tmp_path / "linked_wt"
    git_repo.git("worktree", "add", "-q", "-b", "wt-branch", str(wt), base_sha)
    common_stage = git_repo.path / ".git" / "common_stage"
    host_wt = host_config_writer(
        "pr_wt_stage.toml",
        limits={"staging_dir": common_stage},
        profiles={"a": ("fake", "m1")},
        panel={"finders": ["a"], "voters": ["a"], "classifier": "a"},
    )
    with pytest.raises(RefusalError, match="staging_dir"):
        execute_pr_review(
            pr.url,
            repo=wt,
            host_config=host_wt,
            runner_override=runner.override(),
            github_client=bare_client,
        )
    assert not common_stage.exists()


def test_execute_pr_review_locks_and_reaps_pr_repo_stage(
    tmp_path: Path, git_repo: Any, host_config_writer: Any, scripted_runner: Any
) -> None:
    import os
    import sys

    from agentkit.agent import try_lock_file
    from agentkit.review._pr.run import execute_pr_review
    from agentkit.review._workspace import open_stage
    from agentkit.review._workspace.stage import _SENTINEL

    base_sha = git_repo.commit(
        "base",
        files={
            "rules.md": "No bugs.\n",
            "agentkit.review.toml": '[code_review]\nrules = ["rules.md"]\n',
            "a.py": "x = 1\n",
        },
    )
    git_repo.branch("feat")
    head_sha = git_repo.commit("feat", files={"a.py": "x = 2\n"})
    pr = _make_pr(base_sha, head_sha, number=13)

    stage_root = tmp_path / "staging"
    stale_pr = stage_root / "agentkit-review-pr-repo-stale"
    stale_pr.mkdir(parents=True)
    (stale_pr / _SENTINEL).write_text("", encoding="ascii")
    (stale_pr / "leftover.txt").write_text("old\n", encoding="utf-8")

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

    class _CheckingClient(FakeGitHubClient):
        def ensure_pr_repo(self, pr: Any, *, dest_dir: Path, **kw: Any) -> Path:
            observed["reaped_stale"] = not stale_pr.exists()
            observed["has_sentinel"] = (dest_dir / _SENTINEL).is_file()
            observed["locked"] = _is_stage_locked(dest_dir)
            return super().ensure_pr_repo(pr, dest_dir=dest_dir, **kw)

    host = host_config_writer(
        "pr_locked_stage.toml",
        limits={"staging_dir": stage_root},
        profiles={"a": ("fake", "m1")},
        panel={"finders": ["a"], "voters": ["a"], "classifier": "a"},
    )
    res = execute_pr_review(
        pr.url,
        repo=git_repo.path,
        host_config=host,
        runner_override=scripted_runner({"issues": []}).override(),
        github_client=_CheckingClient(repo_path=git_repo.path, pr=pr),
    )
    assert res.status == "ok"
    assert observed == {"reaped_stale": True, "has_sentinel": True, "locked": True}
    assert list(stage_root.iterdir()) == []

    host_holder = stage_root / "agentkit-review-pr-repo-host"
    host_holder.mkdir(parents=True)
    (host_holder / _SENTINEL).write_text("", encoding="ascii")
    nested_host = host_holder / "host.toml"
    nested_host.write_text(host.read_text(encoding="utf-8"), encoding="utf-8")
    res_nested_host = execute_pr_review(
        pr.url,
        repo=git_repo.path,
        host_config=nested_host,
        runner_override=scripted_runner({"issues": []}).override(),
        github_client=FakeGitHubClient(repo_path=git_repo.path, pr=pr),
    )
    assert res_nested_host.status == "ok"
    assert nested_host.is_file()

    with open_stage(stage_root):
        pass


def test_execute_pr_review_preserves_symlinked_repo_and_host_owned_paths(
    tmp_path: Path,
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    from agentkit.review._pr.run import execute_pr_review
    from agentkit.review._workspace.stage import _SENTINEL

    base_sha = git_repo.commit(
        "base",
        files={
            "rules.md": "No bugs.\n",
            "agentkit.review.toml": '[code_review]\nrules = ["rules.md"]\n',
            "a.py": "x = 1\n",
        },
    )
    git_repo.branch("feat")
    head_sha = git_repo.commit("feat", files={"a.py": "x = 2\n"})
    pr = _make_pr(base_sha, head_sha, number=14)

    stage_root = tmp_path / "staging"

    def _holder(name: str) -> Path:
        holder = stage_root / name
        holder.mkdir(parents=True)
        (holder / _SENTINEL).write_text("", encoding="ascii")
        return holder

    stale = _holder("agentkit-review-pr-repo-stale")
    (stale / "old.txt").write_text("stale\n", encoding="utf-8")

    link_holder = _holder("agentkit-review-pr-repo-link")
    repo_link = link_holder / "repo-link"
    os.symlink(git_repo.path, repo_link)

    db_holder = _holder("agentkit-review-pr-repo-runsdb")
    runs_db = db_holder / "runs.sqlite"
    runs_marker = db_holder / "keep.txt"
    runs_marker.write_text("keep\n", encoding="utf-8")

    calls_holder = _holder("agentkit-review-pr-repo-callsdb")
    calls_db = calls_holder / "calls.sqlite"
    calls_marker = calls_holder / "keep.txt"
    calls_marker.write_text("keep\n", encoding="utf-8")

    runner_holder = _holder("agentkit-review-pr-repo-runner")
    runner_py = runner_holder / "custom_runner.py"
    runner_py.write_text(
        "from agentkit.review import SeatResult\n"
        "def run(req):\n"
        "    return SeatResult(reply='{\"issues\": []}')\n",
        encoding="utf-8",
    )

    auth_holder = _holder("agentkit-review-pr-repo-auth")
    auth_file = auth_holder / "creds.json"
    auth_file.write_text(
        '{"token": "secret-token-value-1234567890"}\n', encoding="utf-8"
    )

    host_holder = _holder("agentkit-review-pr-repo-hostlink")
    real_host = host_config_writer(
        "pr_host_real.toml",
        limits={"staging_dir": stage_root},
        runs_database=runs_db,
        calls_database=calls_db,
        runners={"custom": (runner_py, "run")},
        profiles={"a": ("custom", "m1")},
        panel={"finders": ["a"], "voters": ["a"], "classifier": "a"},
        extra_toml=f'[harnesses.claude]\nauth_files = ["{auth_file.as_posix()}"]\n',
    )
    host_link = host_holder / "host.toml"
    os.symlink(real_host, host_link)

    class _CheckingLinkClient(FakeGitHubClient):
        def ensure_pr_repo(
            self,
            pr: Any,
            *,
            dest_dir: Path,
            local_repo: Path | None = None,
            extra_revs: tuple[str, ...] = (),
        ) -> Path:
            assert local_repo == repo_link
            assert repo_link.is_symlink() and repo_link.exists()
            return super().ensure_pr_repo(
                pr, dest_dir=dest_dir, local_repo=local_repo, extra_revs=extra_revs
            )

    rule_holder = _holder("agentkit-review-pr-repo-projrule")
    proj_rule = rule_holder / "rules.md"
    proj_rule.write_text("Custom project rule.\n", encoding="utf-8")
    proj_cfg = stage_root / "project_override.toml"
    proj_cfg.write_text(
        f'[code_review]\nrules = ["{rule_holder.name}/rules.md"]\n',
        encoding="utf-8",
    )

    res = execute_pr_review(
        pr.url,
        repo=repo_link,
        host_config=host_link,
        config_file=proj_cfg,
        github_client=_CheckingLinkClient(repo_path=git_repo.path, pr=pr),
    )
    assert res.status == "ok"
    assert res.archive_error is None
    assert not stale.exists()
    assert repo_link.is_symlink()
    assert proj_rule.is_file()
    assert runs_db.is_file()
    assert runs_marker.is_file()
    assert calls_db.is_file()
    assert calls_marker.is_file()
    assert runner_py.is_file()
    assert auth_file.is_file()
    assert host_link.is_symlink()


def test_gh_cli_ensure_pr_repo_fetches_shallow_and_deepens_without_local_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_repo: Any
) -> None:
    import shutil

    from agentkit.review import CODE_MOUNT, GitTarget
    from agentkit.review._git import merge_base, resolve_commit, run_git
    from agentkit.review._inspect import Inspector, call_tool
    from agentkit.review._pr import github as gh_mod
    from agentkit.review._workspace import freeze_workspace, resolve_inputs

    origin = type(git_repo).init(tmp_path / "origin")
    origin.git("config", "uploadpack.allowAnySHA1InWant", "true")
    ancient_sha = origin.commit(
        "ancient big history", files={"ancient.txt": "x" * 65_536 + "\n"}
    )
    (origin.path / "ancient.txt").unlink()
    origin.git("add", "-u")
    origin.git("commit", "-q", "-m", "drop ancient")

    main_shas: list[str] = []
    for idx in range(140):
        main_shas.append(
            origin.commit(f"main {idx}", files={"app.py": f"val = {idx}\n"})
        )
    base_sha = main_shas[-1]

    origin.git("checkout", "-q", "-b", "recent-pr", main_shas[-2])
    recent_head = origin.commit("recent pr", files={"app.py": "val = 999\n"})

    origin.git("checkout", "-q", "-b", "old-pr", main_shas[90])
    old_head = origin.commit("old pr", files={"old.py": "old = 1\n"})
    origin.git("update-ref", "refs/pull/22/head", old_head)

    origin.git("checkout", "-q", "-b", "side-branch", main_shas[85])
    for idx in range(40):
        origin.commit(f"side {idx}", files={"side.py": f"s = {idx}\n"})
    side_tip = origin.head_sha()
    origin.git("checkout", "-q", "-b", "merge-pr", main_shas[-1])
    origin.git("merge", "-q", "--no-ff", "-m", "merge side", side_tip)
    merge_head = origin.head_sha()

    origin.git("checkout", "-q", "-b", "root-side", main_shas[1])
    origin.commit("short root branch", files={"root_side.py": "r = 1\n"})
    root_side_tip = origin.head_sha()
    origin.git("checkout", "-q", "-b", "root-merge-pr", main_shas[-1])
    origin.git("merge", "-q", "--no-ff", "-m", "merge root side", root_side_tip)
    root_merge_head = origin.head_sha()

    origin.git("checkout", "-q", "-b", "long-base-side", main_shas[125])
    long_base_first = origin.commit("long base 0", files={"lb.py": "lb = 0\n"})
    for idx in range(1, 40):
        origin.commit(f"long base {idx}", files={"lb.py": f"lb = {idx}\n"})
    long_base_tip = origin.head_sha()
    origin.git("checkout", "-q", "-b", "merged-base", main_shas[-1])
    origin.git("merge", "-q", "--no-ff", "-m", "merge long base side", long_base_tip)
    merged_base_sha = origin.head_sha()
    origin.git("checkout", "-q", "-b", "topic-from-long-base", long_base_first)
    topic_tip = origin.commit("topic change", files={"topic.py": "t = 1\n"})
    origin.git("checkout", "-q", "-b", "nested-merge-pr", merged_base_sha)
    origin.git("merge", "-q", "--no-ff", "-m", "merge topic", topic_tip)
    nested_merge_head = origin.head_sha()

    origin.git("checkout", "-q", "main")
    origin_uri = origin.path.as_uri()
    real_run_remote = gh_mod._run_remote_git

    def _redirect_remote(where: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
        rewritten = tuple(
            origin_uri if arg == "https://github.com/alice/demo.git" else arg
            for arg in args
        )
        return real_run_remote(where, *rewritten)

    monkeypatch.setattr(gh_mod, "_run_remote_git", _redirect_remote)
    client = GhCliGitHubClient()

    dest_recent = tmp_path / "dest_recent"
    dest_recent.mkdir()
    recent_pr = _make_pr(base_sha, recent_head, number=21)
    bare_recent = client.ensure_pr_repo(recent_pr, dest_dir=dest_recent)
    assert (bare_recent / "shallow").is_file()
    assert (
        run_git(
            bare_recent, "cat-file", "-e", f"{ancient_sha}^{{commit}}", check=False
        ).returncode
        != 0
    )
    assert merge_base(bare_recent, base_sha, recent_head) == main_shas[-2]

    resolved = resolve_inputs(
        GitTarget(repo=bare_recent, base=base_sha, head=recent_head), {}
    )
    with freeze_workspace(resolved, staging_dir=tmp_path / "stage_recent") as ws:
        code = ws.mounts[CODE_MOUNT]
        rg = shutil.which("rg", path="/usr/bin:/bin") or shutil.which("rg") or "rg"
        inspector = Inspector({"/code": code}, rg=rg)
        assert not call_tool(inspector, "git_status", {}).is_error
        diff_reply = call_tool(inspector, "git_diff", {})
        assert not diff_reply.is_error and "val = 999" in diff_reply.text
        show_reply = call_tool(inspector, "git_show", {"object": "HEAD:app.py"})
        assert not show_reply.is_error and "val = 138" in show_reply.text
        log_reply = call_tool(inspector, "git_log", {"max_count": 10})
        assert not log_reply.is_error and "main 138" in log_reply.text

    dest_old = tmp_path / "dest_old"
    dest_old.mkdir()
    old_pr = _make_pr(base_sha, old_head, number=22)
    bare_old = client.ensure_pr_repo(old_pr, dest_dir=dest_old)
    assert merge_base(bare_old, base_sha, old_head) == main_shas[90]
    assert (bare_old / "shallow").is_file()
    assert (
        run_git(
            bare_old, "cat-file", "-e", f"{ancient_sha}^{{commit}}", check=False
        ).returncode
        != 0
    )

    dest_merge = tmp_path / "dest_merge"
    dest_merge.mkdir()
    merge_pr = _make_pr(base_sha, merge_head, number=23)
    bare_merge = client.ensure_pr_repo(merge_pr, dest_dir=dest_merge)
    assert merge_base(bare_merge, base_sha, merge_head) == base_sha
    expected_merge_commits = run_git(
        origin.path, "rev-list", merge_head, f"^{base_sha}"
    ).stdout
    actual_merge_commits = run_git(
        bare_merge, "rev-list", merge_head, f"^{base_sha}"
    ).stdout
    assert actual_merge_commits == expected_merge_commits

    dest_root_merge = tmp_path / "dest_root_merge"
    dest_root_merge.mkdir()
    root_merge_pr = _make_pr(base_sha, root_merge_head, number=24)
    bare_root_merge = client.ensure_pr_repo(root_merge_pr, dest_dir=dest_root_merge)
    assert merge_base(bare_root_merge, base_sha, root_merge_head) == base_sha
    expected_root_merge_commits = run_git(
        origin.path, "rev-list", root_merge_head, f"^{base_sha}"
    ).stdout
    actual_root_merge_commits = run_git(
        bare_root_merge, "rev-list", root_merge_head, f"^{base_sha}"
    ).stdout
    assert actual_root_merge_commits == expected_root_merge_commits

    dest_nested_merge = tmp_path / "dest_nested_merge"
    dest_nested_merge.mkdir()
    nested_merge_pr = _make_pr(merged_base_sha, nested_merge_head, number=25)
    bare_nested_merge = client.ensure_pr_repo(
        nested_merge_pr, dest_dir=dest_nested_merge
    )
    assert merge_base(bare_nested_merge, merged_base_sha, nested_merge_head) == (
        merged_base_sha
    )
    assert (bare_nested_merge / "shallow").is_file()
    expected_nested_commits = run_git(
        origin.path, "rev-list", nested_merge_head, f"^{merged_base_sha}"
    ).stdout
    actual_nested_commits = run_git(
        bare_nested_merge, "rev-list", nested_merge_head, f"^{merged_base_sha}"
    ).stdout
    assert actual_nested_commits == expected_nested_commits

    dest_since = tmp_path / "dest_since"
    dest_since.mkdir()
    bare_since = client.ensure_pr_repo(
        recent_pr, dest_dir=dest_since, extra_revs=(main_shas[90],)
    )
    assert resolve_commit(bare_since, main_shas[90]) == main_shas[90]
    assert merge_base(bare_since, base_sha, main_shas[90]) == main_shas[90]
    assert merge_base(bare_since, main_shas[90], recent_head) == main_shas[90]

    origin.git("config", "uploadpack.allowAnySHA1InWant", "false")
    dest_fallback = tmp_path / "dest_fallback"
    dest_fallback.mkdir()
    fallback_pr = _make_pr(main_shas[100], old_head, number=22)
    bare_fallback = client.ensure_pr_repo(fallback_pr, dest_dir=dest_fallback)
    assert merge_base(bare_fallback, main_shas[100], old_head) == main_shas[90]
    assert (bare_fallback / "shallow").is_file()
    assert (
        run_git(
            bare_fallback, "cat-file", "-e", f"{ancient_sha}^{{commit}}", check=False
        ).returncode
        != 0
    )


def test_gh_cli_ensure_pr_repo_distinguishes_genuine_roots_from_shallow_cutoffs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_repo: Any
) -> None:
    from agentkit.review._git import merge_base, run_git
    from agentkit.review._pr import github as gh_mod

    origin = type(git_repo).init(tmp_path / "origin")
    origin.git("config", "uploadpack.allowAnySHA1InWant", "true")
    ancient_sha = origin.commit("ancient", files={"ancient.txt": "ancient\n"})
    main_shas = [
        origin.commit(f"main {idx}", files={"app.py": f"val = {idx}\n"})
        for idx in range(60)
    ]

    origin.git("checkout", "-q", "--orphan", "subtree")
    origin.git("rm", "-rfq", ".")
    origin.commit("subtree root", files={"sub.txt": "s0\n"})
    subtree_tip = origin.commit("subtree tip", files={"sub.txt": "s1\n"})

    origin.git("checkout", "-q", "main")
    origin.git(
        "merge",
        "-q",
        "--allow-unrelated-histories",
        "--no-ff",
        "-m",
        "merge subtree",
        subtree_tip,
    )
    base_with_subtree = origin.head_sha()

    origin.git("checkout", "-q", "-b", "pre-subtree-pr", main_shas[-3])
    pre_subtree_head = origin.commit("pre subtree pr", files={"feat.py": "f = 1\n"})

    origin.git("checkout", "-q", "--orphan", "orphan-pr-history")
    origin.git("rm", "-rfq", ".")
    origin.commit("orphan root", files={"orphan.txt": "o0\n"})
    orphan_tip = origin.commit("orphan tip", files={"orphan.txt": "o1\n"})

    origin.git("checkout", "-q", "-b", "orphan-merge-pr", base_with_subtree)
    origin.git(
        "merge",
        "-q",
        "--allow-unrelated-histories",
        "--no-ff",
        "-m",
        "merge orphan",
        orphan_tip,
    )
    orphan_merge_head = origin.head_sha()

    origin.git("checkout", "-q", "-b", "root-side", main_shas[1])
    root_side_tip = origin.commit("root side", files={"root_side.py": "r = 1\n"})
    origin.git("checkout", "-q", "-b", "root-merge-pr", base_with_subtree)
    origin.git("merge", "-q", "--no-ff", "-m", "merge root side", root_side_tip)
    root_merge_head = origin.head_sha()

    origin.git("checkout", "-q", "--orphan", "unrelated-shallow")
    origin.git("rm", "-rfq", ".")
    for idx in range(10):
        origin.commit(f"other {idx}", files={"other.txt": f"{idx}\n"})
    unrelated_tip = origin.head_sha()
    origin.git("checkout", "-q", "main")

    local_shallow_elsewhere = type(git_repo).init(tmp_path / "local_shallow_elsewhere")
    local_shallow_elsewhere.git(
        "remote", "add", "origin", "https://github.com/alice/demo.git"
    )
    local_shallow_elsewhere.git(
        "fetch", "--no-tags", origin.path.as_uri(), base_with_subtree, orphan_merge_head
    )
    local_shallow_elsewhere.git(
        "fetch", "--no-tags", "--depth=2", origin.path.as_uri(), unrelated_tip
    )
    assert (local_shallow_elsewhere.path / ".git" / "shallow").is_file()

    def _forbid_remote(*_a: Any, **_kw: Any) -> subprocess.CompletedProcess[bytes]:
        raise AssertionError("unexpected remote fetch for complete local history")

    monkeypatch.setattr(gh_mod, "_run_remote_git", _forbid_remote)
    client = GhCliGitHubClient()
    orphan_pr = _make_pr(base_with_subtree, orphan_merge_head, number=31)
    dest_local = tmp_path / "dest_local"
    dest_local.mkdir()
    assert (
        client.ensure_pr_repo(
            orphan_pr,
            dest_dir=dest_local,
            local_repo=local_shallow_elsewhere.path,
            extra_revs=(main_shas[-2],),
        )
        == local_shallow_elsewhere.path
    )
    assert not (dest_local / "pr-repo.git").exists()

    local_shallow_base = type(git_repo).init(tmp_path / "local_shallow_base")
    local_shallow_base.git(
        "remote", "add", "origin", "https://github.com/alice/demo.git"
    )
    local_shallow_base.git(
        "fetch",
        "--no-tags",
        "--depth=10",
        origin.path.as_uri(),
        base_with_subtree,
        root_merge_head,
    )
    shallow_oids = set(
        (local_shallow_base.path / ".git" / "shallow")
        .read_text(encoding="ascii")
        .split()
    )
    assert ancient_sha not in shallow_oids
    assert not gh_mod._has_pr_history(
        local_shallow_base.path / ".git",
        _make_pr(base_with_subtree, root_merge_head, number=32),
        (),
        shallow_file=local_shallow_base.path / ".git" / "shallow",
    )

    origin_uri = origin.path.as_uri()
    monkeypatch.undo()
    real_run_remote = gh_mod._run_remote_git

    def _redirect_remote(where: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
        rewritten = tuple(
            origin_uri if arg == "https://github.com/alice/demo.git" else arg
            for arg in args
        )
        return real_run_remote(where, *rewritten)

    monkeypatch.setattr(gh_mod, "_run_remote_git", _redirect_remote)
    dest_subtree = tmp_path / "dest_subtree"
    dest_subtree.mkdir()
    pre_subtree_pr = _make_pr(base_with_subtree, pre_subtree_head, number=33)
    bare_subtree = client.ensure_pr_repo(pre_subtree_pr, dest_dir=dest_subtree)
    assert (
        merge_base(bare_subtree, base_with_subtree, pre_subtree_head) == main_shas[-3]
    )
    assert (bare_subtree / "shallow").is_file()
    assert (
        run_git(
            bare_subtree, "cat-file", "-e", f"{ancient_sha}^{{commit}}", check=False
        ).returncode
        != 0
    )
