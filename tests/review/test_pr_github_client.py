"""Offline unit tests for GhCliGitHubClient API error mapping and bare repo fetching."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from agentkit.review import InputError
from agentkit.review._pr import (
    GhCliGitHubClient,
    InlineCommentUnsupportedError,
    PrivacyGateBlockedError,
    PrMetadata,
    PrRef,
)


def _proc(
    returncode: int = 0, stdout: str = "", stderr: str = ""
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.CompletedProcess(
        args=["gh"],
        returncode=returncode,
        stdout=stdout.encode("utf-8"),
        stderr=stderr.encode("utf-8"),
    )


def test_gh_cli_client_get_pr_viewer_and_write_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = GhCliGitHubClient()
    ref = PrRef("alice/demo", 7)

    seen_cmds: list[list[str]] = []

    def _rec_proc(rc: int = 0, stdout: str = "", stderr: str = "") -> Any:
        def _run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[bytes]:
            seen_cmds.append(list(cmd))
            return _proc(rc, stdout, stderr)

        return _run

    monkeypatch.setattr(
        "agentkit.review._pr.github.subprocess.run",
        _rec_proc(0, json.dumps({"login": "alice"})),
    )
    assert client.viewer_login() == "alice"
    assert ["--hostname", "github.com"] == seen_cmds[-1][2:4]

    monkeypatch.setattr(
        "agentkit.review._pr.github.subprocess.run",
        lambda *_a, **_kw: _proc(1, stderr="not logged in"),
    )
    assert client.viewer_login() is None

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
        "merge_commit_sha": "c" * 40,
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
    assert meta.merge_commit_sha == "c" * 40

    # HTTP 422 on inline review comment maps to InlineCommentUnsupportedError.
    monkeypatch.setattr(
        "agentkit.review._pr.github.subprocess.run",
        lambda *_a, **_kw: _proc(1, stderr="HTTP 422: Validation Failed"),
    )
    with pytest.raises(InlineCommentUnsupportedError):
        client.create_review_comment(
            ref, commit_id="b" * 40, path="a.py", line=3, body="msg"
        )

    # Unrelated failure on PR #422 must NOT be misclassified as 422 inline unsupported.
    monkeypatch.setattr(
        "agentkit.review._pr.github.subprocess.run",
        lambda *_a, **_kw: _proc(1, stderr="HTTP 500: Internal Server Error"),
    )
    with pytest.raises(InputError) as exc_422:
        client.create_review_comment(
            PrRef("alice/demo", 422),
            commit_id="b" * 40,
            path="a.py",
            line=3,
            body="msg",
        )
    assert not isinstance(exc_422.value, InlineCommentUnsupportedError)

    # Privacy gate policy block maps to PrivacyGateBlockedError, while proxy 503
    # checker outages and disallowed-host 403 stay operational InputError.
    monkeypatch.setattr(
        "agentkit.review._pr.github.subprocess.run",
        lambda *_a, **_kw: _proc(1, stderr="blocked by privacy policy: leaked path"),
    )
    with pytest.raises(PrivacyGateBlockedError, match="leaked path"):
        client.create_issue_comment(ref, body="msg")

    for op_err in (
        "Blocked by privacy gate (checker failed): runner down (HTTP 503)",
        "Blocked by privacy gate: upstream host 'evil.example' is not allowed",
    ):
        monkeypatch.setattr(
            "agentkit.review._pr.github.subprocess.run",
            lambda *_a, _e=op_err, **_kw: _proc(1, stderr=_e),
        )
        with pytest.raises(InputError) as exc_op:
            client.create_issue_comment(ref, body="msg")
        assert not isinstance(exc_op.value, PrivacyGateBlockedError)

    # Label 422 on create_issue retries cleanly even when label detail is in stdout JSON.
    calls: list[dict[str, Any]] = []

    def _fake_issue_run(
        cmd: list[str], **kw: Any
    ) -> subprocess.CompletedProcess[bytes]:
        body = json.loads(kw["input"].decode("utf-8"))
        calls.append(body)
        if "labels" in body:
            return _proc(
                1,
                stdout='{"message":"Validation Failed","errors":[{"field":"labels"}]}',
                stderr="gh: Validation Failed (HTTP 422)",
            )
        return _proc(
            0,
            json.dumps(
                {"number": 44, "html_url": "https://github.com/alice/demo/issues/44"}
            ),
        )

    monkeypatch.setattr("agentkit.review._pr.github.subprocess.run", _fake_issue_run)
    num, url = client.create_issue(ref, title="Bug", body="Details", labels=("nit",))
    assert (num, url) == ("44", "https://github.com/alice/demo/issues/44")
    assert len(calls) == 2
    assert calls[0]["labels"] == ["nit"]
    assert "labels" not in calls[1]


def test_gh_cli_ensure_pr_repo_reuses_local_or_fetches_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_repo: Any
) -> None:
    base_sha = git_repo.commit("base", files={"a.py": "x = 1\n"})
    git_repo.branch("feat")
    head_sha = git_repo.commit("head", files={"a.py": "x = 2\n"})
    git_repo.git("remote", "add", "origin", "https://github.com/alice/demo.git")

    pr = PrMetadata(
        repo_slug="alice/demo",
        number=1,
        url="https://github.com/alice/demo/pull/1",
        title="t",
        body="",
        state="open",
        base_sha=base_sha,
        head_sha=head_sha,
        base_ref="main",
        head_ref="feat",
    )
    client = GhCliGitHubClient()

    # Local repo already has both commits -> returned read-only without cloning.
    dest = tmp_path / "dest1"
    dest.mkdir()
    assert client.ensure_pr_repo(pr, dest_dir=dest, local_repo=git_repo.path) == (
        git_repo.path
    )
    assert not (dest / "pr-repo.git").exists()

    # Missing commit triggers clean InputError when remote fetch fails (offline mocked).
    bad_pr = PrMetadata(
        repo_slug="alice/demo",
        number=2,
        url="https://github.com/alice/demo/pull/2",
        title="t",
        body="",
        state="open",
        base_sha=base_sha,
        head_sha="f" * 40,
        base_ref="main",
        head_ref="feat",
    )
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

    # Create a separate empty local repo whose origin matches alice/demo so
    # ensure_pr_repo must fetch from the mocked remote URL.
    empty_local = tmp_path / "empty_local"
    empty_local.mkdir()
    subprocess.run(["git", "-C", str(empty_local), "init", "-q"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(empty_local),
            "remote",
            "add",
            "origin",
            "https://github.com/alice/demo.git",
        ],
        check=True,
    )

    # Set an unrelated inherited GIT_DIR right before calling ensure_pr_repo.
    unrelated = tmp_path / "unrelated.git"
    subprocess.run(["git", "init", "--bare", "-q", str(unrelated)], check=True)
    monkeypatch.setenv("GIT_DIR", str(unrelated))

    pr = PrMetadata(
        repo_slug="alice/demo",
        number=5,
        url="https://github.com/alice/demo/pull/5",
        title="t",
        body="",
        state="open",
        base_sha=base_sha,
        head_sha=head_sha,
        base_ref="main",
        head_ref="feat",
    )
    client = GhCliGitHubClient()
    monkeypatch.setattr(
        "agentkit.review._pr.github._origin_url", lambda _p: str(git_repo.path)
    )

    dest = tmp_path / "dest_refs"
    dest.mkdir()
    bare = client.ensure_pr_repo(
        pr,
        dest_dir=dest,
        local_repo=empty_local,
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
        copy_history,
        discover_repo,
        resolve_commit,
        run_git,
    )

    files = {f"f{i}.txt": f"payload-{i}\n" for i in range(110)}
    base_sha = git_repo.commit("base", files=files)
    git_repo.git("repack", "-adq")

    local_clone = tmp_path / "local_clone"
    subprocess.run(
        ["git", "clone", "-q", str(git_repo.path), str(local_clone)],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(local_clone),
            "remote",
            "set-url",
            "origin",
            "https://github.com/alice/demo.git",
        ],
        check=True,
    )
    subprocess.run(["git", "-C", str(local_clone), "repack", "-adq"], check=True)
    local_packs = {
        p.name for p in (local_clone / ".git" / "objects" / "pack").glob("pack-*.pack")
    }
    assert local_packs

    git_repo.branch("feat")
    head_sha = git_repo.commit("feat", files={"f0.txt": "updated\n"})

    pr = PrMetadata(
        repo_slug="alice/demo",
        number=9,
        url="https://github.com/alice/demo/pull/9",
        title="t",
        body="",
        state="open",
        base_sha=base_sha,
        head_sha=head_sha,
        base_ref="main",
        head_ref="feat",
    )
    client = GhCliGitHubClient()
    monkeypatch.setattr(
        "agentkit.review._pr.github._origin_url", lambda _p: str(git_repo.path)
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

    dest_stage = tmp_path / "stage_git"
    run_git(
        tmp_path,
        "init",
        "-q",
        "--bare",
        "--template=",
        str(dest_stage),
        safe_config=False,
    )
    copy_history(discover_repo(bare), base_sha, dest_stage)
    run_git(dest_stage, "fsck", "--full", "--strict")
    assert (
        run_git(dest_stage, "cat-file", "-p", f"{base_sha}:f0.txt").stdout
        == b"payload-0\n"
    )

    git_repo.git("config", "uploadpack.allowFilter", "true")
    partial_clone = tmp_path / "partial_clone"
    subprocess.run(
        [
            "git",
            "clone",
            "-q",
            "--no-checkout",
            "--filter=blob:none",
            "--single-branch",
            "--branch",
            "main",
            git_repo.path.as_uri(),
            str(partial_clone),
        ],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(partial_clone),
            "remote",
            "set-url",
            "origin",
            "https://github.com/alice/demo.git",
        ],
        check=True,
    )
    dest_partial = tmp_path / "dest_partial"
    dest_partial.mkdir()
    bare_partial = client.ensure_pr_repo(
        pr, dest_dir=dest_partial, local_repo=partial_clone
    )
    assert not (bare_partial / "objects" / "info" / "alternates").exists()
    dest_partial_stage = tmp_path / "stage_partial_git"
    run_git(
        tmp_path,
        "init",
        "-q",
        "--bare",
        "--template=",
        str(dest_partial_stage),
        safe_config=False,
    )
    copy_history(discover_repo(bare_partial), base_sha, dest_partial_stage)
    run_git(dest_partial_stage, "fsck", "--full", "--strict")
    assert (
        run_git(dest_partial_stage, "cat-file", "-p", f"{base_sha}:f0.txt").stdout
        == b"payload-0\n"
    )

    shared_partial = tmp_path / "shared_partial"
    subprocess.run(
        [
            "git",
            "clone",
            "-q",
            "--no-checkout",
            "--shared",
            str(partial_clone),
            str(shared_partial),
        ],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(shared_partial),
            "remote",
            "set-url",
            "origin",
            "https://github.com/alice/demo.git",
        ],
        check=True,
    )
    dest_shared = tmp_path / "dest_shared_partial"
    dest_shared.mkdir()
    bare_shared = client.ensure_pr_repo(
        pr, dest_dir=dest_shared, local_repo=shared_partial
    )
    assert not (bare_shared / "objects" / "info" / "alternates").exists()
    dest_shared_stage = tmp_path / "stage_shared_partial_git"
    run_git(
        tmp_path,
        "init",
        "-q",
        "--bare",
        "--template=",
        str(dest_shared_stage),
        safe_config=False,
    )
    copy_history(discover_repo(bare_shared), base_sha, dest_shared_stage)
    run_git(dest_shared_stage, "fsck", "--full", "--strict")
    assert (
        run_git(dest_shared_stage, "cat-file", "-p", f"{base_sha}:f0.txt").stdout
        == b"payload-0\n"
    )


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
    pr = PrMetadata(
        repo_slug="alice/demo",
        number=11,
        url="https://github.com/alice/demo/pull/11",
        title="t",
        body="",
        state="open",
        base_sha=base_sha,
        head_sha=head_sha,
        base_ref="main",
        head_ref="feat",
    )
    seen_dest_dirs: list[Path] = []

    class _FakeClient:
        def viewer_login(self) -> str | None:
            return None

        def get_pr(self, ref: PrRef) -> PrMetadata:
            assert ref.number == pr.number
            return pr

        def create_review_comment(
            self,
            ref: PrRef,
            *,
            commit_id: str,
            path: str,
            line: int,
            body: str,
            start_line: int | None = None,
        ) -> tuple[str, str]:
            raise AssertionError("unexpected")

        def create_issue_comment(self, ref: PrRef, *, body: str) -> tuple[str, str]:
            raise AssertionError("unexpected")

        def create_issue(
            self,
            ref: PrRef,
            *,
            title: str,
            body: str,
            labels: tuple[str, ...] = (),
        ) -> tuple[str, str]:
            raise AssertionError("unexpected")

        def ensure_pr_repo(
            self,
            pr: PrMetadata,
            *,
            dest_dir: Path,
            local_repo: Path | None = None,
            extra_revs: tuple[str, ...] = (),
        ) -> Path:
            seen_dest_dirs.append(dest_dir)
            return git_repo.path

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
        github_client=_FakeClient(),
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
            github_client=_FakeClient(),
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
    pr = PrMetadata(
        repo_slug="alice/demo",
        number=12,
        url="https://github.com/alice/demo/pull/12",
        title="t",
        body="",
        state="open",
        base_sha=base_sha,
        head_sha=head_sha,
        base_ref="main",
        head_ref="feat",
    )

    seen_local_repos: list[Path | None] = []

    class _BareCloneClient:
        def viewer_login(self) -> str | None:
            return None

        def get_pr(self, ref: PrRef) -> PrMetadata:
            assert ref == PrRef("alice/demo", 12)
            return pr

        def create_review_comment(
            self,
            ref: PrRef,
            *,
            commit_id: str,
            path: str,
            line: int,
            body: str,
            start_line: int | None = None,
        ) -> tuple[str, str]:
            raise AssertionError("unexpected")

        def create_issue_comment(self, ref: PrRef, *, body: str) -> tuple[str, str]:
            raise AssertionError("unexpected")

        def create_issue(
            self,
            ref: PrRef,
            *,
            title: str,
            body: str,
            labels: tuple[str, ...] = (),
        ) -> tuple[str, str]:
            raise AssertionError("unexpected")

        def ensure_pr_repo(
            self,
            pr: PrMetadata,
            *,
            dest_dir: Path,
            local_repo: Path | None = None,
            extra_revs: tuple[str, ...] = (),
        ) -> Path:
            seen_local_repos.append(local_repo)
            bare = dest_dir / "pr-repo.git"
            subprocess.run(
                ["git", "clone", "-q", "--bare", str(git_repo.path), str(bare)],
                check=True,
            )
            return bare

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
        github_client=_BareCloneClient(),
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
            github_client=_BareCloneClient(),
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
            github_client=_BareCloneClient(),
        )
    assert not common_stage.exists()
