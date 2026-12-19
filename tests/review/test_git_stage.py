"""Tests for git workspace staging, merge-base ranges, and hook env isolation."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from agentkit.review import (
    CODE_MOUNT,
    ConfigError,
    GitTarget,
    RefusalError,
    privacy_check,
    review,
)
from agentkit.review._git import clean_env
from agentkit.review._store import read_run
from agentkit.review._workspace import freeze_workspace
from agentkit.review._workspace import inputs as inputs_mod


def test_git_range_uses_merge_base_and_ignores_export_ignore(
    tmp_path: Path, git_repo: Any
) -> None:
    git_repo.commit(
        "base",
        files={
            ".gitattributes": "keep_tests.py export-ignore\n",
            "app.py": "x = 1\n",
            "keep_tests.py": "assert True\n",
        },
    )
    git_repo.branch("feat")
    git_repo.commit(
        "update test ignored by export-ignore",
        files={"keep_tests.py": "assert 1 == 1\n"},
    )
    # Advance main independently so two-dot diff would wrongly revert main's commit.
    git_repo.checkout("main")
    git_repo.commit("upstream commit on main", files={"upstream.py": "u = 42\n"})

    with freeze_workspace(
        GitTarget(repo=git_repo.path, base="main", head="feat"),
        {"notes": "PR notes\n"},
        staging_dir=tmp_path / "stage",
    ) as ws:
        stage_root = ws.root
        assert CODE_MOUNT in ws.mounts
        assert ws.changed_paths == ("keep_tests.py",)
        assert b"upstream.py" not in ws.diff_bytes
        code_dir = ws.mounts[CODE_MOUNT]
        assert (code_dir / "keep_tests.py").read_text(
            encoding="utf-8"
        ) == "assert 1 == 1\n"
        assert not (code_dir / "upstream.py").exists()
        att_key = ws.attachments["notes"]
        assert str(att_key) == "/attachments/notes"
        assert ws.mounts[att_key].read_text(encoding="utf-8") == "PR notes\n"
        assert not (code_dir / "notes").exists()
        assert stage_root.exists()
    assert not stage_root.exists()


def test_inherited_git_hook_env_does_not_corrupt_host_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_repo: Any
) -> None:
    before = git_repo.commit("init", files={"a.txt": "one\n"})
    monkeypatch.setenv("GIT_DIR", str(git_repo.path / ".git"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(git_repo.path / ".git" / "index"))
    with freeze_workspace(
        GitTarget(repo=git_repo.path, base="main", head="main"),
        {},
        staging_dir=tmp_path / "stage",
    ) as ws:
        assert ws.changed_paths == ()
    assert git_repo.head_sha() == before


def test_git_delete_and_packed_history_diff_ignores_uncommitted_edits(
    tmp_path: Path, git_repo: Any
) -> None:
    git_repo.commit("init", files={"keep.txt": "v1\n", "drop.txt": "gone\n"})
    git_repo.git("repack", "-adq")

    git_repo.branch("feat")
    (git_repo.path / "drop.txt").unlink()
    git_repo.commit("delete and update", files={"keep.txt": "v2\n"})

    # Uncommitted edits and untracked files must never leak into commit-range review.
    git_repo.write("keep.txt", "dirty-uncommitted\n")
    git_repo.write("untracked.txt", "do-not-copy\n")

    with freeze_workspace(
        GitTarget(repo=git_repo.path, base="main", head="feat"),
        {},
        staging_dir=tmp_path / "stage",
    ) as ws:
        assert set(ws.changed_paths) == {"drop.txt", "keep.txt"}
        code_dir = ws.mounts[CODE_MOUNT]
        assert not (code_dir / "drop.txt").exists()
        assert not (code_dir / "untracked.txt").exists()
        assert (code_dir / "keep.txt").read_text(encoding="utf-8") == "v2\n"
        assert b"dirty-uncommitted" not in ws.diff_bytes
        # Locked read-only clone must still support `git diff --cached HEAD`.
        proc = subprocess.run(
            ["git", "-C", str(code_dir), "diff", "--cached", "--name-only", "HEAD"],
            env=clean_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert set(proc.stdout.splitlines()) == {"drop.txt", "keep.txt"}


def test_prepare_resolves_commits_once_and_blocks_writes_before_freeze(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    git_repo: Any,
    host_config_writer: Any,
    scripted_runner: Any,
) -> None:
    base_sha = git_repo.commit(
        "base",
        files={
            "agentkit.review.toml": "[code_review]\n",
            "REVIEW.md": "BASE_RULE\n",
            "app.py": "x = 1\n",
        },
    )
    git_repo.branch("feat")
    head_sha = git_repo.commit("feat", files={"app.py": "x = 2\n"})
    repo = git_repo.path
    target = GitTarget(repo=repo, base="main", head="feat")
    profiles = {"a": ("fake", "m1")}
    panel = {"finders": ["a"], "voters": ["a"], "classifier": "a"}

    # 1. Commit refs are resolved once in PREPARE; advancing main later has no effect.
    seen_revs: list[str] = []
    real_resolve = inputs_mod.resolve_commit

    def track_resolve(repo_dir: Path, rev: str) -> str:
        seen_revs.append(rev)
        return real_resolve(repo_dir, rev)

    monkeypatch.setattr(inputs_mod, "resolve_commit", track_resolve)
    runs_db = tmp_path / "runs.sqlite"
    host = host_config_writer(
        "ok.toml", runs_database=runs_db, profiles=profiles, panel=panel
    )
    runner = scripted_runner({"issues": []})
    res = review(target, host_config=host, runner_override=runner.override())
    assert res.status == "ok"
    assert seen_revs == ["main", "feat"]
    saved = read_run(runs_db, res.run_id)
    assert saved is not None
    assert (saved.base_commit, saved.head_commit) == (base_sha, head_sha)
    assert runner.prompts and "BASE_RULE" in runner.prompts[0]
    monkeypatch.undo()

    # 2. Boundary overlaps and broken custom runners fail before staging_dir.mkdir.
    auth_in_repo = repo / "creds.json"
    auth_in_repo.write_text("{}\n", encoding="utf-8")
    cases: tuple[tuple[str, Path, dict[str, Any], type[Exception], str, Any], ...] = (
        (
            "nested.toml",
            repo / "never_stage",
            {"profiles": profiles, "panel": panel},
            RefusalError,
            "staging_dir",
            runner.override(),
        ),
        (
            "auth.toml",
            tmp_path / "never_auth_stage",
            {
                "profiles": profiles,
                "panel": panel,
                "extra_toml": f'[harnesses.claude]\nauth_files = ["{auth_in_repo}"]\n',
            },
            RefusalError,
            "auth_file",
            runner.override(),
        ),
        (
            "broken.toml",
            tmp_path / "never_runner_stage",
            {
                "profiles": {"a": ("broken", "m1")},
                "panel": panel,
                "runners": {"broken": (tmp_path / "missing_runner.py", "call")},
            },
            ConfigError,
            "runner file not found",
            None,
        ),
    )
    for name, stage_path, kw, exc_type, match, override in cases:
        bad_host = host_config_writer(name, limits={"staging_dir": stage_path}, **kw)
        with pytest.raises(exc_type, match=match):
            review(target, host_config=bad_host, runner_override=override)
        with pytest.raises(exc_type, match=match):
            privacy_check(target, host_config=bad_host, runner_override=override)
        assert not stage_path.exists()
