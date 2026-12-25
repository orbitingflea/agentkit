from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from agentkit.doc import (
    DocState,
    GitError,
    RepoConfig,
    RepoState,
    discover_folders,
    inspect_repo_status,
    select_global_oldest_unvisited,
    select_oldest_unvisited,
)
from agentkit.doc._git import collect_unconfirmed_diff, head_sha


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q")
    _git(path, "config", "user.name", "Test User")
    _git(path, "config", "user.email", "test@example.com")


def _commit(path: Path, rel: str, content: str, message: str) -> str:
    file_path = path / rel
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    _git(path, "add", rel)
    _git(path, "commit", "-q", "-m", message)
    sha = head_sha(path)
    assert sha is not None
    return sha


def test_rejects_subdirectory_of_git_repo(tmp_path: Path) -> None:
    _init_repo(tmp_path / "code-repo")
    docs_sub = tmp_path / "code-repo" / "docs"
    docs_sub.mkdir()
    repo = RepoConfig(name="bad", path=docs_sub)
    with pytest.raises(GitError, match="standalone git repository root"):
        inspect_repo_status(repo, None)


def test_checkpoint_unconfirmed_commits_and_dirty_diff(tmp_path: Path) -> None:
    repo_dir = tmp_path / "docs"
    _init_repo(repo_dir)
    c1 = _commit(
        repo_dir,
        "index.md",
        "# Docs\n",
        "init docs",
    )
    repo = RepoConfig(name="docs", path=repo_dir)

    no_ckpt = inspect_repo_status(repo, None)
    assert no_ckpt.has_unconfirmed
    assert len(no_ckpt.unconfirmed_commits) == 1

    clean = inspect_repo_status(repo, RepoState(checkpoint=c1))
    assert not clean.has_unconfirmed
    assert clean.unconfirmed_commits == ()
    assert clean.dirty_files == ()

    c2 = _commit(
        repo_dir,
        "guides/setup.md",
        "---\ntype: Guide\ndescription: Setup.\n---\nFirst.\n",
        "add setup guide",
    )
    (repo_dir / "guides/setup.md").write_text(
        "---\ntype: Guide\ndescription: Setup.\n---\nEdited locally.\n",
        encoding="utf-8",
    )
    (repo_dir / "guides/draft.md").write_text("untracked draft\n", encoding="utf-8")

    pending = inspect_repo_status(repo, RepoState(checkpoint=c1))
    assert pending.has_unconfirmed
    assert [c.sha for c in pending.unconfirmed_commits] == [c2]
    assert len(pending.dirty_files) == 2

    diff_text, untracked, truncated, _ = collect_unconfirmed_diff(repo, pending)
    assert not truncated
    assert "Edited locally." in diff_text
    assert untracked == [("guides/draft.md", "untracked draft\n")]


def test_missing_checkpoint_marks_unconfirmed(tmp_path: Path) -> None:
    repo_dir = tmp_path / "docs"
    _init_repo(repo_dir)
    _commit(repo_dir, "index.md", "# Docs\n", "init")
    repo = RepoConfig(name="docs", path=repo_dir)

    st = inspect_repo_status(repo, RepoState(checkpoint="f" * 40))
    assert st.has_unconfirmed
    assert st.checkpoint_missing
    assert len(st.unconfirmed_commits) == 1


def test_folder_discovery_and_oldest_unvisited(tmp_path: Path) -> None:
    repo_a = tmp_path / "a"
    repo_b = tmp_path / "b"
    _init_repo(repo_a)
    _init_repo(repo_b)
    _commit(repo_a, "index.md", "# A\n", "init a")
    _commit(repo_a, "guides/one.md", "---\ntype: Guide\ndescription: One.\n---\n", "g1")
    _commit(
        repo_a, "nested/deep/two.md", "---\ntype: Guide\ndescription: Two.\n---\n", "g2"
    )
    _commit(
        repo_b, "notes/item.md", "---\ntype: Guide\ndescription: Item.\n---\n", "b1"
    )

    folders_a = discover_folders(repo_a)
    assert folders_a == (".", "guides", "nested/deep")

    assert select_oldest_unvisited(
        folders_a,
        {".": "2026-12-20T00:00:00Z", "deleted/old": "2025-01-01T00:00:00Z"},
    ) == ("guides", None)
    assert select_oldest_unvisited(
        folders_a,
        {
            ".": "2026-12-22T00:00:00Z",
            "guides": "2026-12-21T00:00:00Z",
            "nested/deep": "2026-12-23T00:00:00Z",
        },
    ) == ("guides", "2026-12-21T00:00:00Z")

    cfg_a = RepoConfig(name="a", path=repo_a)
    cfg_b = RepoConfig(name="b", path=repo_b)
    state = DocState(
        repos={
            "a": RepoState(
                folder_visits={
                    ".": "2026-12-22T00:00:00Z",
                    "guides": "2026-12-21T00:00:00Z",
                    "nested/deep": "2026-12-23T00:00:00Z",
                }
            ),
            "b": RepoState(folder_visits={}),
        }
    )
    picked = select_global_oldest_unvisited([cfg_a, cfg_b], state)
    assert picked == (cfg_b, "notes", None)

    state_all_visited = DocState(
        repos={
            "a": RepoState(
                folder_visits={
                    ".": "2026-12-22T00:00:00Z",
                    "guides": "2026-12-20T00:00:00Z",
                    "nested/deep": "2026-12-23T00:00:00Z",
                }
            ),
            "b": RepoState(folder_visits={"notes": "2026-12-21T00:00:00Z"}),
        }
    )
    picked2 = select_global_oldest_unvisited([cfg_a, cfg_b], state_all_visited)
    assert picked2 == (cfg_a, "guides", "2026-12-20T00:00:00Z")
