from __future__ import annotations

import os
import stat
import subprocess
import tempfile
from pathlib import Path

import pytest

from agentkit.doc import DocError, RepoConfig
from agentkit.doc._git import resolve_repo_folder
from tests.doc.conftest import commit as _commit
from tests.doc.conftest import git as _git
from tests.doc.conftest import init_repo as _init_repo


def test_resolve_repo_folder_gitignore_markdown_probes(tmp_path: Path) -> None:
    repo_dir = tmp_path / "app"
    _init_repo(repo_dir)
    _commit(repo_dir, "docs/index.md", "docs\n", "init")
    for rel in ("docs/gen/sub", "docs/inner", "docs/md_only", "docs/single"):
        (repo_dir / rel).mkdir(parents=True)
    (repo_dir / ".gitignore").write_text(
        "docs/gen/*\n!docs/gen/*.md\ndocs/md_only/*.md\ndocs/single/a.md\n",
        encoding="utf-8",
    )
    (repo_dir / "docs/inner/.gitignore").write_text("*\n!*.md\n", encoding="utf-8")
    repo = RepoConfig(name="app", path=repo_dir, subdir="docs")

    for allowed in ("docs/gen", "docs/inner", "docs/single"):
        assert resolve_repo_folder(repo, allowed) == allowed
    for rejected in ("docs/gen/sub", "docs/md_only"):
        with pytest.raises(DocError, match="is ignored"):
            resolve_repo_folder(repo, rejected)

    root_repo = tmp_path / "root_ignored"
    _init_repo(root_repo)
    (root_repo / ".gitignore").write_text("*.md\n", encoding="utf-8")
    with pytest.raises(DocError, match="is ignored"):
        resolve_repo_folder(RepoConfig(name="root", path=root_repo), ".")
    (root_repo / ".gitignore").write_text("*.md\n!README.md\n", encoding="utf-8")
    assert resolve_repo_folder(RepoConfig(name="root", path=root_repo), ".") == "."
    with pytest.raises(DocError, match="is ignored"):
        resolve_repo_folder(
            RepoConfig(name="root", path=root_repo, ignore=("**/README.md",)), "."
        )


def test_resolve_repo_folder_rejects_submodules_and_nested_repos(
    tmp_path: Path,
) -> None:
    sub_src = tmp_path / "sub_src"
    _init_repo(sub_src)
    _commit(sub_src, "k/page.md", "sub\n", "init sub")

    repo_dir = tmp_path / "app"
    _init_repo(repo_dir)
    _commit(repo_dir, "docs/index.md", "docs\n", "init")
    _git(
        repo_dir,
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        "-q",
        str(sub_src),
        "docs/sm",
    )
    _git(repo_dir, "commit", "-q", "-m", "add submodule")
    nested = repo_dir / "docs/nested"
    _init_repo(nested)
    (nested / "k").mkdir()
    (nested / "k/page.md").write_text("nested\n", encoding="utf-8")

    repo = RepoConfig(name="app", path=repo_dir, subdir="docs")
    for folder in ("docs/sm", "docs/sm/k", "docs/nested", "docs/nested/k"):
        with pytest.raises(DocError):
            resolve_repo_folder(repo, folder)

    clone = tmp_path / "clone"
    subprocess.run(
        ["git", "clone", "-q", str(repo_dir), str(clone)],
        stdin=subprocess.DEVNULL,
        check=True,
    )
    (clone / "docs/sm/k").mkdir(parents=True)
    cloned_repo = RepoConfig(name="app", path=clone, subdir="docs")
    for folder in ("docs/sm", "docs/sm/k"):
        with pytest.raises(DocError):
            resolve_repo_folder(cloned_repo, folder)


def test_resolve_repo_folder_matches_all_markdown_globs(tmp_path: Path) -> None:
    repo_dir = tmp_path / "app"
    _init_repo(repo_dir)
    _commit(repo_dir, "docs/index.md", "docs\n", "init")
    (repo_dir / "docs/gen/sub").mkdir(parents=True)

    for patterns in (
        ("docs/gen/*.*",),
        ("docs/gen/**.md",),
        ("docs/gen/?*.md",),
        ("docs/gen/*.m*",),
        ("docs/gen/*.??",),
        ("docs/gen/?.md", "docs/gen/??*.md"),
    ):
        repo = RepoConfig(name="app", path=repo_dir, subdir="docs", ignore=patterns)
        with pytest.raises(DocError, match="is ignored"):
            resolve_repo_folder(repo, "docs/gen")
        assert resolve_repo_folder(repo, "docs/gen/sub") == "docs/gen/sub"

    for pattern in (
        "docs/gen/a*.md",
        "docs/gen/?.md",
        "docs/gen/??*.md",
        "docs/gen/[a-z]*.md",
        "docs/gen/[0-9]*.md",
        "docs/gen/[a-z0-9]*.md",
    ):
        repo = RepoConfig(name="app", path=repo_dir, subdir="docs", ignore=(pattern,))
        assert resolve_repo_folder(repo, "docs/gen") == "docs/gen"


def test_resolve_repo_folder_git_glob_negation_and_escapes(tmp_path: Path) -> None:
    repo_dir = tmp_path / "app"
    _init_repo(repo_dir)
    _commit(repo_dir, "docs/index.md", "docs\n", "init")
    for rel in (
        "docs/apple",
        "docs/gen",
        "docs/aen",
        "docs/^a",
        "docs/ba",
        "docs/!",
        "docs/5",
        "docs/a",
        "docs/b",
        "docs/C",
        "docs/-",
        "docs/]",
        "docs/é",
        "docs/[a]",
        "docs/a b",
        "docs/ab",
        "docs/a[b",
        "docs/draft2025",
        "docs/draft-2025",
    ):
        (repo_dir / rel).mkdir(parents=True)

    cases: list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = [
        (("docs/[^a]*/**",), ("docs/gen",), ("docs/apple",)),
        (("docs/[^a]en/**",), ("docs/gen",), ("docs/aen",)),
        (("docs/[^a]/**",), ("docs/b",), ("docs/a", "docs/é")),
        ((r"docs/[\^]a/**",), ("docs/^a",), ("docs/ba",)),
        ((r"docs/[\!a]/**",), ("docs/!", "docs/a"), ("docs/b",)),
        ((r"docs/[\!a-]/**",), ("docs/!", "docs/a", "docs/-"), ("docs/b",)),
        ((r"docs/[\!-9]/**",), ("docs/!", "docs/5"), ("docs/a",)),
        ((r"docs/[\--9]/**",), ("docs/-", "docs/5"), ("docs/a", "docs/!")),
        ((r"docs/[A-\]]/**",), ("docs/C", "docs/]"), ("docs/a",)),
        ((r"docs/draft[ \-_]*/**",), ("docs/draft-2025",), ("docs/draft2025",)),
        ((r"docs/[a\-z]/**",), ("docs/a", "docs/-"), ("docs/b",)),
        ((r"docs/\[a\]/**",), ("docs/[a]",), ("docs/a",)),
        ((r"docs/a\ b/**",), ("docs/a b",), ("docs/ab",)),
        (("docs/a[b/**",), (), ("docs/a[b",)),
        (("docs/[^]/**",), (), ("docs/a",)),
        (("docs/gen/",), ("docs/gen",), ("docs/aen",)),
        (("docs/gen",), ("docs/gen",), ("docs/aen",)),
        (("docs/ge*/",), (), ("docs/gen",)),
    ]
    for rel in ("docs/star*dir", "docs/starXdir", "docs/q?dir", "docs/qXdir"):
        try:
            (repo_dir / rel).mkdir(parents=True)
        except OSError:
            break
    else:
        cases.extend(
            [
                ((r"docs/star\*dir/**",), ("docs/star*dir",), ("docs/starXdir",)),
                ((r"docs/q\?dir/**",), ("docs/q?dir",), ("docs/qXdir",)),
            ]
        )

    for patterns, rejected, accepted in cases:
        repo = RepoConfig(name="app", path=repo_dir, subdir="docs", ignore=patterns)
        for folder in rejected:
            with pytest.raises(DocError, match="is ignored"):
                resolve_repo_folder(repo, folder)
        for folder in accepted:
            assert resolve_repo_folder(repo, folder) == folder


def test_resolve_repo_folder_ignore_on_unborn_split_index_repo(tmp_path: Path) -> None:
    repo_dir = tmp_path / "unborn"
    _init_repo(repo_dir)
    _git(repo_dir, "config", "core.splitIndex", "true")
    marker = tmp_path / "hook-ran"
    if os.name != "nt":
        hook = repo_dir / ".git/hooks/post-index-change"
        hook.parent.mkdir(parents=True, exist_ok=True)
        hook.write_text(f"#!/bin/sh\necho ran > '{marker}'\n", encoding="utf-8")
        hook.chmod(hook.stat().st_mode | stat.S_IXUSR)
    (repo_dir / "docs/drafts").mkdir(parents=True)
    (repo_dir / "docs/guides").mkdir(parents=True)
    before = {p.relative_to(repo_dir / ".git") for p in (repo_dir / ".git").rglob("*")}

    repo = RepoConfig(
        name="unborn", path=repo_dir, subdir="docs", ignore=("docs/drafts/**",)
    )
    with pytest.raises(DocError, match="is ignored"):
        resolve_repo_folder(repo, "docs/drafts")
    assert resolve_repo_folder(repo, "docs/guides") == "docs/guides"

    after = {p.relative_to(repo_dir / ".git") for p in (repo_dir / ".git").rglob("*")}
    assert after == before
    assert not marker.exists()


def test_resolve_repo_folder_wraps_tempdir_oserror_in_doc_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = tmp_path / "repo"
    _init_repo(repo_dir)
    (repo_dir / "docs/guides").mkdir(parents=True)
    blocking_file = tmp_path / "not-a-dir"
    blocking_file.write_text("x", encoding="utf-8")
    monkeypatch.setattr(tempfile, "tempdir", str(blocking_file))

    repo = RepoConfig(
        name="app", path=repo_dir, subdir="docs", ignore=("docs/drafts/**",)
    )
    with pytest.raises(DocError, match="temporary git index"):
        resolve_repo_folder(repo, "docs/guides")
