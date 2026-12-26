from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pytest

from agentkit.doc import (
    ENV_CONFIG,
    ENV_STATE_DIR,
    ConfigError,
    DocError,
    RepoConfig,
    RepoState,
    collect_unconfirmed_diff,
    default_config_path,
    default_state_dir,
    discover_folders,
    inspect_repo_status,
    load_config,
    load_state,
    normalize_folder,
    record_folder_visit,
    select_oldest_unvisited,
    set_checkpoint,
)
from agentkit.doc._git import head_sha, list_markdown_files, resolve_repo_folder
from tests.doc.conftest import commit as _commit
from tests.doc.conftest import git as _git
from tests.doc.conftest import init_repo as _init_repo


def test_packaged_skill_assets_present() -> None:
    skill_dir = files("agentkit").joinpath("assets/doc/skills/agentkit-doc")
    assert (
        skill_dir.joinpath("SKILL.md").read_text(encoding="utf-8").startswith("---\n")
    )
    assert "Open Knowledge Format" in skill_dir.joinpath("OKF-SPEC.md").read_text(
        encoding="utf-8"
    )


def test_config_env_overrides_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv(ENV_CONFIG, raising=False)
    monkeypatch.delenv(ENV_STATE_DIR, raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    assert default_config_path() == tmp_path / ".config/agentkit-doc/config.toml"
    assert default_state_dir() == tmp_path / ".local/state/agentkit-doc"

    monkeypatch.setenv(ENV_CONFIG, str(tmp_path / "custom.toml"))
    monkeypatch.setenv(ENV_STATE_DIR, str(tmp_path / "custom-state"))
    assert default_config_path() == tmp_path / "custom.toml"
    assert default_state_dir() == tmp_path / "custom-state"

    cfg_file = tmp_path / "cfg/config.toml"
    cfg_file.parent.mkdir()
    cfg_file.write_text(
        '[patrol]\nrunner = "claude"\nmodel = "m"\n[repos.docs]\npath = "../docs"\nsubdir = "wiki"\nignore = ["wiki/drafts/**"]\ncode_roots = ["../src"]\n',
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.repos["docs"].path == (tmp_path / "docs").resolve()
    assert cfg.repos["docs"].subdir == "wiki"
    assert cfg.repos["docs"].ignore == ("wiki/drafts/**",)
    assert cfg.repos["docs"].code_roots == ((tmp_path / "src").resolve(),)
    assert cfg.patrol is not None and cfg.patrol.model == "m"

    bad = tmp_path / "bad.toml"
    for text in (
        '[patrol]\nrunner = "bogus"\nmodel = "m"\n',
        '[patrol]\nrunner = "codex"\nmodel = "m"\n',
        '[patrol]\nrunner = "claude"\nmodel = "m"\ntimeout_seconds = 0\n',
        '[patrol]\nrunner = "claude"\nmodel = "m"\ntimeout_seconds = -5\n',
        '[patrol]\nrunner = "claude"\nmodel = "m"\ntimeout_seconds = nan\n',
        '[patrol]\nrunner = "claude"\nmodel = "m"\ntimeout_seconds = inf\n',
        '[patrol]\nrunner = "claude"\nmodel = "m"\ntimeout_seconds = true\n',
        '[patrol]\nrunner = "claude"\nmodel = "m"\ntimeout_seconds = "10"\n',
        '[repos.docs]\npath = "docs"\nsubdir = ""\n',
        '[repos.docs]\npath = "docs"\nignore = "drafts/**"\n',
    ):
        bad.write_text(text, encoding="utf-8")
        with pytest.raises(ConfigError):
            load_config(bad)


def test_state_and_folder_normalization(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    assert load_state(state_dir).repos == {}
    assert not state_dir.exists()
    set_checkpoint(state_dir, "docs", "a" * 40)
    assert record_folder_visit(
        state_dir, "docs", "./guides/", visited_at="2026-12-25T10:00:00Z"
    ) == (
        "guides",
        "2026-12-25T10:00:00Z",
    )
    loaded = load_state(state_dir)
    assert loaded.repos["docs"].checkpoint == "a" * 40
    assert loaded.repos["docs"].folder_visits == {"guides": "2026-12-25T10:00:00Z"}
    assert normalize_folder("./") == "."
    with pytest.raises(DocError):
        normalize_folder("../escape")


def test_git_isolation_checkpoint_and_folder_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = tmp_path / "other"
    _init_repo(other)
    _commit(other, "other.md", "# Other\n", "other")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))

    repo_dir = tmp_path / "docs"
    _init_repo(repo_dir)
    c1 = _commit(repo_dir, "index.md", "# Docs\n", "init")
    repo = RepoConfig(name="docs", path=repo_dir)

    assert inspect_repo_status(repo, RepoState(checkpoint=c1)).has_unconfirmed is False
    sub = repo_dir / "guides"
    sub.mkdir()
    with pytest.raises(DocError, match="standalone git repository root"):
        inspect_repo_status(RepoConfig(name="sub", path=sub), None)

    c2 = _commit(repo_dir, "guides/a.md", "# A\n", "add a")
    (repo_dir / "guides/draft.md").write_text("draft\n", encoding="utf-8")
    st = inspect_repo_status(repo, RepoState(checkpoint=c1))
    assert st.has_unconfirmed and st.unconfirmed_commit_count == 1
    assert [c.sha for c in st.unconfirmed_commits] == [c2]
    assert st.dirty_files == ("?? guides/draft.md",)

    (repo_dir / ".gitignore").write_text("ignored/\n", encoding="utf-8")
    (repo_dir / "ignored/README.md").parent.mkdir()
    (repo_dir / "ignored/README.md").write_text("# Ignored\n", encoding="utf-8")
    outside_md = tmp_path / "outside.md"
    outside_md.write_text("# Secret\n", encoding="utf-8")
    (repo_dir / "links").mkdir()
    (repo_dir / "links/ext.md").symlink_to(outside_md)
    (repo_dir / "links/dangling.md").symlink_to(repo_dir / "missing.md")
    (repo_dir / "guides/alias.md").symlink_to("../index.md")
    _git(repo_dir, "add", "guides/alias.md")
    assert list_markdown_files(repo) == (
        "guides/a.md",
        "guides/alias.md",
        "guides/draft.md",
        "index.md",
    )
    folders = discover_folders(repo)
    assert folders == (".", "guides")
    assert select_oldest_unvisited(folders, {".": "2026-12-24T00:00:00Z"}) == (
        "guides",
        None,
    )


def test_subdir_and_ignore_scope_changes_and_folders(tmp_path: Path) -> None:
    repo_dir = tmp_path / "app"
    _init_repo(repo_dir)
    c1 = _commit(repo_dir, "docs/index.md", "# Docs\n", "init")
    repo = RepoConfig(
        name="app", path=repo_dir, subdir="docs", ignore=("docs/drafts/**",)
    )

    outside = _commit(repo_dir, "src/README.md", "# Source\n", "code only")
    _commit(repo_dir, "docs/drafts/a.md", "# Draft\n", "draft only")
    (repo_dir / "src/new.md").write_text("new\n", encoding="utf-8")
    (repo_dir / "docs/drafts/b.md").write_text("new\n", encoding="utf-8")
    idle = inspect_repo_status(repo, RepoState(checkpoint=c1))
    assert idle.has_unconfirmed is False
    assert idle.folders == ("docs",)
    before_amend = head_sha(repo_dir)
    _git(repo_dir, "commit", "-q", "--amend", "-m", "draft only, amended")
    amended = inspect_repo_status(repo, RepoState(checkpoint=before_amend))
    assert amended.checkpoint_diverged is True
    assert amended.has_unconfirmed is False

    changed = _commit(repo_dir, "docs/guides/a.md", "# A\n", "add guide")
    (repo_dir / "docs/index.md").write_text("# Edited\n", encoding="utf-8")
    st = inspect_repo_status(repo, RepoState(checkpoint=c1))
    assert [c.sha for c in st.unconfirmed_commits] == [changed]
    assert st.dirty_files == (" M docs/index.md",)
    assert st.folders == ("docs", "docs/guides")
    diff = collect_unconfirmed_diff(repo, st)
    assert "docs/guides/a.md" in diff and "+# Edited" in diff
    assert "src/" not in diff and "docs/drafts" not in diff

    assert resolve_repo_folder(repo, "docs/guides") == "docs/guides"
    with pytest.raises(DocError, match="outside subdir"):
        resolve_repo_folder(repo, "src")
    with pytest.raises(DocError, match="is ignored"):
        resolve_repo_folder(repo, "docs/drafts")
    (repo_dir / "docs/drafts/nested").mkdir()
    with pytest.raises(DocError, match="is ignored"):
        resolve_repo_folder(repo, "docs/drafts/nested")
    (repo_dir / "docs/.hidden").mkdir()
    with pytest.raises(DocError, match="is hidden"):
        resolve_repo_folder(repo, "docs/.hidden")
    (repo_dir / ".gitignore").write_text("docs/gitignored/\n", encoding="utf-8")
    (repo_dir / "docs/gitignored").mkdir()
    with pytest.raises(DocError, match="is ignored"):
        resolve_repo_folder(repo, "docs/gitignored")
    (repo_dir / "docs/gitignored/tracked.md").write_text(
        "# Tracked\n", encoding="utf-8"
    )
    _git(repo_dir, "add", "-f", "docs/gitignored/tracked.md")
    assert resolve_repo_folder(repo, "docs/gitignored") == "docs/gitignored"
    _git(repo_dir, "rm", "-q", "-f", "docs/gitignored/tracked.md")
    (repo_dir / "docs/gitignored").mkdir(exist_ok=True)
    with pytest.raises(DocError, match="is ignored"):
        resolve_repo_folder(repo, "docs/gitignored")
    # Force-tracked non-Markdown files or deeper subfolder pages do not un-ignore a gitignored folder (#709).
    (repo_dir / "docs/gitignored/l.png").write_bytes(b"png")
    _git(repo_dir, "add", "-f", "docs/gitignored/l.png")
    with pytest.raises(DocError, match="is ignored"):
        resolve_repo_folder(repo, "docs/gitignored")
    (repo_dir / "docs/gitignored/sub").mkdir()
    (repo_dir / "docs/gitignored/sub/deep.md").write_text("# Deep\n", encoding="utf-8")
    _git(repo_dir, "add", "-f", "docs/gitignored/sub/deep.md")
    with pytest.raises(DocError, match="is ignored"):
        resolve_repo_folder(repo, "docs/gitignored")
    assert resolve_repo_folder(repo, "docs/gitignored/sub") == "docs/gitignored/sub"
    _git(
        repo_dir,
        "rm",
        "-q",
        "-f",
        "docs/gitignored/l.png",
        "docs/gitignored/sub/deep.md",
    )
    file_only = RepoConfig(
        name="app",
        path=repo_dir,
        subdir="docs",
        ignore=("**/[!a]*.md", "**/*-*", "*", "docs/*", "docs/draft*"),
    )
    assert resolve_repo_folder(file_only, "docs/guides") == "docs/guides"
    (repo_dir / "docs/empty").mkdir()
    (repo_dir / "docs/my-guides").mkdir()
    assert resolve_repo_folder(repo, "docs/empty") == "docs/empty"
    assert resolve_repo_folder(file_only, "docs/empty") == "docs/empty"
    assert resolve_repo_folder(file_only, "docs/my-guides") == "docs/my-guides"
    assert resolve_repo_folder(file_only, "docs/drafts") == "docs/drafts"
    single_level = RepoConfig(
        name="app", path=repo_dir, subdir="docs", ignore=("docs/drafts/*",)
    )
    with pytest.raises(DocError, match="is ignored"):
        resolve_repo_folder(single_level, "docs/drafts")
    assert (
        resolve_repo_folder(single_level, "docs/drafts/nested") == "docs/drafts/nested"
    )
    deep_ignore = RepoConfig(
        name="app",
        path=repo_dir,
        subdir="docs",
        ignore=("docs/**/drafts/**", "docs/deep/**/*"),
    )
    (repo_dir / "docs/a/b/drafts").mkdir(parents=True)
    (repo_dir / "docs/deep").mkdir()
    for ignored_dir in ("docs/drafts", "docs/a/b/drafts", "docs/deep"):
        with pytest.raises(DocError, match="is ignored"):
            resolve_repo_folder(deep_ignore, ignored_dir)
    with pytest.raises(DocError, match="does not exist"):
        inspect_repo_status(RepoConfig("app", repo_dir, subdir="missing"), None)

    sparse = repo_dir / "docs/huge.bin"
    with sparse.open("wb") as fh:
        fh.truncate(1 << 30)
    st_sparse = inspect_repo_status(repo, RepoState(checkpoint=c1))
    diff_sparse = collect_unconfirmed_diff(repo, st_sparse)
    assert "+++ b/docs/huge.bin\n(binary file)" in diff_sparse
    sparse.unlink()

    (repo_dir / "wiki").symlink_to("docs")
    linked = RepoConfig("app", repo_dir, subdir="wiki", ignore=("docs/drafts/**",))
    assert discover_folders(linked) == ("docs", "docs/guides")
    assert resolve_repo_folder(linked, "wiki/guides") == "docs/guides"

    whole = inspect_repo_status(
        RepoConfig(name="app", path=repo_dir), RepoState(checkpoint=outside)
    )
    assert whole.unconfirmed_commit_count == 2


def test_scoped_status_reports_merge_that_reverts_checkpointed_docs(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "app"
    _init_repo(repo_dir)
    _commit(repo_dir, "docs/index.md", "# Old\n", "init")
    _git(repo_dir, "branch", "side")
    checkpoint = _commit(repo_dir, "docs/index.md", "# New\n", "update docs")
    trunk = _git(repo_dir, "branch", "--show-current")
    _git(repo_dir, "checkout", "-q", "side")
    _commit(repo_dir, "src/a.txt", "a\n", "code only")
    _git(repo_dir, "checkout", "-q", trunk)
    _git(repo_dir, "merge", "-q", "--no-commit", "side")
    _git(repo_dir, "checkout", "side", "--", "docs")
    _git(repo_dir, "commit", "-q", "-m", "merge side")

    repo = RepoConfig(name="app", path=repo_dir, subdir="docs")
    st = inspect_repo_status(repo, RepoState(checkpoint=checkpoint))
    assert st.unconfirmed_commit_count == 0
    assert st.has_unconfirmed is True


def test_cli_status_checkpoint_and_mark_visited(tmp_path: Path) -> None:
    repo = tmp_path / "wiki"
    _init_repo(repo)
    head = _commit(repo, "index.md", "# Wiki\n", "init")
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'[repos.wiki]\npath = "{repo}"\n', encoding="utf-8")
    state = tmp_path / "state"
    common = ["--config", str(cfg), "--state-dir", str(state)]
    env = {**os.environ, "HOME": str(tmp_path)}

    def run_cli(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "agentkit", "doc", *args],
            stdin=subprocess.DEVNULL,
            env=env,
            capture_output=True,
            text=True,
            check=check,
        )

    before = json.loads(run_cli("status", *common, "--json").stdout)
    assert before["repos"][0]["has_unconfirmed"] is True
    ckpt = json.loads(run_cli("checkpoint", *common, "--repo", "wiki", "--json").stdout)
    assert ckpt["updated"] == [{"repo": "wiki", "checkpoint": head}]
    after = json.loads(run_cli("status", *common, "--json").stdout)
    assert after["repos"][0]["has_unconfirmed"] is False
    visit = json.loads(
        run_cli("mark-visited", ".", *common, "--repo", "wiki", "--json").stdout
    )
    assert visit["folder"] == "."

    bad_cfg = tmp_path / "multi.toml"
    bad_cfg.write_text(
        f'[repos.a]\npath = "{repo}"\n[repos.b]\npath = "{tmp_path / "missing"}"\n',
        encoding="utf-8",
    )
    bad_state = tmp_path / "bad-state"
    failed = run_cli(
        "checkpoint",
        "--config",
        str(bad_cfg),
        "--state-dir",
        str(bad_state),
        check=False,
    )
    assert failed.returncode == 2
    assert load_state(bad_state).repos == {}


def test_mark_visited_allows_emptied_in_scope_folder_and_rejects_ignored(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "app"
    _init_repo(repo)
    _commit(repo, "docs/index.md", "# Docs\n", "init")
    _commit(repo, "docs/sub/a.md", "# A\n", "add sub")
    _commit(repo, "docs/with_readme/a.md", "# A\n", "add with_readme")
    _commit(repo, "docs/with_readme/README.md", "# Readme\n", "add readme")
    _commit(repo, "docs/drafts/d.md", "# Draft\n", "add draft")

    # Remove the last in-scope Markdown page while directories remain.
    (repo / "docs/sub/a.md").unlink()
    _git(repo, "add", "docs/sub/a.md")
    _git(repo, "commit", "-q", "-m", "remove sub/a.md")
    assert (repo / "docs/sub").is_dir()
    (repo / "docs/with_readme/a.md").unlink()

    cfg = tmp_path / "config.toml"
    cfg.write_text(
        f'[repos.app]\npath = "{repo}"\nsubdir = "docs"\n'
        'ignore = ["docs/drafts/**", "**/README.md"]\n',
        encoding="utf-8",
    )
    state = tmp_path / "state"
    common = ["--config", str(cfg), "--state-dir", str(state)]
    env = {**os.environ, "HOME": str(tmp_path)}

    def run_cli(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "agentkit", "doc", *args],
            stdin=subprocess.DEVNULL,
            env=env,
            capture_output=True,
            text=True,
            check=check,
        )

    visit_sub = json.loads(
        run_cli("mark-visited", "docs/sub", *common, "--json").stdout
    )
    assert visit_sub["folder"] == "docs/sub"
    visit_readme = json.loads(
        run_cli("mark-visited", "docs/with_readme", *common, "--json").stdout
    )
    assert visit_readme["folder"] == "docs/with_readme"

    ignored = run_cli("mark-visited", "docs/drafts", *common, "--json", check=False)
    assert ignored.returncode == 2
    assert "is ignored" in ignored.stderr
    assert set(load_state(state).repos["app"].folder_visits) == {
        "docs/sub",
        "docs/with_readme",
    }


def test_resolve_repo_folder_gitignore_markdown_probes(tmp_path: Path) -> None:
    repo_dir = tmp_path / "app"
    _init_repo(repo_dir)
    _commit(repo_dir, "docs/index.md", "# Docs\n", "init")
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


def test_resolve_repo_folder_rejects_submodules_and_nested_repos(
    tmp_path: Path,
) -> None:
    sub_src = tmp_path / "sub_src"
    _init_repo(sub_src)
    _commit(sub_src, "k/page.md", "# Sub\n", "init sub")

    repo_dir = tmp_path / "app"
    _init_repo(repo_dir)
    _commit(repo_dir, "docs/index.md", "# Docs\n", "init")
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
    (nested / "k/page.md").write_text("# Nested\n", encoding="utf-8")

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
    _commit(repo_dir, "docs/index.md", "# Docs\n", "init")
    (repo_dir / "docs/gen/sub").mkdir(parents=True)

    for pattern in (
        "docs/gen/*.*",
        "docs/gen/**.md",
        "docs/gen/?*.md",
        "docs/gen/*.m*",
        "docs/gen/*.??",
    ):
        repo = RepoConfig(name="app", path=repo_dir, subdir="docs", ignore=(pattern,))
        with pytest.raises(DocError, match="is ignored"):
            resolve_repo_folder(repo, "docs/gen")
        assert resolve_repo_folder(repo, "docs/gen/sub") == "docs/gen/sub"

    for pattern in (
        "docs/gen/a*.md",
        "docs/gen/?.md",
        "docs/gen/??*.md",
        "docs/gen/[a-z]*.md",
        "docs/gen/[0-9]*.md",
    ):
        repo = RepoConfig(name="app", path=repo_dir, subdir="docs", ignore=(pattern,))
        assert resolve_repo_folder(repo, "docs/gen") == "docs/gen"
