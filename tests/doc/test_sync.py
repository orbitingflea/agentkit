from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from collections.abc import Iterator, Sequence
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from agentkit.doc import (
    ConfigError,
    DocError,
    RepoConfig,
    check_repo,
    ensure_private_remote,
    init_repo,
    load_config,
    sync_repo,
)
from agentkit.doc import _sync as doc_sync
from agentkit.doc._cli import main
from agentkit.doc._sync import _anonymous_url, fetch_branch
from tests.doc.conftest import git as _git

FAKE_GITLEAKS = """#!/bin/sh
for arg in "$@"; do
  case "$arg" in
    --staged) set -- diff --cached ;;
    --log-opts=*) set -- log -p ${arg#--log-opts=} ;;
  esac
done
if git "$@" | grep -q '^+.*LEAKED'; then echo "leak found"; exit 1; fi
"""


@pytest.fixture(autouse=True)
def _tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gitleaks = bin_dir / "gitleaks"
    gitleaks.write_text(FAKE_GITLEAKS, encoding="utf-8")
    gitleaks.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.com")


@pytest.fixture
def remote(tmp_path: Path) -> Path:
    path = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(path)], check=True)
    return path


def _machine(tmp_path: Path, name: str, remote: Path) -> RepoConfig:
    repo = RepoConfig(name="wiki", path=tmp_path / name, remote=str(remote))
    init_repo(repo)
    return repo


def test_two_machines_share_one_remote(tmp_path: Path, remote: Path) -> None:
    one = _machine(tmp_path, "one", remote)
    assert check_repo(one).ok
    assert init_repo(one).status == "existing"
    assert sync_repo(one).status == "up_to_date"

    two = RepoConfig(name="wiki", path=tmp_path / "two", remote=str(remote))
    assert init_repo(two).status == "cloned"
    (two.path / "b.md").write_text("two\n", encoding="utf-8")
    assert sync_repo(two).status == "pushed"
    (one.path / "a.md").write_text("one\n", encoding="utf-8")
    assert sync_repo(one).status == "pushed"
    assert (one.path / "b.md").read_text(encoding="utf-8") == "two\n"

    pulled = sync_repo(two)
    assert pulled.status == "up_to_date"
    assert pulled.head == _git(remote, "rev-parse", "main")
    assert (two.path / "a.md").is_file()


def _record_git_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, ...]]:
    calls: list[tuple[str, ...]] = []
    real_run_git = doc_sync._run_git

    def wrapped(
        repo_path: Path, args: Sequence[str], *, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        calls.append(tuple(args))
        return real_run_git(repo_path, args, check=check)

    monkeypatch.setattr(doc_sync, "_run_git", wrapped)
    return calls


def _subcommands(calls: Sequence[tuple[str, ...]]) -> list[str]:
    names: list[str] = []
    for args in calls:
        idx = 0
        while idx < len(args) and args[idx] == "-c":
            idx += 2
        if idx < len(args):
            names.append(args[idx])
    return names


def test_up_to_date_sync_skips_fetch_and_merge(
    tmp_path: Path, remote: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    one = _machine(tmp_path, "one", remote)
    calls = _record_git_calls(monkeypatch)

    result = sync_repo(one)
    assert result.status == "up_to_date"
    assert result.head == _git(remote, "rev-parse", "main")

    commands = _subcommands(calls)
    assert commands.count("ls-remote") == 1
    assert "fetch" not in commands
    assert "merge-tree" not in commands
    assert "merge-base" not in commands
    assert "merge" not in commands


def test_sync_lists_remote_once_when_remote_differs_or_is_absent(
    tmp_path: Path, remote: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    one = _machine(tmp_path, "one", remote)
    two = _machine(tmp_path, "two", remote)
    calls = _record_git_calls(monkeypatch)

    # Local ahead of remote: list once, fetch once, then push.
    (two.path / "b.md").write_text("two\n", encoding="utf-8")
    assert sync_repo(two).status == "pushed"
    commands = _subcommands(calls)
    assert commands.count("ls-remote") == 1
    assert commands.count("fetch") == 1

    # Local behind remote: list once, fetch once, then fast-forward.
    calls.clear()
    pulled = sync_repo(one)
    assert pulled.status == "up_to_date"
    assert (one.path / "b.md").read_text(encoding="utf-8") == "two\n"
    commands = _subcommands(calls)
    assert commands.count("ls-remote") == 1
    assert commands.count("fetch") == 1

    # Remote branch absent: list once, skip fetch, push initial branch.
    empty_remote = tmp_path / "empty.git"
    subprocess.run(["git", "init", "-q", "--bare", str(empty_remote)], check=True)
    local = RepoConfig(name="wiki", path=tmp_path / "local", remote=str(empty_remote))
    local.path.mkdir()
    _git(local.path, "init", "-q", "-b", "main")
    (local.path / "index.md").write_text("# Init\n", encoding="utf-8")
    _git(local.path, "add", "--all")
    _git(local.path, "commit", "-qm", "init")
    calls.clear()
    assert sync_repo(local).status == "pushed"
    commands = _subcommands(calls)
    assert commands.count("ls-remote") == 1
    assert "fetch" not in commands


def test_conflict_keeps_both_sides_until_resolved(tmp_path: Path, remote: Path) -> None:
    one = _machine(tmp_path, "one", remote)
    two = _machine(tmp_path, "two", remote)
    (one.path / "index.md").write_text("one\n", encoding="utf-8")
    sync_repo(one)
    published = _git(remote, "rev-parse", "main")

    (two.path / "index.md").write_text("two\n", encoding="utf-8")
    with pytest.raises(DocError, match="conflict in index.md"):
        sync_repo(two)
    assert (two.path / "index.md").read_text(encoding="utf-8") == "two\n"
    assert _git(two.path, "status", "--porcelain") == ""
    assert _git(remote, "rev-parse", "main") == published

    subprocess.run(
        ["git", "-C", str(two.path), "merge", "-q", published],
        capture_output=True,
        check=False,
    )
    with pytest.raises(DocError, match="unresolved merge conflicts"):
        sync_repo(two)
    (two.path / "index.md").write_text("both\n", encoding="utf-8")
    _git(two.path, "commit", "-qam", "resolve")
    assert sync_repo(two).status == "pushed"
    assert _git(remote, "show", "main:index.md") == "both"


def test_secrets_never_reach_the_remote(tmp_path: Path, remote: Path) -> None:
    repo = _machine(tmp_path, "one", remote)
    published = _git(remote, "rev-parse", "main")
    page = repo.path / "page.md"

    page.write_text("LEAKED\n", encoding="utf-8")
    with pytest.raises(DocError, match="gitleaks blocked"):
        sync_repo(repo)
    assert _git(repo.path, "rev-parse", "HEAD") == published

    _git(repo.path, "commit", "-qam", "agent commit")
    page.write_text("clean\n", encoding="utf-8")
    with pytest.raises(DocError, match="gitleaks blocked"):
        sync_repo(repo)
    assert _git(remote, "rev-parse", "main") == published


def test_sync_needs_gitleaks_and_the_configured_branch(
    tmp_path: Path, remote: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _machine(tmp_path, "one", remote)
    published = _git(remote, "rev-parse", "main")
    (repo.path / "page.md").write_text("page\n", encoding="utf-8")
    _git(repo.path, "switch", "-qc", "draft")
    with pytest.raises(DocError, match="not on branch 'main'"):
        sync_repo(repo)
    _git(repo.path, "switch", "-q", "main")
    no_gitleaks = tmp_path / "no-gitleaks"
    no_gitleaks.mkdir()
    git_bin = shutil.which("git")
    assert git_bin is not None
    (no_gitleaks / "git").symlink_to(git_bin)
    monkeypatch.setenv("PATH", str(no_gitleaks))
    with pytest.raises(DocError, match="cannot run gitleaks"):
        sync_repo(repo)
    assert _git(remote, "for-each-ref", "--format=%(objectname)") == published


@pytest.mark.parametrize(
    ("mine", "theirs"),
    [("draft", "draft"), ("draft", "draft/a.md"), ("draft/mine.md", "draft")],
)
def test_ignored_local_files_are_never_replaced(
    tmp_path: Path, remote: Path, mine: str, theirs: str
) -> None:
    one = _machine(tmp_path, "one", remote)
    behind = _machine(tmp_path, "behind", remote)
    diverged = _machine(tmp_path, "diverged", remote)
    (diverged.path / "local.md").write_text("local\n", encoding="utf-8")
    (one.path / theirs).parent.mkdir(exist_ok=True)
    (one.path / theirs).write_text("theirs\n", encoding="utf-8")
    sync_repo(one)
    fresh = RepoConfig(name="wiki", path=tmp_path / "fresh", remote=str(remote))
    fresh.path.mkdir()
    _git(fresh.path, "init", "-q")
    for repo, act in ((behind, sync_repo), (diverged, sync_repo), (fresh, init_repo)):
        (repo.path / ".git/info/exclude").write_text("draft\n", encoding="utf-8")
        (repo.path / mine).parent.mkdir(exist_ok=True)
        (repo.path / mine).write_text("mine\n", encoding="utf-8")
        with pytest.raises(DocError, match="untracked"):
            act(repo)
        assert (repo.path / mine).read_text(encoding="utf-8") == "mine\n"


def test_init_can_be_repeated_until_the_first_push_succeeds(
    tmp_path: Path, remote: Path
) -> None:
    repo = RepoConfig(name="wiki", path=tmp_path / "wiki", remote=str(remote))
    repo.path.mkdir()
    index = repo.path / "index.md"
    index.write_text("LEAKED\n", encoding="utf-8")
    with pytest.raises(DocError, match="gitleaks blocked"):
        init_repo(repo)
    index.write_text("clean\n", encoding="utf-8")
    remote.rename(tmp_path / "offline.git")
    with pytest.raises(DocError):
        init_repo(repo)
    (tmp_path / "offline.git").rename(remote)
    hook = remote / "hooks/pre-receive"
    hook.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    with pytest.raises(DocError):
        init_repo(repo)
    hook.unlink()
    assert init_repo(repo).status == "existing"
    assert _git(remote, "show", "main:index.md") == "clean"


def test_sync_of_an_empty_repository_asks_for_init(
    tmp_path: Path, remote: Path
) -> None:
    _machine(tmp_path, "one", remote)
    empty = RepoConfig(name="wiki", path=tmp_path / "empty", remote=str(remote))
    empty.path.mkdir()
    _git(empty.path, "init", "-q", "-b", "main")
    with pytest.raises(DocError, match="has no commits"):
        sync_repo(empty)

    # A conflicting local file leaves HEAD unborn; sync must not create an unrelated root.
    blocked = RepoConfig(name="wiki", path=tmp_path / "blocked", remote=str(remote))
    blocked.path.mkdir()
    (blocked.path / "index.md").write_text("conflicting local\n", encoding="utf-8")
    with pytest.raises(DocError, match="untracked"):
        init_repo(blocked)
    with pytest.raises(DocError, match="has no commits"):
        sync_repo(blocked)
    (blocked.path / "index.md").unlink()
    assert init_repo(blocked).status == "cloned"


@pytest.fixture
def host() -> Iterator[tuple[str, dict[str, tuple[int, str]]]]:
    replies: dict[str, tuple[int, str]] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            status, content_type = replies[self.path.partition("/info/refs")[0]]
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", replies
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(
    ("status", "content_type", "error"),
    [
        (401, "text/plain", None),
        (404, "text/html", "cannot verify"),
        (200, "application/x-git-upload-pack-advertisement", "remote is public"),
        (200, "text/html", "cannot verify"),
        (403, "text/html", "cannot verify"),
        (500, "text/html", "cannot verify"),
    ],
)
def test_only_a_denied_anonymous_read_counts_as_private(
    host: tuple[str, dict[str, tuple[int, str]]],
    status: int,
    content_type: str,
    error: str | None,
) -> None:
    base, replies = host
    replies["/me/docs.git"] = (status, content_type)
    if error is None:
        ensure_private_remote(f"{base}/me/docs.git")
        return
    with pytest.raises(DocError, match=error):
        ensure_private_remote(f"{base}/me/docs.git")


def test_unreachable_host_is_not_private() -> None:
    with pytest.raises(DocError, match="cannot verify"):
        ensure_private_remote("http://127.0.0.1:1/me/docs.git")


@pytest.mark.parametrize(
    ("remote", "url"),
    [
        ("git@example.com:me/docs.git", "https://example.com/me/docs.git"),
        ("ssh://git@example.com:2222/me/docs.git", "https://example.com/me/docs.git"),
        ("https://example.com/me/docs", "https://example.com/me/docs"),
        ("/srv/docs.git", None),
        ("file:///srv/docs.git", None),
    ],
)
def test_anonymous_url(remote: str, url: str | None) -> None:
    assert _anonymous_url(remote) == url


@pytest.mark.parametrize(
    "remote",
    [
        "origin",
        "../docs.git",
        "git://example.com/x",
        "ssh:///srv/docs.git",
        "ssh://:22/srv/docs.git",
        "ssh://git@/srv/docs.git",
    ],
)
def test_remote_must_name_its_location(remote: str) -> None:
    with pytest.raises(DocError, match="remote"):
        ensure_private_remote(remote)


def test_init_cloned_skips_redundant_fetch_and_rejects_escaping_link_target(
    tmp_path: Path, remote: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _machine(tmp_path, "one", remote)
    calls = _record_git_calls(monkeypatch)
    two = RepoConfig(name="wiki", path=tmp_path / "two", remote=str(remote))
    assert init_repo(two).status == "cloned"
    commands = _subcommands(calls)
    assert commands.count("ls-remote") == 1
    assert commands.count("fetch") == 1

    outside = tmp_path / "outside"
    outside.mkdir()
    (two.path / "escape").symlink_to(outside)
    escaping = RepoConfig(
        name="wiki",
        path=two.path,
        links=((tmp_path / "mount", "escape/created_outside"),),
    )
    with pytest.raises(DocError, match="escapes"):
        init_repo(escaping)
    assert not (outside / "created_outside").exists()
    assert not (tmp_path / "mount").exists()


def test_fetch_branch_and_sync_use_fetched_head_when_remote_advances(
    tmp_path: Path, remote: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    one = _machine(tmp_path, "one", remote)
    two = _machine(tmp_path, "two", remote)

    # Advance remote between ls-remote and fetch in fetch_branch().
    (two.path / "b.md").write_text("from two\n", encoding="utf-8")
    sync_repo(two)
    sha_b = _git(remote, "rev-parse", "main")
    (two.path / "c.md").write_text("newer\n", encoding="utf-8")

    real_run_git = doc_sync._run_git
    pushed_on_fetch = False

    def advance_before_fetch(
        repo_path: Path, args: Sequence[str], *, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        nonlocal pushed_on_fetch
        if not pushed_on_fetch and args and args[0] == "fetch":
            pushed_on_fetch = True
            sync_repo(two)
        return real_run_git(repo_path, args, check=check)

    monkeypatch.setattr(doc_sync, "_run_git", advance_before_fetch)
    fetched = fetch_branch(one.path, str(remote), "main")
    sha_c = _git(remote, "rev-parse", "main")
    assert sha_c != sha_b
    assert fetched == sha_c

    # Advance remote between ls-remote and fetch in sync_repo().
    (one.path / "a.md").write_text("from one\n", encoding="utf-8")
    (two.path / "d.md").write_text("latest\n", encoding="utf-8")
    pushed_on_sync = False

    def advance_before_sync_fetch(
        repo_path: Path, args: Sequence[str], *, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        nonlocal pushed_on_sync
        if (
            not pushed_on_sync
            and repo_path == one.path.resolve()
            and args
            and args[0] == "fetch"
        ):
            pushed_on_sync = True
            sync_repo(two)
        return real_run_git(repo_path, args, check=check)

    monkeypatch.setattr(doc_sync, "_run_git", advance_before_sync_fetch)
    result = sync_repo(one)
    assert result.status == "pushed"
    assert (one.path / "d.md").read_text(encoding="utf-8") == "latest\n"
    assert _git(remote, "show", "main:d.md") == "latest"
    assert _git(remote, "show", "main:a.md") == "from one"


def test_cli_init_links_folders_and_sync_reports_each_repo(
    tmp_path: Path, remote: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    app = tmp_path / "app"
    app.mkdir()
    config = tmp_path / "config.toml"
    config.write_text(
        f"""
[repos.broken]
path = "missing"
remote = "{remote}"
[repos.local]
path = "local"
[repos.wiki]
path = "wiki"
remote = "{remote}"
ignore = ["guides/**"]
[repos.wiki.links]
"app/docs" = "guides/app"
""",
        encoding="utf-8",
    )
    for repo in ("local", "wiki", "wiki"):
        assert main(["init", "--config", str(config), "--repo", repo]) == 0
    assert (app / "docs").resolve() == tmp_path / "wiki/guides/app"

    capsys.readouterr()
    assert main(["sync", "--config", str(config), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert [(r["repo"], r["status"]) for r in report["repos"]] == [
        ("broken", "failed"),
        ("local", "local_only"),
        ("wiki", "up_to_date"),
    ]

    (app / "docs").unlink()
    (app / "docs").write_text("mine\n", encoding="utf-8")
    assert main(["init", "--config", str(config), "--repo", "wiki"]) == 2
    assert (app / "docs").read_text(encoding="utf-8") == "mine\n"


def test_init_keeps_existing_files_and_rejects_nested_paths(tmp_path: Path) -> None:
    repo = RepoConfig(name="wiki", path=tmp_path / "wiki")
    repo.path.mkdir()
    _git(repo.path, "init", "-q", "-b", "trunk")
    (repo.path / "index.md").write_text("# Mine\n", encoding="utf-8")
    assert init_repo(repo).status == "created"
    assert _git(repo.path, "show", "main:index.md") == "# Mine"
    with pytest.raises(DocError, match="standalone git repository root"):
        init_repo(RepoConfig(name="nested", path=repo.path / "docs"))


def test_size_limits(tmp_path: Path) -> None:
    repo = RepoConfig(
        name="wiki", path=tmp_path / "wiki", max_page_bytes=100, max_index_bytes=60
    )
    init_repo(repo)
    page = "---\ntype: Guide\ndescription: x\n---\n"
    (repo.path / "fits.md").write_text(page.ljust(100, "x"), encoding="utf-8")
    (repo.path / "large.md").write_text(page.ljust(101, "x"), encoding="utf-8")
    (repo.path / "index.md").write_text("x" * 61, encoding="utf-8")
    (repo.path / "log.md").write_text("x" * 500, encoding="utf-8")
    issues = check_repo(repo).issues
    assert [(i.file, i.code) for i in issues] == [
        ("index.md", "page_too_large"),
        ("large.md", "page_too_large"),
    ]


@pytest.mark.parametrize(
    ("entry", "error"),
    [
        ('remote = "https://me:token@example.com/docs.git"', "credentials"),
        ('remote = "https://token@example.com/docs.git"', "credentials"),
        ('remote = "/srv/docs.git"\nsubdir = "docs"', "whole repository"),
        ('remote = "https://[bad/x"', "not a valid URL"),
        ("max_page_bytes = 0", "positive integer"),
        ("links = { docs = 1 }", "non-empty string"),
    ],
)
def test_lifecycle_config_validation(tmp_path: Path, entry: str, error: str) -> None:
    config = tmp_path / "config.toml"
    config.write_text(f'[repos.wiki]\npath = "wiki"\n{entry}\n', encoding="utf-8")
    with pytest.raises(ConfigError, match=error) as caught:
        load_config(config)
    assert "token" not in str(caught.value)
