"""Tests for SKILL.md guidance, local home-path lint, and v3 full-snapshot git commit."""

from __future__ import annotations

import os
import stat
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from agentkit.memory import (
    FileOp,
    Pool,
    PublishRequest,
    append_item,
    commit_v3_snapshot,
    format_item,
    init_v3_pool,
    lint_store,
    publish,
)

S1 = "s-03k9ma10001"
S2 = "s-03k9ma10002"
L1 = "l-03k9ma10001"
L2 = "l-03k9ma10002"
SRC = "session:sess-1@a1b2c3d4#L1-L2#sha:0123456789ab"
TS = "2026-12-13T20:15:00Z"


def _seed(pool_dir: Path, item_id: str, body: str = "Base.") -> Path:
    pool = Pool.SYNCED if item_id.startswith("s-") else Pool.LOCAL
    init_v3_pool(pool_dir, pool)
    path = pool_dir / "v3" / "items" / f"{item_id}.md"
    path.write_text(
        format_item(
            item_id, "test", "Rule.", [SRC], body, as_of="2026-12-13", recorded_at=TS
        ),
        encoding="utf-8",
    )
    return path


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if k != "GIT_DIR"}
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return proc.stdout


_SETUP_IDENTITY = ("-c", "user.name=Init", "-c", "user.email=init@example.com")


def _commit(repo: Path, *add_args: str) -> None:
    _git(repo, "add", *add_args)
    _git(repo, *_SETUP_IDENTITY, "commit", "-qm", "setup")


def _head(repo: Path) -> str:
    return _git(repo, "show", "--name-status", "--format=%s", "HEAD")


def _clean(repo: Path) -> bool:
    return _git(repo, "status", "--porcelain").strip() == ""


def _install_failing_hook(repo: Path) -> Path:
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text("#!/bin/sh\necho 'hook blocked' >&2\nexit 1\n", encoding="utf-8")
    hook.chmod(hook.stat().st_mode | stat.S_IXUSR)
    return hook


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "empty_gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q")
    return path


def test_skill_md_contains_talking_to_the_user_section() -> None:
    skill_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "agentkit"
        / "assets"
        / "memory"
        / "skills"
        / "agentkit-memory"
        / "SKILL.md"
    )
    text = skill_path.read_text(encoding="utf-8")
    expected = (
        "## Talking to the User\n\n"
        "The user cannot see memory items and is not aware of this system. "
        "Do not mention `agentkit memory`, internal item IDs, or memory hooks in replies to the user.\n"
    )
    assert text.endswith(expected)


def test_lint_allows_home_paths_only_on_local_pool(tmp_path: Path) -> None:
    synced, local = tmp_path / "synced", tmp_path / "local"
    _seed(synced, S1, "Stored at ~/notes and /home/alice/work.")
    _seed(local, L1, "Use ~/t and /home/alice/bin or C:\\Users\\alice\\cfg.")

    synced_rep = lint_store(synced, local, pools=(Pool.SYNCED,))
    assert not synced_rep.ok
    assert any("machine-local home path" in i.message for i in synced_rep.issues)
    assert lint_store(synced, local, pools=(Pool.LOCAL,)).ok

    extra_rep = lint_store(
        synced,
        local,
        pools=(Pool.LOCAL,),
        extra_forbidden=((r"alice", "alice token"),),
    )
    assert not extra_rep.ok
    assert any("alice token" in i.message for i in extra_rep.issues)

    _seed(local, L2, f"See [other](./{L1}.md).")
    rel_rep = lint_store(synced, local, pools=(Pool.LOCAL,))
    assert not rel_rep.ok
    assert any("relative Markdown prose link" in i.message for i in rel_rep.issues)


def test_publish_auto_commits_full_v3_snapshot_preserving_unrelated_files(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "state"
    _git(repo, "config", "user.name", "Memory Tester")
    _git(repo, "config", "user.email", "tester@example.com")
    init_v3_pool(repo, Pool.SYNCED)
    _commit(repo, "v3")
    (repo / "unrelated_staged.txt").write_text("keep staged\n", encoding="utf-8")
    _git(repo, "add", "unrelated_staged.txt")
    (repo / "unrelated_dirty.txt").write_text("keep dirty\n", encoding="utf-8")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "bogus.git"))

    new_id, res = append_item(
        repo,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="sync, test",
        summary="New synced item.",
        sources=[SRC],
        body="New synced body.",
        as_of="2026-12-13",
    )
    assert res.status == "applied" and res.warnings == ()
    assert res.git is not None and res.git.committed
    show1 = _git(repo, "show", "--name-status", "--format=%an <%ae> | %s", "HEAD")
    assert "Memory Tester <tester@example.com>" in show1
    assert f"A\tv3/items/{new_id}.md" in show1
    assert "unrelated_" not in show1
    status1 = _git(repo, "status", "--porcelain")
    assert "A  unrelated_staged.txt" in status1
    assert "?? unrelated_dirty.txt" in status1

    # Linked git worktree also commits cleanly.
    wt = tmp_path / "repo-wt"
    _git(repo, "worktree", "add", "-q", "-b", "wt-branch", str(wt))
    wt_id, wt_res = append_item(
        wt,
        Pool.SYNCED,
        state_dir=state,
        host_tag="b2",
        keywords="wt",
        summary="Worktree rule.",
        sources=[SRC],
        body="Worktree body.",
        as_of="2026-12-13",
    )
    assert wt_res.status == "applied" and wt_res.warnings == ()
    assert _clean(wt)
    assert f"v3/items/{wt_id}.md" in _head(wt)


def test_local_pool_auto_commits_only_when_own_dot_git_exists(
    repo: Path, tmp_path: Path
) -> None:
    state = tmp_path / "state"
    init_v3_pool(repo / "synced", Pool.SYNCED)
    nested_local = repo / "local-mem"
    init_v3_pool(nested_local, Pool.LOCAL)
    _commit(repo, "synced")

    lid, res_nested = append_item(
        nested_local,
        Pool.LOCAL,
        state_dir=state,
        host_tag="a1",
        keywords="host",
        summary="Host only.",
        sources=[SRC],
        body="Host only ~/bin.",
        as_of="2026-12-13",
    )
    assert res_nested.status == "applied" and res_nested.warnings == ()
    assert (nested_local / "v3" / "items" / f"{lid}.md").is_file()
    assert f"{lid}.md" not in _head(repo)
    assert "?? local-mem/" in _git(repo, "status", "--porcelain")

    own_local = tmp_path / "own-local-mem"
    own_local.mkdir()
    _git(own_local, "init", "-q")
    init_v3_pool(own_local, Pool.LOCAL)
    _commit(own_local, ".")

    lid2, res_own = append_item(
        own_local,
        Pool.LOCAL,
        state_dir=state,
        host_tag="a1",
        keywords="host",
        summary="Local git repo.",
        sources=[SRC],
        body="Local git repo ~/notes.",
        as_of="2026-12-13",
    )
    assert res_own.status == "applied" and res_own.warnings == ()
    assert _clean(own_local)
    assert f"A\tv3/items/{lid2}.md" in _head(own_local)


def test_git_fallback_identity_and_concurrent_publishes(
    repo: Path, tmp_path: Path
) -> None:
    state = tmp_path / "state"
    init_v3_pool(repo, Pool.SYNCED)
    _commit(repo, ".")
    barrier = threading.Barrier(2, timeout=5.0)
    results: dict[str, tuple[str, tuple[str, ...]]] = {}

    def worker(tag: str) -> Callable[[], None]:
        def run() -> None:
            barrier.wait()
            _, res = append_item(
                repo,
                Pool.SYNCED,
                state_dir=state,
                host_tag=tag,
                keywords=f"k-{tag}",
                summary=f"Summary {tag}.",
                sources=[SRC],
                body=f"Body {tag}.",
                as_of="2026-12-13",
            )
            results[tag] = (res.status, res.warnings)

        return run

    threads = [threading.Thread(target=worker(t)) for t in ("a1", "b2")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)

    assert results == {"a1": ("applied", ()), "b2": ("applied", ())}
    assert _clean(repo)
    authors = _git(repo, "log", "-n", "1", "--format=%an <%ae>").splitlines()
    assert authors == ["agentkit-memory <agentkit-memory@localhost>"]
    tracked_items = _git(
        repo, "ls-tree", "-r", "--name-only", "HEAD", "v3/items"
    ).splitlines()
    assert len(tracked_items) == 2


def test_failing_pre_commit_hook_warns_and_next_publish_commits_full_snapshot(
    repo: Path, tmp_path: Path
) -> None:
    state = tmp_path / "state"
    init_v3_pool(repo, Pool.SYNCED)
    _commit(repo, ".")
    hook = _install_failing_hook(repo)

    id1, res1 = append_item(
        repo,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="k1",
        summary="Keep on disk.",
        sources=[SRC],
        body="Keep on disk.",
        as_of="2026-12-13",
    )
    assert res1.status == "applied"
    assert any("hook blocked" in w for w in res1.warnings)
    assert (repo / "v3" / "items" / f"{id1}.md").is_file()

    hook.unlink()
    id2, res2 = append_item(
        repo,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="k2",
        summary="Second item.",
        sources=[SRC],
        body="Second body.",
        as_of="2026-12-13",
    )
    assert res2.status == "applied" and res2.warnings == ()
    assert _clean(repo)
    head = _head(repo)
    assert f"A\tv3/items/{id1}.md" in head
    assert f"A\tv3/items/{id2}.md" in head


def test_glob_metacharacters_in_pool_path_handled_literally(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "state"
    # Nested pool inside another repo is skipped (B2.4 / I09).
    nested_pool = repo / "dir[1]"
    init_v3_pool(nested_pool, Pool.SYNCED)
    res_nested = commit_v3_snapshot(nested_pool, Pool.SYNCED, state_dir=state)
    assert res_nested.committed is False and res_nested.warnings == ()

    # Dedicated pool repo whose path contains glob metacharacters commits literally.
    glob_pool = tmp_path / "dir[1]"
    glob_pool.mkdir()
    _git(glob_pool, "init", "-q")
    _git(glob_pool, "config", "user.name", "Test")
    _git(glob_pool, "config", "user.email", "test@example.com")
    init_v3_pool(glob_pool, Pool.SYNCED)
    (glob_pool / "v3" / "items" / f"{S1}.md").write_text(
        format_item(
            S1, "s", "S1.", [SRC], "S1 body.", as_of="2026-12-13", recorded_at=TS
        ),
        encoding="utf-8",
    )
    (glob_pool / "other.txt").write_text("unrelated\n", encoding="utf-8")
    monkeypatch.setenv("GIT_GLOB_PATHSPECS", "1")

    res = publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=glob_pool,
            state_dir=state,
            ops=(
                FileOp(
                    rel_path=f"v3/items/{S2}.md",
                    content=format_item(
                        S2,
                        "literal",
                        "Literal.",
                        [SRC],
                        "Literal body.",
                        as_of="2026-12-13",
                        recorded_at=TS,
                    ).encode("utf-8"),
                    create_only=True,
                ),
            ),
        )
    )
    assert res.status == "applied" and res.warnings == ()
    assert res.git is not None and res.git.committed
    assert f"v3/items/{S2}.md" in _head(glob_pool)
    assert "other.txt" not in _head(glob_pool)
