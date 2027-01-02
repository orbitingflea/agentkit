"""Tests for SKILL.md guidance, local home-path lint, and v3 full-snapshot git commit."""

from __future__ import annotations

import contextlib
import stat
import subprocess
import threading
from collections.abc import Callable, Generator
from pathlib import Path

import pytest

from agentkit.memory import (
    FileOp,
    Pool,
    PublishRequest,
    StoreLayout,
    append_item,
    commit_v3_snapshot,
    format_item,
    init_v3_pool,
    lint_store,
    publish,
)
from agentkit.memory._extract_io import commit_validated_pool_snapshot
from agentkit.memory._git_commit import has_v3_git_changes
from agentkit.memory._journal import build_journal_op, committed_tx_path
from agentkit.memory._locks import atomic_write_json
from tests.memory._support import append_a1, git, write_item

S1 = "s-03k9ma10001"
S2 = "s-03k9ma10002"
L1 = "l-03k9ma10001"
L2 = "l-03k9ma10002"

SRC = "session:sess-1@a1b2c3d4#L1-L2#sha:0123456789ab"
TS = "2026-12-13T20:15:00Z"


def _seed(pool_dir: Path, item_id: str, body: str = "Base.") -> Path:
    return write_item(
        pool_dir, item_id, keywords="test", summary="Rule.", body=body, source=SRC
    )[0]


_SETUP_IDENTITY = ("-c", "user.name=Init", "-c", "user.email=init@example.com")


def _commit(repo: Path, *add_args: str) -> None:
    git(repo, "add", *add_args)
    git(repo, *_SETUP_IDENTITY, "commit", "-qm", "setup")


def _head(repo: Path) -> str:
    return git(repo, "show", "--name-status", "--format=%s", "HEAD")


def _clean(repo: Path) -> bool:
    return git(repo, "status", "--porcelain").strip() == ""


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
    git(path, "init", "-q")
    return path


def test_lint_allows_home_paths_only_on_local_pool(tmp_path: Path) -> None:
    synced, local = tmp_path / "synced", tmp_path / "local"
    _seed(synced, S1, "Stored at ~/notes and /home/alice/work.")
    _seed(local, L1, "Use ~/t and /home/alice/bin or C:\\Users\\alice\\cfg.")

    synced_rep = lint_store(synced, local, pools=(Pool.SYNCED,))
    assert not synced_rep.ok
    assert any("machine-local home path" in i.message for i in synced_rep.issues)
    assert lint_store(synced, local, pools=(Pool.LOCAL,)).ok

    _seed(local, L2, f"See [other](./{L1}.md).")
    rel_rep = lint_store(synced, local, pools=(Pool.LOCAL,))
    assert not rel_rep.ok
    assert any("relative Markdown prose link" in i.message for i in rel_rep.issues)


def test_publish_auto_commits_full_v3_snapshot_preserving_unrelated_files(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "state"
    git(repo, "config", "user.name", "Memory Tester")
    git(repo, "config", "user.email", "tester@example.com")
    init_v3_pool(repo, Pool.SYNCED)
    _commit(repo, "v3")
    (repo / "unrelated_staged.txt").write_text("keep staged\n", encoding="utf-8")
    git(repo, "add", "unrelated_staged.txt")
    (repo / "unrelated_dirty.txt").write_text("keep dirty\n", encoding="utf-8")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "bogus.git"))

    new_id, res = append_a1(
        repo,
        Pool.SYNCED,
        state_dir=state,
        keywords="sync, test",
        summary="New synced item.",
        sources=[SRC],
        body="New synced body.",
        as_of="2026-12-13",
    )
    assert res.status == "applied" and res.warnings == ()
    assert res.git is not None and res.git.committed
    show1 = git(repo, "show", "--name-status", "--format=%an <%ae> | %s", "HEAD")
    assert "Memory Tester <tester@example.com>" in show1
    assert f"A\tv3/items/{new_id}.md" in show1
    assert "unrelated_" not in show1
    status1 = git(repo, "status", "--porcelain")
    assert "A  unrelated_staged.txt" in status1
    assert "?? unrelated_dirty.txt" in status1

    # Linked git worktree also commits cleanly.
    wt = tmp_path / "repo-wt"
    git(repo, "worktree", "add", "-q", "-b", "wt-branch", str(wt))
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

    lid, res_nested = append_a1(
        nested_local,
        Pool.LOCAL,
        state_dir=state,
        keywords="host",
        summary="Host only.",
        sources=[SRC],
        body="Host only ~/bin.",
        as_of="2026-12-13",
    )
    assert res_nested.status == "applied" and res_nested.warnings == ()
    assert (nested_local / "v3" / "items" / f"{lid}.md").is_file()
    assert f"{lid}.md" not in _head(repo)
    assert "?? local-mem/" in git(repo, "status", "--porcelain")

    own_local = tmp_path / "own-local-mem"
    own_local.mkdir()
    git(own_local, "init", "-q")
    init_v3_pool(own_local, Pool.LOCAL)
    _commit(own_local, ".")

    lid2, res_own = append_a1(
        own_local,
        Pool.LOCAL,
        state_dir=state,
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
    authors = git(repo, "log", "-n", "1", "--format=%an <%ae>").splitlines()
    assert authors == ["agentkit-memory <agentkit-memory@localhost>"]
    tracked_items = git(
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

    id1, res1 = append_a1(
        repo,
        Pool.SYNCED,
        state_dir=state,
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
    id2, res2 = append_a1(
        repo,
        Pool.SYNCED,
        state_dir=state,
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
    git(glob_pool, "init", "-q")
    git(glob_pool, "config", "user.name", "Test")
    git(glob_pool, "config", "user.email", "test@example.com")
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


def test_commit_validated_pool_snapshot_skips_lint_when_clean_or_no_git(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "state"
    init_v3_pool(repo, Pool.SYNCED)
    _seed(repo, S1, "Clean committed item.")
    _commit(repo, "v3")
    (repo / "unrelated.txt").write_text("dirty outside v3\n", encoding="utf-8")

    # Non-git pool also skips lint after verify_v3_store succeeds.
    no_git = tmp_path / "no_git_pool"
    init_v3_pool(no_git, Pool.SYNCED)
    _seed(no_git, S1, "Has ~/home-path lint issue in non-git pool.")

    lint_calls = 0

    def _fail_if_lint_called(*_args: object, **_kwargs: object) -> object:
        nonlocal lint_calls
        lint_calls += 1
        raise AssertionError("lint_store should not run when nothing needs committing")

    monkeypatch.setattr("agentkit.memory._extract_io.lint_store", _fail_if_lint_called)

    warnings: list[str] = []
    commit_validated_pool_snapshot(
        StoreLayout(synced=repo, local=None),
        Pool.SYNCED,
        state_dir=state,
        warnings=warnings,
    )
    commit_validated_pool_snapshot(
        StoreLayout(synced=no_git, local=None),
        Pool.SYNCED,
        state_dir=state,
        warnings=warnings,
    )
    assert warnings == []
    assert lint_calls == 0

    # verify_v3_store still runs first even when there is no .git or v3 is clean.
    (no_git / "v3" / "store.toml").write_text("version = 2\n", encoding="utf-8")
    commit_validated_pool_snapshot(
        StoreLayout(synced=no_git, local=None),
        Pool.SYNCED,
        state_dir=state,
        warnings=warnings,
    )
    assert any("store validation failed" in w for w in warnings)

    # Already-committed lint-failing content is not re-linted while v3 is clean.
    _seed(repo, S2, "Committed ~/home-path lint issue.")
    _commit(repo, "v3")
    warnings.clear()
    commit_validated_pool_snapshot(
        StoreLayout(synced=repo, local=None),
        Pool.SYNCED,
        state_dir=state,
        warnings=warnings,
    )
    assert warnings == []
    assert lint_calls == 0


def test_commit_validated_pool_snapshot_commits_dirty_v3_and_blocks_bad_lint(
    repo: Path, tmp_path: Path
) -> None:
    state = tmp_path / "state"
    init_v3_pool(repo, Pool.SYNCED)
    _commit(repo, "v3")
    # Even if git config hides untracked files, uncommitted v3 items must be detected.
    git(repo, "config", "status.showUntrackedFiles", "no")

    _seed(repo, S1, "Valid uncommitted item.")
    assert has_v3_git_changes(repo)
    warnings: list[str] = []
    commit_validated_pool_snapshot(
        StoreLayout(synced=repo, local=None),
        Pool.SYNCED,
        state_dir=state,
        warnings=warnings,
    )
    assert warnings == []
    assert f"v3/items/{S1}.md" in _head(repo)
    assert not has_v3_git_changes(repo)

    # Uncommitted lint-failing item still triggers lint warning and blocks commit.
    head_before = git(repo, "rev-parse", "HEAD").strip()
    _seed(repo, S2, "Uncommitted ~/home-path violation.")
    commit_validated_pool_snapshot(
        StoreLayout(synced=repo, local=None),
        Pool.SYNCED,
        state_dir=state,
        warnings=warnings,
    )
    assert any("lint failed" in w for w in warnings)
    assert git(repo, "rev-parse", "HEAD").strip() == head_before


def test_has_v3_git_changes_falls_back_on_git_error_or_symlink(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "state"
    init_v3_pool(repo, Pool.SYNCED)
    _commit(repo, "v3")

    with monkeypatch.context() as mp:
        # Non-zero git status exit falls back to True (full lint + commit path).
        mp.setattr(
            "agentkit.memory._git_commit._run_git",
            lambda *_a, **_kw: subprocess.CompletedProcess(
                ["git"], 128, "", "fatal: bad"
            ),
        )
        assert has_v3_git_changes(repo)

        # OSError from git falls back to True.
        def _raise_oserror(*_a: object, **_kw: object) -> object:
            raise OSError("git missing")

        mp.setattr("agentkit.memory._git_commit._run_git", _raise_oserror)
        assert has_v3_git_changes(repo)

    # Symlinked .git falls back to full path so commit_v3_snapshot warns safely.
    poisoned = tmp_path / "poisoned"
    init_v3_pool(poisoned, Pool.SYNCED)
    (poisoned / ".git").symlink_to(repo / ".git")
    assert has_v3_git_changes(poisoned)
    warnings: list[str] = []
    commit_validated_pool_snapshot(
        StoreLayout(synced=poisoned, local=None),
        Pool.SYNCED,
        state_dir=state,
        warnings=warnings,
    )
    assert any("symlink" in w for w in warnings)

    # Empty/corrupt .git inside an outer repo that ignores the pool must not walk up.
    (repo / ".gitignore").write_text("nested/\n", encoding="utf-8")
    _commit(repo, ".gitignore")
    nested = repo / "nested"
    init_v3_pool(nested, Pool.SYNCED)
    (nested / ".git").mkdir()
    assert has_v3_git_changes(nested)
    nested_warnings: list[str] = []
    commit_validated_pool_snapshot(
        StoreLayout(synced=nested, local=None),
        Pool.SYNCED,
        state_dir=state,
        warnings=nested_warnings,
    )
    assert any("inside another git repository" in w for w in nested_warnings)


def test_commit_validated_pool_snapshot_replays_pending_journal_before_clean_skip(
    repo: Path, tmp_path: Path
) -> None:
    state = tmp_path / "state"
    init_v3_pool(repo, Pool.SYNCED)
    _commit(repo, "v3")

    # Simulate a crash after persisting committed.json but before applying to disk.
    item_text = format_item(
        S1,
        "wal",
        "Recovered.",
        [SRC],
        "Recovered body.",
        as_of="2026-12-13",
        recorded_at=TS,
    ).encode("utf-8")
    rel = f"v3/items/{S1}.md"
    atomic_write_json(
        committed_tx_path(state, Pool.SYNCED),
        {
            "pool": Pool.SYNCED.value,
            "pool_root": str(repo.resolve()),
            "ops": [
                build_journal_op(
                    rel, old_sha256=None, content=item_text, create_only=True
                )
            ],
        },
    )
    assert not (repo / rel).exists()
    assert not has_v3_git_changes(repo)

    warnings: list[str] = []
    commit_validated_pool_snapshot(
        StoreLayout(synced=repo, local=None),
        Pool.SYNCED,
        state_dir=state,
        warnings=warnings,
    )
    assert warnings == []
    assert (repo / rel).is_file()
    assert rel in _head(repo)
    assert not committed_tx_path(state, Pool.SYNCED).exists()


def test_has_v3_git_changes_detects_gitignored_untracked_v3_only(
    repo: Path, tmp_path: Path
) -> None:
    state = tmp_path / "state"
    (repo / ".gitignore").write_text("v3/\n", encoding="utf-8")
    _commit(repo, ".gitignore")
    init_v3_pool(repo, Pool.SYNCED)
    assert has_v3_git_changes(repo)
    warnings: list[str] = []
    commit_validated_pool_snapshot(
        StoreLayout(synced=repo, local=None),
        Pool.SYNCED,
        state_dir=state,
        warnings=warnings,
    )
    assert any("git commit failed" in w for w in warnings)

    tracked = tmp_path / "tracked"
    tracked.mkdir()
    git(tracked, "init", "-q")
    init_v3_pool(tracked, Pool.SYNCED)
    (tracked / ".gitignore").write_text("v3/ignored.tmp\n", encoding="utf-8")
    _commit(tracked, "v3", ".gitignore")
    (tracked / "v3" / "ignored.tmp").write_text("scratch\n", encoding="utf-8")
    assert not has_v3_git_changes(tracked)


def test_commit_validated_pool_snapshot_checks_v3_under_read_locked_pools(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "state"
    init_v3_pool(repo, Pool.SYNCED)
    _commit(repo, "v3")

    import agentkit.memory._extract_io as extract_io

    real_lock = extract_io.read_locked_pools
    real_has_changes = extract_io.has_v3_git_changes
    lock_depth = 0
    checked_depths: list[int] = []

    @contextlib.contextmanager
    def _tracking_lock(
        lock_state_dir: Path, *, synced: bool = False, local: bool = False
    ) -> Generator[None]:
        nonlocal lock_depth
        with real_lock(lock_state_dir, synced=synced, local=local):
            lock_depth += 1
            try:
                yield
            finally:
                lock_depth -= 1

    def _tracking_has_changes(pool_root: Path) -> bool:
        checked_depths.append(lock_depth)
        return real_has_changes(pool_root)

    monkeypatch.setattr(extract_io, "read_locked_pools", _tracking_lock)
    monkeypatch.setattr(extract_io, "has_v3_git_changes", _tracking_has_changes)
    warnings: list[str] = []
    commit_validated_pool_snapshot(
        StoreLayout(synced=repo, local=None),
        Pool.SYNCED,
        state_dir=state,
        warnings=warnings,
    )
    assert warnings == []
    assert checked_depths == [1]


def test_drain_all_replays_pending_wal_and_warns_on_corrupt_store_or_unowned_copy(
    repo: Path, tmp_path: Path
) -> None:
    from agentkit.memory._drain import drain_all
    from agentkit.memory._journal import mark_pool_copy

    state = tmp_path / "state"
    init_v3_pool(repo, Pool.SYNCED)
    _commit(repo, "v3")

    host = tmp_path / "host.toml"
    host.write_text(
        f'[paths]\nsynced = "{repo}"\nstate_dir = "{state}"\n'
        "[compactor]\nenabled = false\n",
        encoding="utf-8",
    )

    item_text = format_item(
        S1,
        "wal",
        "Recovered in drain.",
        [SRC],
        "Recovered body.",
        as_of="2026-12-13",
        recorded_at=TS,
    ).encode("utf-8")
    rel = f"v3/items/{S1}.md"
    atomic_write_json(
        committed_tx_path(state, Pool.SYNCED),
        {
            "pool": Pool.SYNCED.value,
            "pool_root": str(repo.resolve()),
            "ops": [
                build_journal_op(
                    rel, old_sha256=None, content=item_text, create_only=True
                )
            ],
        },
    )
    assert not has_v3_git_changes(repo)

    summary = drain_all(state, host_config=host, spawn=False, now=100.0)
    assert "warnings" not in summary
    assert (repo / rel).is_file()
    assert rel in _head(repo)
    assert not committed_tx_path(state, Pool.SYNCED).exists()

    no_git = tmp_path / "no_git_bad"
    init_v3_pool(no_git, Pool.SYNCED)
    (no_git / "v3" / "store.toml").write_text("version = 2\n", encoding="utf-8")
    bad_host = tmp_path / "bad_host.toml"
    bad_host.write_text(
        f'[paths]\nsynced = "{no_git}"\nstate_dir = "{state}"\n'
        "[compactor]\nenabled = false\n",
        encoding="utf-8",
    )
    bad_summary = drain_all(state, host_config=bad_host, spawn=False, now=100.0)
    assert any("store validation failed" in w for w in bad_summary.get("warnings", []))

    copy_dir = tmp_path / "copy_only"
    mark_pool_copy(copy_dir)
    copy_host = tmp_path / "copy_host.toml"
    copy_host.write_text(
        f'[paths]\nsynced = "{copy_dir}"\nstate_dir = "{state}"\n'
        "[compactor]\nenabled = false\n",
        encoding="utf-8",
    )
    copy_summary = drain_all(state, host_config=copy_host, spawn=False, now=100.0)
    assert any(
        "read-only copy without paths.synced_url configured" in w
        for w in copy_summary.get("warnings", [])
    )
