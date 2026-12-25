"""Regression tests for Slice 2 git resolution isolation, crash recovery, and initial push fixes."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentkit.memory import (
    FileOp,
    Pool,
    PublishRequest,
    _journal,
    append_item,
    commit_v3_snapshot,
    format_item,
    init_v3_pool,
    publish,
    show_source,
)
from agentkit.memory._journal import (
    committed_tx_path,
    recover_pending_tx,
)
from tests.memory._support import git, init_git_pool, make_src

S1 = "s-03k9ma10001"
TS = "2026-12-13T20:15:00Z"


def test_i08_i16_journal_crash_recovery_and_initial_push(
    tmp_path: Path,
) -> None:
    state = tmp_path / "state"
    receipt_log = tmp_path / "receipts.jsonl"
    code = tmp_path / "code"
    src1 = make_src(code, "1.txt", "Fact 1\n")
    src2 = make_src(code, "2.txt", "Fact 2\n")

    repo_a = init_git_pool(tmp_path / "repo_a", Pool.SYNCED)

    id1, _ = append_item(
        repo_a,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="k1",
        summary="One.",
        sources=[src1],
        body="Body 1.",
        as_of="2026-12-13",
    )
    id2, _ = append_item(
        repo_a,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="k2",
        summary="Two.",
        sources=[src2],
        body="Body 2.",
        as_of="2026-12-13",
        revises=[id1],
    )
    for iid in (id1, id2):
        show_source(
            repo_a, None, iid, repo_root=code, receipt_log=receipt_log, state_dir=state
        )

    class _Crash(RuntimeError):
        pass

    def _boom(_cpath: Path) -> None:
        raise _Crash("after journal commit")

    with pytest.raises(_Crash), pytest.MonkeyPatch.context() as mp:
        mp.setattr(_journal, "apply_committed_journal_locked", _boom)
        publish(
            PublishRequest(
                pool=Pool.SYNCED,
                pool_root=repo_a,
                state_dir=state,
                receipt_log=receipt_log,
                ops=(
                    FileOp(rel_path=f"v3/items/{id1}.md", content=None),
                    FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),
                ),
                auto_commit=False,
            ),
        )
    assert committed_tx_path(state, Pool.SYNCED).is_file()
    assert recover_pending_tx(state, Pool.SYNCED) is True
    assert not (repo_a / "v3" / "items" / f"{id1}.md").exists()

    (repo_a / "unrelated.txt").write_text("do not commit\n", encoding="utf-8")
    git(repo_a, "add", "unrelated.txt")
    res_commit = commit_v3_snapshot(repo_a, Pool.SYNCED, state_dir=state)
    assert res_commit.committed
    assert "unrelated.txt" not in git(repo_a, "show", "--name-status", "HEAD")
    assert "A  unrelated.txt" in git(repo_a, "status", "--porcelain")

    # Initial commit on an unborn branch with auto_push=True pushes to remote.
    remote = tmp_path / "remote.git"
    remote.mkdir()
    git(remote, "init", "--bare", "-q")
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    git(fresh, "init", "-q", "-b", "main")
    git(fresh, "config", "user.name", "Tester")
    git(fresh, "config", "user.email", "tester@example.com")
    git(fresh, "remote", "add", "origin", str(remote))
    git(fresh, "config", "branch.main.remote", "origin")
    git(fresh, "config", "branch.main.merge", "refs/heads/main")
    init_v3_pool(fresh, Pool.SYNCED)
    _, res_init = append_item(
        fresh,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="init",
        summary="First item.",
        sources=[src1],
        body="First commit push.",
        as_of="2026-12-13",
        auto_push=True,
    )
    assert res_init.git is not None and res_init.git.committed and res_init.git.pushed
    assert (
        git(remote, "rev-parse", "refs/heads/main").strip()
        == git(fresh, "rev-parse", "HEAD").strip()
    )


def test_i09_local_publish_recovers_committed_synced_journal_under_lock(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    src = make_src(tmp_path / "code", "s.txt", "synced fact\n")

    class _Crash(RuntimeError):
        pass

    raw_s1 = format_item(
        S1, "k1", "S1.", [src], "Synced body.", as_of="2026-12-13", recorded_at=TS
    ).encode("utf-8")
    with pytest.raises(_Crash), pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            _journal,
            "apply_committed_journal_locked",
            lambda _p: (_ for _ in ()).throw(_Crash("boom")),
        )
        publish(
            PublishRequest(
                pool=Pool.SYNCED,
                pool_root=synced,
                state_dir=state,
                ops=(FileOp(rel_path=f"v3/items/{S1}.md", content=raw_s1),),
                auto_commit=False,
            ),
        )
    assert committed_tx_path(state, Pool.SYNCED).is_file()
    assert not (synced / "v3" / "items" / f"{S1}.md").exists()

    # Local publish referencing S1 recovers the committed synced journal inside write_locked_pool.
    _, res_l = append_item(
        local,
        Pool.LOCAL,
        state_dir=state,
        host_tag="a1",
        keywords="l1",
        summary="Cites S1.",
        sources=[src],
        body=f"Follows {S1}.",
        as_of="2026-12-13",
        synced_root=synced,
        auto_commit=False,
    )
    assert res_l.status == "applied"
    assert not committed_tx_path(state, Pool.SYNCED).exists()
    assert (synced / "v3" / "items" / f"{S1}.md").is_file()
