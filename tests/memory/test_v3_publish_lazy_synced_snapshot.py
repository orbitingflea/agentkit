"""Regression tests for lazy per-call synced-pool loading inside `evaluate_conflict_gate`."""

from __future__ import annotations

import fcntl
from pathlib import Path

import pytest

from agentkit.memory import (
    ConflictError,
    FileOp,
    GateError,
    Pool,
    RedirectEntry,
    _publish_gates,
    format_redirects,
    init_v3_pool,
    show_source,
)
from agentkit.memory._locks import pool_lock_path
from tests.memory._support import append_nocommit, make_src, put


def _assert_synced_shared_lock_held(state_dir: Path) -> None:
    """Confirm `apply-synced.lock` is currently held in shared mode by the caller."""
    lock_file = pool_lock_path(state_dir, Pool.SYNCED)
    with lock_file.open("a+", encoding="utf-8") as handle:
        with pytest.raises(BlockingIOError):
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def test_local_publish_skips_synced_snapshot_until_conflict_gate_reads_synced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    code = tmp_path / "code"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)

    src_s1 = make_src(code, "s1.txt", "Synced fact 1\n")
    src_s2 = make_src(code, "s2.txt", "Synced fact 2\n")
    src_l1 = make_src(code, "l1.txt", "Local fact 1\n")
    src_l2 = make_src(code, "l2.txt", "Local fact 2\n")

    id_s1, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="s1",
        summary="Synced 1.",
        sources=[src_s1],
        body="Synced 1 body.",
        as_of="2026-12-13",
    )
    id_s2, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="s2",
        summary="Synced 2.",
        sources=[src_s2],
        body="Synced 2 body.",
        as_of="2026-12-13",
    )

    calls: list[tuple[Path, Pool]] = []
    real_snapshot = _publish_gates.snapshot_pool_v3_files

    def _spy_snapshot(pool_root: Path, pool: Pool):
        _assert_synced_shared_lock_held(state)
        calls.append((pool_root, pool))
        return real_snapshot(pool_root, pool)

    monkeypatch.setattr(_publish_gates, "snapshot_pool_v3_files", _spy_snapshot)

    # 1. Plain local append with synced_root does not snapshot synced.
    id_l1, res1 = append_nocommit(
        local,
        Pool.LOCAL,
        state_dir=state,
        keywords="l1",
        summary="Local 1.",
        sources=[src_l1],
        body="Local 1 body.",
        as_of="2026-12-13",
        synced_root=synced,
    )
    assert res1.status == "applied"
    assert calls == []

    # 2. Local-local conflict still does not snapshot synced.
    id_l2, res2 = append_nocommit(
        local,
        Pool.LOCAL,
        state_dir=state,
        keywords="l2",
        summary="Local 2.",
        sources=[src_l2],
        body="Local 2 body.",
        as_of="2026-12-13",
        revises=[id_l1],
        synced_root=synced,
    )
    assert res2.status == "applied"
    assert calls == []

    # Unrelated local write with only a local-local conflict in before_files skips synced.
    _, res3 = append_nocommit(
        local,
        Pool.LOCAL,
        state_dir=state,
        keywords="l3",
        summary="Local 3.",
        sources=[src_l1],
        body="Local 3 body.",
        as_of="2026-12-13",
        synced_root=synced,
    )
    assert res3.status == "applied"
    assert calls == []

    # 3. synced_read_deps CAS still runs up front without snapshotting synced.
    with pytest.raises(ConflictError, match="synced CAS mismatch"):
        put(
            Pool.LOCAL,
            local,
            state,
            FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),
            synced_read_deps={f"v3/items/{id_s1}.md": "0" * 64},
            synced_root=synced,
        )
    assert calls == []

    # 4. Creating cross-pool conflicts skips synced snapshot (protected by synced_read_deps).
    id_x1, _ = append_nocommit(
        local,
        Pool.LOCAL,
        state_dir=state,
        keywords="x1",
        summary="Cross 1.",
        sources=[src_l1],
        body="Revises synced 1.",
        as_of="2026-12-13",
        revises=[id_s1],
        synced_root=synced,
    )
    assert calls == []

    # 5. Once a cross-pool conflict exists in before_files, synced loads lazily ONCE per publish.
    id_x2, _ = append_nocommit(
        local,
        Pool.LOCAL,
        state_dir=state,
        keywords="x2",
        summary="Cross 2.",
        sources=[src_l2],
        body="Revises synced 2.",
        as_of="2026-12-13",
        revises=[id_s2],
        synced_root=synced,
    )
    assert calls == [(synced, Pool.SYNCED)]

    # Two cross-pool conflicts in before_files still trigger only ONE synced snapshot per call.
    calls.clear()
    _, res_with_two = append_nocommit(
        local,
        Pool.LOCAL,
        state_dir=state,
        keywords="l4",
        summary="Local 4.",
        sources=[src_l1],
        body="Local 4 body.",
        as_of="2026-12-13",
        synced_root=synced,
    )
    assert res_with_two.status == "applied"
    assert calls == [(synced, Pool.SYNCED)]

    # Removing the cross-pool conflicts without receipts loads synced once and blocks on H7.
    receipt_log = tmp_path / "receipts.jsonl"
    for item_id in (id_l1, id_l2):
        show_source(
            synced,
            local,
            item_id,
            repo_root=code,
            receipt_log=receipt_log,
            state_dir=state,
        )
    calls.clear()
    with pytest.raises(GateError, match="H7 conflict gate blocked"):
        put(
            Pool.LOCAL,
            local,
            state,
            FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),
            synced_root=synced,
            receipt_log=receipt_log,
        )
    assert calls == [(synced, Pool.SYNCED)]

    # Resolving all conflicts (including a redirected synced partner) loads synced ONCE.
    id_s3, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="s3",
        summary="Synced 3.",
        sources=[src_s1],
        body="Replacement for synced 1.",
        as_of="2026-12-13",
    )
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(rel_path=f"v3/items/{id_s1}.md", content=None),
        FileOp(
            rel_path="v3/redirects.tsv",
            content=format_redirects(
                [RedirectEntry(old_id=id_s1, new_ids=(id_s3,), date="2026-12-13")]
            ).encode("utf-8"),
        ),
    )
    for item_id in (id_x1, id_x2, id_s2, id_s3):
        show_source(
            synced,
            local,
            item_id,
            repo_root=code,
            receipt_log=receipt_log,
            state_dir=state,
        )
    calls.clear()
    res_clear = put(
        Pool.LOCAL,
        local,
        state,
        FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),
        synced_root=synced,
        receipt_log=receipt_log,
    )
    assert res_clear.status == "applied"
    assert calls == [(synced, Pool.SYNCED)]


def test_resolved_pairs_with_synced_partner_triggers_lazy_synced_snapshot_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    code = tmp_path / "code"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)

    src_s = make_src(code, "s.txt", "Synced fact\n")
    src_l = make_src(code, "l.txt", "Local fact\n")
    id_s, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="s",
        summary="Synced.",
        sources=[src_s],
        body="Synced body.",
        as_of="2026-12-13",
    )
    id_l, _ = append_nocommit(
        local,
        Pool.LOCAL,
        state_dir=state,
        keywords="l",
        summary="Local.",
        sources=[src_l],
        body="Local body.",
        as_of="2026-12-13",
        synced_root=synced,
    )

    calls: list[tuple[Path, Pool]] = []
    real_snapshot = _publish_gates.snapshot_pool_v3_files

    def _spy_snapshot(pool_root: Path, pool: Pool):
        _assert_synced_shared_lock_held(state)
        calls.append((pool_root, pool))
        return real_snapshot(pool_root, pool)

    monkeypatch.setattr(_publish_gates, "snapshot_pool_v3_files", _spy_snapshot)

    # Without receipts, cross-pool resolved_pairs loads synced once and blocks on H7.
    with pytest.raises(GateError, match="newly discovered conflict"):
        put(
            Pool.LOCAL,
            local,
            state,
            FileOp(rel_path=f"v3/items/{id_l}.md", content=None),
            resolved_pairs=((id_l, id_s),),
            synced_root=synced,
        )
    assert calls == [(synced, Pool.SYNCED)]

    # With receipts for both cards, the same publish succeeds and loads synced once.
    receipt_log = tmp_path / "receipts.jsonl"
    for item_id in (id_l, id_s):
        show_source(
            synced,
            local,
            item_id,
            repo_root=code,
            receipt_log=receipt_log,
            state_dir=state,
        )
    calls.clear()
    res = put(
        Pool.LOCAL,
        local,
        state,
        FileOp(rel_path=f"v3/items/{id_l}.md", content=None),
        resolved_pairs=((id_l, id_s),),
        synced_root=synced,
        receipt_log=receipt_log,
    )
    assert res.status == "applied"
    assert calls == [(synced, Pool.SYNCED)]
