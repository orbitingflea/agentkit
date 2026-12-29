"""Tests for transactional `publish()`, H7 state-diff gate, crash replay, R1 trailers, and R7 push pause."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentkit.memory import (
    ConflictError,
    ExternalMutationError,
    FileOp,
    GateError,
    Pool,
    PublishRequest,
    _journal,
    commit_v3_snapshot,
    format_channel,
    format_conflicts_json,
    format_item,
    init_v3_pool,
    load_item,
    load_routing,
    mint_repo_source,
    publish,
    read_item,
    resolve_source,
)
from agentkit.memory._journal import committed_tx_path, recover_pending_tx
from agentkit.memory._source import append_receipt
from tests.memory._support import append_a1, init_git_pool, put

TS = "2026-12-13T20:15:00Z"


def _make_verified_source(repo: Path, rel: str, text: str) -> str:
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    lines = text.splitlines()
    return mint_repo_source(rel, 1, len(lines), text)


def test_h7_state_diff_conflict_gate_path_a_path_b_and_r2_newly_discovered(
    tmp_path: Path,
) -> None:
    synced = init_git_pool(tmp_path / "synced", Pool.SYNCED)
    state = tmp_path / "state"
    receipt_log = tmp_path / "receipts.jsonl"
    src_a = _make_verified_source(
        tmp_path / "code", "doc_a.txt", "Rule A original fact\n"
    )
    src_b = _make_verified_source(
        tmp_path / "code", "doc_b.txt", "Rule B revising fact\n"
    )

    id_a, _ = append_a1(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="rule-a",
        summary="Original rule A.",
        sources=[src_a],
        body="Use mode A.",
        as_of="2026-12-10",
    )
    id_b, _ = append_a1(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="rule-b",
        summary="Newer rule B.",
        sources=[src_b],
        body="Use mode B.",
        as_of="2026-12-13",
        revises=[id_a],
    )

    # R2: Item frontmatter has NO `revises:` field; conflict is in conflicts.json.
    raw_b = (synced / "v3" / "items" / f"{id_b}.md").read_text(encoding="utf-8")
    assert "revises:" not in raw_b
    routing = load_routing(synced, None, state_dir=state)
    assert len(routing.conflicts) == 1
    assert {routing.conflicts[0].id_a, routing.conflicts[0].id_b} == {id_a, id_b}

    # Path A: Filing id_b into a channel without mutating id_a/id_b/conflicts succeeds WITHOUT receipts!
    ch_bytes = format_channel(
        "global", "Global rules.", "always", "2026-12-13", [id_a, id_b]
    ).encode("utf-8")
    res_a = publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=state,
            ops=(FileOp(rel_path="v3/channels/global.md", content=ch_bytes),),
        )
    )
    assert res_a.status == "applied"

    # Path B blocked: deleting id_a or clearing conflicts.json without BOTH receipts fails!
    with pytest.raises(GateError, match="H7 conflict gate blocked"):
        publish(
            PublishRequest(
                pool=Pool.SYNCED,
                pool_root=synced,
                state_dir=state,
                ops=(
                    FileOp(rel_path=f"v3/items/{id_a}.md", content=None),
                    FileOp(
                        rel_path="v3/channels/global.md",
                        content=format_channel(
                            "global", "Global rules.", "always", "2026-12-13", [id_b]
                        ).encode("utf-8"),
                    ),
                    FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),
                ),
                receipt_log=receipt_log,
            )
        )

    # Issue receipt for ONLY id_a -> still blocked (needs BOTH sides!).
    item_a = load_item(synced / "v3" / "items" / f"{id_a}.md", pool=Pool.SYNCED)
    item_b = load_item(synced / "v3" / "items" / f"{id_b}.md", pool=Pool.SYNCED)
    res_src_a = resolve_source(src_a, repo_root=tmp_path / "code")
    res_src_b = resolve_source(src_b, repo_root=tmp_path / "code")
    assert res_src_a.verified and res_src_b.verified
    append_receipt(
        receipt_log,
        item_id=item_a.id,
        item_rev=item_a.revision.sha256,
        allowed_sources=item_a.sources,
        resolved=res_src_a,
    )

    with pytest.raises(GateError, match=id_b):
        publish(
            PublishRequest(
                pool=Pool.SYNCED,
                pool_root=synced,
                state_dir=state,
                ops=(FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),),
                receipt_log=receipt_log,
            )
        )

    # Issue receipt for id_b -> Path B succeeds and attaches R1 git Resolution trailer!
    append_receipt(
        receipt_log,
        item_id=item_b.id,
        item_rev=item_b.revision.sha256,
        allowed_sources=item_b.sources,
        resolved=res_src_b,
    )
    res_b = publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=state,
            ops=(
                FileOp(rel_path=f"v3/items/{id_a}.md", content=None),
                FileOp(
                    rel_path="v3/channels/global.md",
                    content=format_channel(
                        "global", "Global rules.", "always", "2026-12-13", [id_b]
                    ).encode("utf-8"),
                ),
                FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),
            ),
            receipt_log=receipt_log,
        )
    )
    assert res_b.status == "applied"
    assert not (synced / "v3" / "items" / f"{id_a}.md").exists()
    assert load_routing(synced, None, state_dir=state).conflicts == ()

    # R2: Newly discovered contradiction declared via resolved_pairs requires both receipts.
    id_c, _ = append_a1(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="rule-c",
        summary="Rule C.",
        sources=[src_a],
        body="Rule C body.",
        as_of="2026-12-13",
    )
    with pytest.raises(GateError, match="newly discovered conflict"):
        publish(
            PublishRequest(
                pool=Pool.SYNCED,
                pool_root=synced,
                state_dir=state,
                ops=(FileOp(rel_path=f"v3/items/{id_c}.md", content=None),),
                resolved_pairs=((id_b, id_c),),
                receipt_log=receipt_log,
            )
        )

    # A write to the local pool cannot resolve a pair of synced cards.
    local = tmp_path / "local"
    init_v3_pool(local, Pool.LOCAL)
    with pytest.raises(GateError, match="is not in the local pool"):
        publish(
            PublishRequest(
                pool=Pool.LOCAL,
                pool_root=local,
                synced_root=synced,
                state_dir=state,
                ops=(FileOp(rel_path="v3/conflicts.json", content=b"[ ]\n"),),
                resolved_pairs=((id_b, id_c),),
                receipt_log=receipt_log,
            )
        )


def test_cas_and_crash_replay_at_every_step_plus_external_mutation_guard(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    src = "session:s1@a1b2c3d4#L1-L2#sha:0123456789ab"
    s1 = "s-03k9ma10001"
    s2 = "s-03k9ma10002"
    raw1 = format_item(
        s1, "k1", "S1.", [src], "Body 1.", as_of="2026-12-13", recorded_at=TS
    ).encode("utf-8")
    raw2 = format_item(
        s2, "k2", "S2.", [src], "Body 2.", as_of="2026-12-13", recorded_at=TS
    ).encode("utf-8")

    # CAS mismatch fails before writing anything.
    with pytest.raises(ConflictError):
        put(
            Pool.SYNCED,
            synced,
            state,
            FileOp(rel_path=f"v3/items/{s1}.md", content=raw1, create_only=True),
            read_deps={f"v3/items/{s1}.md": "0" * 64},
        )

    # Crash right after Step 3 (committed.json exists, Step 4 never ran).
    class _SimulatedCrash(RuntimeError):
        pass

    def _crash_after_journal(_cpath: Path) -> None:
        raise _SimulatedCrash("power loss after journal commit")

    with pytest.raises(_SimulatedCrash), pytest.MonkeyPatch.context() as mp:
        mp.setattr(_journal, "apply_committed_journal_locked", _crash_after_journal)
        put(
            Pool.SYNCED,
            synced,
            state,
            FileOp(rel_path=f"v3/items/{s1}.md", content=raw1, create_only=True),
            FileOp(rel_path=f"v3/items/{s2}.md", content=raw2, create_only=True),
        )
    assert committed_tx_path(state, Pool.SYNCED).is_file()
    assert not (synced / "v3" / "items" / f"{s1}.md").exists()

    # Read-before-serve recovery on read_item replays Steps 4–5 cleanly!
    loaded = read_item(synced, None, s1, state_dir=state)
    assert loaded.body == "Body 1."
    assert (synced / "v3" / "items" / f"{s2}.md").is_file()
    assert not committed_tx_path(state, Pool.SYNCED).exists()

    # Crash mid-Step 4 (after op 1 succeeds, before op 2) -> idempotent recovery finishes op 2!
    raw1_v2 = format_item(
        s1, "k1", "S1 v2.", [src], "Body 1 v2.", as_of="2026-12-13", recorded_at=TS
    ).encode("utf-8")
    raw2_v2 = format_item(
        s2, "k2", "S2 v2.", [src], "Body 2 v2.", as_of="2026-12-13", recorded_at=TS
    ).encode("utf-8")
    seen_ops: list[str] = []

    def _crash_before_second(pool_root: Path, rel: str) -> Path:
        seen_ops.append(rel)
        if len(seen_ops) == 2:
            raise _SimulatedCrash("mid-apply crash")
        return pool_root / rel

    with pytest.raises(_SimulatedCrash), pytest.MonkeyPatch.context() as mp:
        mp.setattr(_journal, "_safe_pool_target", _crash_before_second)
        put(
            Pool.SYNCED,
            synced,
            state,
            FileOp(rel_path=f"v3/items/{s1}.md", content=raw1_v2),
            FileOp(rel_path=f"v3/items/{s2}.md", content=raw2_v2),
        )
    assert (synced / "v3" / "items" / f"{s1}.md").read_bytes() == raw1_v2
    assert (synced / "v3" / "items" / f"{s2}.md").read_bytes() == raw2
    assert recover_pending_tx(state, Pool.SYNCED) is True
    assert (synced / "v3" / "items" / f"{s2}.md").read_bytes() == raw2_v2

    # External mutation to unexpected third hash raises ExternalMutationError!
    raw1_v3 = format_item(
        s1, "k1", "S1 v3.", [src], "Body 1 v3.", as_of="2026-12-13", recorded_at=TS
    ).encode("utf-8")
    with pytest.raises(_SimulatedCrash), pytest.MonkeyPatch.context() as mp:
        mp.setattr(_journal, "apply_committed_journal_locked", _crash_after_journal)
        put(
            Pool.SYNCED,
            synced,
            state,
            FileOp(rel_path=f"v3/items/{s1}.md", content=raw1_v3),
        )
    (synced / "v3" / "items" / f"{s1}.md").write_text(
        "external tamper", encoding="utf-8"
    )
    with pytest.raises(ExternalMutationError):
        recover_pending_tx(state, Pool.SYNCED)


def test_journal_recovery_fsyncs_parent_dirs_for_skipped_ops_before_unlink(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    src = "session:s1@a1b2c3d4#L1-L2#sha:0123456789ab"
    s1 = "s-03k9ma10001"
    s2 = "s-03k9ma10002"
    raw1 = format_item(
        s1, "k1", "S1.", [src], "Body 1.", as_of="2026-12-13", recorded_at=TS
    ).encode("utf-8")
    raw2 = format_item(
        s2, "k2", "S2.", [src], "Body 2.", as_of="2026-12-13", recorded_at=TS
    ).encode("utf-8")
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(rel_path=f"v3/items/{s1}.md", content=raw1, create_only=True),
    )

    class _SimulatedCrash(RuntimeError):
        pass

    real_fsync_dir = _journal.fsync_dir
    items_dir = (synced / "v3" / "items").resolve()
    cpath = committed_tx_path(state, Pool.SYNCED)
    tx_dir = cpath.parent.resolve()

    # 1. Crash after target.unlink() and before fsync_dir(target.parent).
    def _crash_on_items_fsync(directory: str | Path) -> None:
        if Path(directory).resolve() == items_dir:
            raise _SimulatedCrash("crash before parent dir fsync")
        real_fsync_dir(directory)

    with pytest.raises(_SimulatedCrash), pytest.MonkeyPatch.context() as mp:
        mp.setattr(_journal, "fsync_dir", _crash_on_items_fsync)
        put(
            Pool.SYNCED,
            synced,
            state,
            FileOp(rel_path=f"v3/items/{s1}.md", content=None),
        )
    assert not (synced / "v3" / "items" / f"{s1}.md").exists()
    assert cpath.is_file()

    # Recovery sees s1 already absent (skipped) yet still fsyncs v3/items before journal unlink.
    events: list[tuple[Path, bool]] = []

    def _spy_fsync_dir(directory: str | Path) -> None:
        events.append((Path(directory).resolve(), cpath.exists()))
        real_fsync_dir(directory)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_journal, "fsync_dir", _spy_fsync_dir)
        assert recover_pending_tx(state, Pool.SYNCED) is True
    assert not cpath.exists()
    assert events == [
        (tx_dir, True),
        (items_dir, True),
        (tx_dir, False),
    ]

    # 2. Crash after write becomes visible and before fsync_dir(target.parent).
    real_atomic_write = _journal.atomic_write_bytes

    def _write_then_crash_before_dir_sync(
        path: Path,
        data: bytes,
        *,
        tmp_dir: Path | None = None,
        mode: int = 0o600,
        create_only: bool = False,
    ) -> None:
        real_atomic_write(
            path, data, tmp_dir=tmp_dir, mode=mode, create_only=create_only
        )
        if path.parent.resolve() == items_dir:
            raise _SimulatedCrash("crash after replace before parent dir fsync")

    with pytest.raises(_SimulatedCrash), pytest.MonkeyPatch.context() as mp:
        mp.setattr(_journal, "atomic_write_bytes", _write_then_crash_before_dir_sync)
        put(
            Pool.SYNCED,
            synced,
            state,
            FileOp(rel_path=f"v3/items/{s2}.md", content=raw2, create_only=True),
        )
    assert (synced / "v3" / "items" / f"{s2}.md").read_bytes() == raw2
    assert cpath.is_file()

    events.clear()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_journal, "fsync_dir", _spy_fsync_dir)
        assert recover_pending_tx(state, Pool.SYNCED) is True
    assert not cpath.exists()
    assert events == [
        (tx_dir, True),
        (items_dir, True),
        (tx_dir, False),
    ]


def test_r1_durable_trailers_across_concurrent_publishes_and_r7_push_pause(
    tmp_path: Path,
) -> None:
    synced = init_git_pool(tmp_path / "synced", Pool.SYNCED)
    state = tmp_path / "state"
    receipt_log = tmp_path / "receipts.jsonl"
    code = tmp_path / "code"
    src1 = _make_verified_source(code, "a.txt", "Fact A\n")
    src2 = _make_verified_source(code, "b.txt", "Fact B\n")
    src3 = _make_verified_source(code, "c.txt", "Fact C\n")
    src4 = _make_verified_source(code, "d.txt", "Fact D\n")

    id1, _ = append_a1(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="a",
        summary="A",
        sources=[src1],
        body="A",
        as_of="2026-12-13",
    )
    id2, _ = append_a1(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="b",
        summary="B",
        sources=[src2],
        body="B",
        as_of="2026-12-13",
        revises=[id1],
    )
    id3, _ = append_a1(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="c",
        summary="C",
        sources=[src3],
        body="C",
        as_of="2026-12-13",
    )
    id4, _ = append_a1(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="d",
        summary="D",
        sources=[src4],
        body="D",
        as_of="2026-12-13",
        revises=[id3],
    )

    for iid, src in ((id1, src1), (id2, src2), (id3, src3), (id4, src4)):
        it = load_item(synced / "v3" / "items" / f"{iid}.md", pool=Pool.SYNCED)
        append_receipt(
            receipt_log,
            item_id=it.id,
            item_rev=it.revision.sha256,
            allowed_sources=it.sources,
            resolved=resolve_source(src, repo_root=code),
        )

    # Writer A resolves (id1, id2) and exits before git commit (auto_commit=False).
    routing = load_routing(synced, None, state_dir=state)
    remaining_c = [c for c in routing.conflicts if id1 not in (c.id_a, c.id_b)]
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(rel_path=f"v3/items/{id1}.md", content=None),
        FileOp(
            rel_path="v3/conflicts.json",
            content=format_conflicts_json(remaining_c).encode("utf-8"),
        ),
        receipt_log=receipt_log,
    )
    assert not (synced / "v3" / "items" / f"{id1}.md").exists()

    # Writer B resolves (id3, id4) and runs commit_v3_snapshot -> captures BOTH mutations!
    publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=state,
            ops=(
                FileOp(rel_path=f"v3/items/{id3}.md", content=None),
                FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),
            ),
            receipt_log=receipt_log,
            auto_commit=True,
        )
    )
    assert not (synced / "v3" / "items" / f"{id3}.md").exists()
    assert load_routing(synced, None, state_dir=state).conflicts == ()

    # Writer A's delayed commit_v3_snapshot is a clean no-op.
    res_delayed = commit_v3_snapshot(synced, Pool.SYNCED, state_dir=state)
    assert not res_delayed.committed and res_delayed.warnings == ()

    # R7: Auto-push with broken/missing remote fails loud without wedging future syncs.
    res_push = commit_v3_snapshot(synced, Pool.SYNCED, state_dir=state, auto_push=True)
    assert not res_push.pushed
    assert any("auto-push failed" in w for w in res_push.warnings)
