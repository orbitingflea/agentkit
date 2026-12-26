"""Regression tests for cross-pool Compactor CAS, winner protection, and H7 receipts."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentkit.memory import (
    FileOp,
    GateError,
    HostConfig,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    RedirectEntry,
    SourcesConfig,
    format_item,
    format_redirects,
    init_v3_pool,
    load_routing,
    show_source,
)
from agentkit.memory._compactor_context import load_pool_snapshot
from agentkit.memory._compactor_tool_state import CompactorToolContext
from agentkit.memory._compactor_tools import CompactorToolSession
from agentkit.memory._locks import sha256_bytes
from agentkit.memory._store import item_rel_path
from tests.memory._compactor_mcp_client import CompactorMcpClient
from tests.memory._support import append_nocommit, compact, host_config, make_src, put


def _make_cfg(
    tmp_path: Path,
    *,
    synced: Path,
    local: Path,
    repo_root: Path,
) -> HostConfig:
    return host_config(
        tmp_path / "state",
        synced=synced,
        local=local,
        sources=SourcesConfig(repo_root=repo_root),
        compactor={
            "buffer_high": 1,
            "patrol_interval_hours": 4.0,
            "min_gap_minutes": 0.0,
        },
    )


def _make_local_session(
    tmp_path: Path,
    *,
    synced: Path,
    local: Path,
    state: Path,
    code: Path,
    seed_synced: bool = False,
) -> CompactorToolSession:
    snap = load_pool_snapshot(local, Pool.LOCAL, synced_root=synced, state_dir=state)
    return CompactorToolSession(
        CompactorToolContext(
            pool=Pool.LOCAL.value,
            pool_root=str(local),
            synced_root=str(synced),
            state_dir=str(state),
            host_tag="a1",
            transcript_roots=[],
            repo_root=str(code),
            receipt_log=str(tmp_path / "receipts.jsonl"),
            telemetry_log=str(tmp_path / "telemetry.jsonl"),
            drawer_soft_min=10,
            drawer_soft_max=100,
            now_epoch=1_700_000_000.0,
            commit_message="test",
            initial_seen_revs={
                rel: sha
                for rel, raw in snap.before_files.items()
                if (sha := sha256_bytes(raw)) is not None
            },
            initial_seen_synced_revs=(
                {
                    item_rel_path(iid): item.revision.sha256
                    for iid, item in snap.synced_items.items()
                }
                if seed_synced
                else {}
            ),
        )
    )


def _resolve_op(id_a: str, id_b: str, action: str) -> dict[str, str]:
    return {"op": "resolve_conflict", "id_a": id_a, "id_b": id_b, "action": action}


def test_cross_pool_wake_seeds_synced_revs_and_guards_concurrent_updates(
    tmp_path: Path,
) -> None:
    synced, local, code = tmp_path / "synced", tmp_path / "local", tmp_path / "code"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    cfg = _make_cfg(tmp_path, synced=synced, local=local, repo_root=code)
    state = cfg.paths.state_dir

    src_s1 = make_src(code, "s1.txt", "Synced rule v1\n")
    src_s2 = make_src(code, "s2.txt", "Synced rule v2\n")
    src_l1 = make_src(code, "l1.txt", "Local rule\n")

    s_1, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="k",
        summary="Synced v1",
        sources=(src_s1,),
        body="Old synced rule.",
    )
    l_1, _ = append_nocommit(
        local,
        Pool.LOCAL,
        state_dir=state,
        keywords="k",
        summary="Local rule",
        sources=(src_l1,),
        body="Local rule.",
        revises=(s_1,),
        synced_root=synced,
    )

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            assert not mcp.call("verify_source", {"ids": [l_1, s_1]}).is_error
            put(
                Pool.SYNCED,
                synced,
                state,
                FileOp(
                    rel_path=f"v3/items/{s_1}.md",
                    content=format_item(
                        s_1,
                        "k",
                        "Synced v2",
                        (src_s2,),
                        "Updated synced rule.",
                        as_of="2026-12-26",
                    ).encode("utf-8"),
                ),
            )
            blocked = mcp.call(
                "apply_operations", {"operations": [_resolve_op(l_1, s_1, "keep_b")]}
            )
            assert blocked.is_error and "synced CAS mismatch" in blocked.text
            assert not mcp.call("read_item", {"id": s_1}).is_error
            assert not mcp.call("verify_source", {"ids": [s_1]}).is_error
            retry = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        _resolve_op(l_1, s_1, "dismiss"),
                        {"op": "file", "id": l_1, "channels": ["global"]},
                    ]
                },
            )
            assert not retry.is_error, retry.text
        return OrganizerResult(reply="Recovered after synced update.")

    out = compact(
        synced,
        local,
        pool=Pool.LOCAL,
        config=cfg,
        runner_override={"fake": _runner},
        enforce_min_gap=False,
        auto_commit=False,
        repo_root=code,
    )
    assert out.status == "applied"
    assert (local / "v3" / "items" / f"{l_1}.md").exists()
    assert load_routing(synced, local, state_dir=state).conflicts == ()


def test_cross_pool_verify_source_cas_winner_protection_and_redirects(
    tmp_path: Path,
) -> None:
    synced, local = tmp_path / "synced", tmp_path / "local"
    state, code = tmp_path / "state", tmp_path / "code"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)

    src_s1 = make_src(code, "s1.txt", "Synced v1\n")
    src_s2 = make_src(code, "s2.txt", "Synced v2\n")
    src_l = make_src(code, "l.txt", "Local fact\n")

    s_1, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="k",
        summary="Synced v1",
        sources=(src_s1,),
        body="Synced v1 body.",
    )
    l_1, _ = append_nocommit(
        local,
        Pool.LOCAL,
        state_dir=state,
        keywords="k",
        summary="Local 1",
        sources=(src_l,),
        body="Local 1 body.",
        revises=(s_1,),
        synced_root=synced,
    )

    sess_mod = _make_local_session(
        tmp_path / "m", synced=synced, local=local, state=state, code=code
    )
    assert not sess_mod.verify_source({"ids": [l_1, s_1]}).is_error
    assert item_rel_path(s_1) in sess_mod.seen_synced_revs
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(
            rel_path=f"v3/items/{s_1}.md",
            content=format_item(
                s_1,
                "k",
                "Synced v2",
                (src_s2,),
                "Synced v2 body.",
                as_of="2026-12-26",
            ).encode("utf-8"),
        ),
    )
    stale_dismiss = sess_mod.apply_operations(
        {
            "operations": [
                {"op": "update_item", "id": l_1, "body": "Edited local body."},
                _resolve_op(l_1, s_1, "dismiss"),
            ]
        }
    )
    assert stale_dismiss.is_error and "synced CAS mismatch" in stale_dismiss.text
    assert len(load_routing(synced, local, state_dir=state).conflicts) == 1

    sess_del = _make_local_session(
        tmp_path / "d", synced=synced, local=local, state=state, code=code
    )
    assert not sess_del.read_item({"id": s_1}).is_error
    assert not sess_del.verify_source({"ids": [l_1, s_1]}).is_error
    put(Pool.SYNCED, synced, state, FileOp(rel_path=f"v3/items/{s_1}.md", content=None))

    bad_keep = sess_del.apply_operations(
        {"operations": [_resolve_op(l_1, s_1, "keep_b")]}
    )
    assert bad_keep.is_error and "missing" in bad_keep.text
    assert (local / "v3" / "items" / f"{l_1}.md").exists()

    bad_dismiss = sess_del.apply_operations(
        {"operations": [_resolve_op(l_1, s_1, "dismiss")]}
    )
    assert bad_dismiss.is_error and "synced CAS mismatch" in bad_dismiss.text

    assert not sess_del.read_item({"id": s_1}).is_error
    assert item_rel_path(s_1) not in sess_del.seen_synced_revs
    still_bad_keep = sess_del.apply_operations(
        {"operations": [_resolve_op(l_1, s_1, "keep_b")]}
    )
    assert still_bad_keep.is_error and "missing" in still_bad_keep.text
    ok_dismiss = sess_del.apply_operations(
        {"operations": [_resolve_op(l_1, s_1, "dismiss")]}
    )
    assert not ok_dismiss.is_error, ok_dismiss.text
    assert (local / "v3" / "items" / f"{l_1}.md").exists()

    s_old, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="k2",
        summary="Synced old",
        sources=(src_s1,),
        body="Old synced.",
    )
    l_2, _ = append_nocommit(
        local,
        Pool.LOCAL,
        state_dir=state,
        keywords="k2",
        summary="Local 2",
        sources=(src_l,),
        body="Local 2.",
        revises=(s_old,),
        synced_root=synced,
    )
    s_new, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="k2",
        summary="Synced new",
        sources=(src_s2,),
        body="New synced v1.",
    )
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(rel_path=f"v3/items/{s_old}.md", content=None),
        FileOp(
            rel_path="v3/redirects.tsv",
            content=format_redirects(
                [RedirectEntry(old_id=s_old, new_ids=(s_new,), date="2026-12-26")]
            ).encode("utf-8"),
        ),
    )

    sess_redir = _make_local_session(
        tmp_path / "r",
        synced=synced,
        local=local,
        state=state,
        code=code,
        seed_synced=True,
    )
    s_new_rev1 = sess_redir.seen_synced_revs[item_rel_path(s_new)]
    assert s_new_rev1 is not None
    assert not sess_redir.verify_source({"ids": [l_2, s_new]}).is_error

    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(
            rel_path=f"v3/items/{s_new}.md",
            content=format_item(
                s_new,
                "k2",
                "Synced new v2",
                (src_s1,),
                "New synced v2.",
                as_of="2026-12-26",
            ).encode("utf-8"),
        ),
    )
    assert not sess_redir.verify_source({"ids": [s_old]}).is_error
    assert not sess_redir.read_item({"id": s_old}).is_error
    assert sess_redir.seen_synced_revs[item_rel_path(s_new)] == s_new_rev1

    stale_redir = sess_redir.apply_operations(
        {"operations": [_resolve_op(l_2, s_old, "keep_b")]}
    )
    assert stale_redir.is_error and "synced CAS mismatch" in stale_redir.text
    assert (local / "v3" / "items" / f"{l_2}.md").exists()


def test_h7_rejects_stale_synced_receipt_when_live_synced_card_changed(
    tmp_path: Path,
) -> None:
    synced, local = tmp_path / "synced", tmp_path / "local"
    state, code = tmp_path / "state", tmp_path / "code"
    receipt_log = tmp_path / "receipts.jsonl"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)

    src_s1 = make_src(code, "s1.txt", "Synced v1\n")
    src_s2 = make_src(code, "s2.txt", "Synced v2\n")
    src_l = make_src(code, "l.txt", "Local fact\n")

    s_1, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="k",
        summary="Synced v1",
        sources=(src_s1,),
        body="Old synced.",
    )
    l_1, _ = append_nocommit(
        local,
        Pool.LOCAL,
        state_dir=state,
        keywords="k",
        summary="Local",
        sources=(src_l,),
        body="Local.",
        revises=(s_1,),
        synced_root=synced,
    )
    show_source(
        synced, local, l_1, repo_root=code, receipt_log=receipt_log, state_dir=state
    )
    show_source(
        synced, local, s_1, repo_root=code, receipt_log=receipt_log, state_dir=state
    )
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(
            rel_path=f"v3/items/{s_1}.md",
            content=format_item(
                s_1,
                "k",
                "Synced v2",
                (src_s2,),
                "New synced.",
                as_of="2026-12-26",
            ).encode("utf-8"),
        ),
    )

    with pytest.raises(GateError, match="H7 conflict gate blocked"):
        put(
            Pool.LOCAL,
            local,
            state,
            FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),
            synced_root=synced,
            receipt_log=receipt_log,
        )

    show_source(
        synced, local, s_1, repo_root=code, receipt_log=receipt_log, state_dir=state
    )
    ok = put(
        Pool.LOCAL,
        local,
        state,
        FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),
        synced_root=synced,
        receipt_log=receipt_log,
    )
    assert ok.status == "applied"


def test_local_only_session_can_dismiss_cross_pool_conflict_with_snapshot_receipts(
    tmp_path: Path,
) -> None:
    synced, local = tmp_path / "synced", tmp_path / "local"
    state, code = tmp_path / "state", tmp_path / "code"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)

    src_s = make_src(code, "s.txt", "Synced fact\n")
    src_l = make_src(code, "l.txt", "Local fact\n")
    s_1, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="k",
        summary="Synced",
        sources=(src_s,),
        body="Synced.",
    )
    l_1, _ = append_nocommit(
        local,
        Pool.LOCAL,
        state_dir=state,
        keywords="k",
        summary="Local",
        sources=(src_l,),
        body="Local.",
        revises=(s_1,),
        synced_root=synced,
    )

    snap = load_pool_snapshot(local, Pool.LOCAL, synced_root=None, state_dir=state)
    sess = CompactorToolSession(
        CompactorToolContext(
            pool=Pool.LOCAL.value,
            pool_root=str(local),
            synced_root=None,
            state_dir=str(state),
            host_tag="a1",
            transcript_roots=[],
            repo_root=str(code),
            receipt_log=str(tmp_path / "receipts.jsonl"),
            telemetry_log=str(tmp_path / "telemetry.jsonl"),
            drawer_soft_min=10,
            drawer_soft_max=100,
            now_epoch=1_700_000_000.0,
            commit_message="test",
            initial_seen_revs={
                rel: sha
                for rel, raw in snap.before_files.items()
                if (sha := sha256_bytes(raw)) is not None
            },
        )
    )
    assert not sess.verify_source({"ids": [l_1, s_1]}).is_error
    res = sess.apply_operations({"operations": [_resolve_op(l_1, s_1, "dismiss")]})
    assert not res.is_error, res.text
    assert load_routing(None, local, state_dir=state).conflicts == ()
