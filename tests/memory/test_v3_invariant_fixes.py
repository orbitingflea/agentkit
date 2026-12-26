"""Regression tests for memory publish CAS, H7 receipts, replay, and sync invariants."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from agentkit.memory import (
    ConflictRecord,
    FileOp,
    GateError,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    RedirectEntry,
    SourcesConfig,
    append_item,
    format_channel,
    format_conflicts_json,
    format_item,
    format_redirects,
    init_v3_pool,
    lint_store,
    load_routing,
    merge_v3_snapshots,
    parse_conflicts_json,
    read_item,
    replay_session,
    sync_synced_pool,
)
from agentkit.memory._compactor_context import load_pool_snapshot
from agentkit.memory._compactor_tool_state import CompactorToolContext
from agentkit.memory._compactor_tools import CompactorToolSession
from agentkit.memory._locks import sha256_bytes
from agentkit.memory._session_state import _load_session_state, _session_path
from tests.memory._compactor_mcp_client import CompactorMcpClient
from tests.memory._support import (
    SMALL_DRAWERS,
    append_a1,
    append_nocommit,
    compact,
    git,
    host_config,
    init_pair,
    local_id,
    make_src,
    put,
    synced_id,
    write_item,
)
from tests.memory.test_helper_plugin import (
    _delivered_ids,
    _handle_root,
    _large_batch,
    _read_selector_log,
    _resumed_posts,
    requests,
)


def _setup_cross_pool_conflict(
    tmp_path: Path,
) -> tuple[Path, Path, Path, Path, str, str, str]:
    synced, local, state, code = (
        tmp_path / "synced",
        tmp_path / "local",
        tmp_path / "state",
        tmp_path / "code",
    )
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    src_s = make_src(code, "s_v1.txt", "Synced v1 evidence\n")
    src_l = make_src(code, "l1.txt", "Local evidence\n")
    s_1, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="k",
        summary="s1 v1",
        sources=[src_s],
        body="Synced rule v1.",
    )
    l_1, _ = append_nocommit(
        local,
        Pool.LOCAL,
        state_dir=state,
        keywords="k",
        summary="l1",
        sources=[src_l],
        body="Local rule.",
        revises=[s_1],
        synced_root=synced,
    )
    return synced, local, state, code, s_1, l_1, src_l


def _make_local_tool_session(
    *,
    local: Path,
    synced: Path,
    state: Path,
    code: Path,
    receipt_log: Path,
    telemetry_log: Path,
) -> CompactorToolSession:
    snap = load_pool_snapshot(local, Pool.LOCAL, synced_root=synced, state_dir=state)
    ctx = CompactorToolContext(
        pool=Pool.LOCAL.value,
        pool_root=str(local),
        synced_root=str(synced),
        state_dir=str(state),
        host_tag="a1",
        transcript_roots=[],
        repo_root=str(code),
        receipt_log=str(receipt_log),
        telemetry_log=str(telemetry_log),
        drawer_soft_min=10,
        drawer_soft_max=100,
        now_epoch=1700000000.0,
        commit_message="test",
        initial_seen_revs={
            rel: sha
            for rel, raw in snap.before_files.items()
            if (sha := sha256_bytes(raw)) is not None
        },
    )
    return CompactorToolSession(ctx)


def _resolve_op(id_a: str, id_b: str, action: str) -> dict[str, str]:
    return {"op": "resolve_conflict", "id_a": id_a, "id_b": id_b, "action": action}


def test_cross_pool_resolve_conflict_blocks_concurrent_synced_update_and_stale_receipt(
    tmp_path: Path,
) -> None:
    synced, local, state, code, s_1, l_1, src_l = _setup_cross_pool_conflict(tmp_path)
    src_s_v2 = make_src(code, "s_v2.txt", "Synced v2 updated evidence\n")
    rlog = tmp_path / "receipts.jsonl"
    sess = _make_local_tool_session(
        local=local,
        synced=synced,
        state=state,
        code=code,
        receipt_log=rlog,
        telemetry_log=tmp_path / "telemetry.jsonl",
    )
    assert not sess.verify_source({"ids": [l_1, s_1]}).is_error

    s1_v2 = format_item(
        s_1, "k", "s1 v2", [src_s_v2], "Synced rule v2.", as_of="2026-12-26"
    ).encode("utf-8")
    put(Pool.SYNCED, synced, state, FileOp(f"v3/items/{s_1}.md", s1_v2))

    dismiss_reply = sess.apply_operations(
        {
            "operations": [
                {
                    "op": "update_item",
                    "id": l_1,
                    "body": "Updated local body.",
                    "sources": [src_l],
                },
                _resolve_op(l_1, s_1, "dismiss"),
            ]
        }
    )
    assert dismiss_reply.is_error and "synced CAS mismatch" in dismiss_reply.text

    keep_reply = sess.apply_operations(
        {"operations": [_resolve_op(l_1, s_1, "keep_b")]}
    )
    assert keep_reply.is_error and "synced CAS mismatch" in keep_reply.text
    assert (local / "v3" / "items" / f"{l_1}.md").exists()
    assert len(load_routing(synced, local, state_dir=state).conflicts) == 1

    with pytest.raises(GateError, match="H7 conflict gate blocked"):
        put(
            Pool.LOCAL,
            local,
            state,
            FileOp("v3/conflicts.json", b"[]\n"),
            synced_root=synced,
            receipt_log=rlog,
        )

    assert not sess.read_item({"id": s_1}).is_error
    assert not sess.verify_source({"ids": [s_1]}).is_error
    ok_reply = sess.apply_operations({"operations": [_resolve_op(l_1, s_1, "dismiss")]})
    assert not ok_reply.is_error, ok_reply.text
    assert load_routing(synced, local, state_dir=state).conflicts == ()


def test_cross_pool_resolve_conflict_blocks_concurrent_synced_deletion(
    tmp_path: Path,
) -> None:
    synced, local, state, code, s_1, l_1, _ = _setup_cross_pool_conflict(tmp_path)
    sess = _make_local_tool_session(
        local=local,
        synced=synced,
        state=state,
        code=code,
        receipt_log=tmp_path / "receipts.jsonl",
        telemetry_log=tmp_path / "telemetry.jsonl",
    )
    assert not sess.read_item({"id": s_1}).is_error
    assert not sess.verify_source({"ids": [l_1, s_1]}).is_error

    put(Pool.SYNCED, synced, state, FileOp(f"v3/items/{s_1}.md", None))

    keep_reply = sess.apply_operations(
        {"operations": [_resolve_op(l_1, s_1, "keep_b")]}
    )
    assert keep_reply.is_error
    assert (local / "v3" / "items" / f"{l_1}.md").exists()

    dismiss_stale = sess.apply_operations(
        {"operations": [_resolve_op(l_1, s_1, "dismiss")]}
    )
    assert dismiss_stale.is_error and "synced CAS mismatch" in dismiss_stale.text

    reread = sess.read_item({"id": s_1})
    assert not reread.is_error and "orphaned_synced_partner" in reread.text

    keep_orphan = sess.apply_operations(
        {"operations": [_resolve_op(l_1, s_1, "keep_b")]}
    )
    assert keep_orphan.is_error
    assert (local / "v3" / "items" / f"{l_1}.md").exists()

    dismiss_ok = sess.apply_operations(
        {"operations": [_resolve_op(l_1, s_1, "dismiss")]}
    )
    assert not dismiss_ok.is_error, dismiss_ok.text
    assert (local / "v3" / "items" / f"{l_1}.md").exists()
    assert load_routing(synced, local, state_dir=state).conflicts == ()


def test_read_item_refreshes_deleted_redirect_target_synced_rev(
    tmp_path: Path,
) -> None:
    synced, local, state, code, s_1, l_1, _ = _setup_cross_pool_conflict(tmp_path)
    src_s2 = make_src(code, "s2.txt", "Synced redirect target\n")
    s_2, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="k",
        summary="s2",
        sources=[src_s2],
        body="Synced target.",
    )
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(f"v3/items/{s_1}.md", None),
        FileOp(
            "v3/redirects.tsv",
            format_redirects([RedirectEntry(s_1, (s_2,), "2026-12-26")]).encode(
                "utf-8"
            ),
        ),
    )

    sess = _make_local_tool_session(
        local=local,
        synced=synced,
        state=state,
        code=code,
        receipt_log=tmp_path / "receipts.jsonl",
        telemetry_log=tmp_path / "telemetry.jsonl",
    )
    assert not sess.read_item({"id": s_2}).is_error
    assert not sess.verify_source({"ids": [l_1, s_2]}).is_error

    put(Pool.SYNCED, synced, state, FileOp(f"v3/items/{s_2}.md", None))
    stale = sess.apply_operations({"operations": [_resolve_op(l_1, s_1, "dismiss")]})
    assert stale.is_error and "synced CAS mismatch" in stale.text

    reread = sess.read_item({"id": s_1})
    assert not reread.is_error and "orphaned_synced_partner" in reread.text
    ok = sess.apply_operations({"operations": [_resolve_op(l_1, s_1, "dismiss")]})
    assert not ok.is_error, ok.text
    assert load_routing(synced, local, state_dir=state).conflicts == ()


def test_compactor_wake_seeds_initial_seen_synced_revs(tmp_path: Path) -> None:
    synced, local, state, code, s_1, l_1, _ = _setup_cross_pool_conflict(tmp_path)
    src_s2 = make_src(code, "s2.txt", "Synced v2\n")
    (local / "v3" / "channels" / "global.md").write_text(
        format_channel(
            "global", "Global.", "always", "2026-12-20", [l_1], pool=Pool.LOCAL
        ),
        encoding="utf-8",
    )
    cfg = host_config(
        state,
        synced=synced,
        local=local,
        sources=SourcesConfig(repo_root=code),
        compactor={**SMALL_DRAWERS, "buffer_high": 1, "min_gap_minutes": 0.0},
    )

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        s1_v2 = format_item(
            s_1, "k", "s1 v2", [src_s2], "Synced v2.", as_of="2026-12-26"
        ).encode("utf-8")
        put(Pool.SYNCED, synced, state, FileOp(f"v3/items/{s_1}.md", s1_v2))
        with CompactorMcpClient(req.mcp_server) as mcp:
            assert not mcp.call("verify_source", {"ids": [l_1, s_1]}).is_error
            blocked = mcp.call(
                "apply_operations", {"operations": [_resolve_op(l_1, s_1, "dismiss")]}
            )
            assert blocked.is_error and "synced CAS mismatch" in blocked.text
        return OrganizerResult(
            reply="Caught synced change via initial_seen_synced_revs."
        )

    out = compact(
        synced,
        local,
        pool=Pool.LOCAL,
        config=cfg,
        mode="patrol",
        channel="global",
        runner_override={"fake": _runner},
        enforce_min_gap=False,
        auto_commit=False,
        repo_root=code,
    )
    assert out.status == "runner_failed" and out.error_kind == "conflict"
    assert len(load_routing(synced, local, state_dir=state).conflicts) == 1


def test_replay_session_preserves_unavailable_pool_posts_and_state(
    tmp_path: Path,
) -> None:
    ctx, reply, ids, state = _large_batch(tmp_path, 3)
    posts = _handle_root(ctx, reply)
    assert len(posts) == 1

    synced, local = tmp_path / "synced", tmp_path / "local"
    init_v3_pool(local, Pool.LOCAL)
    l_id = local_id(1)
    write_item(local, l_id, summary="Local live card")
    read_item(synced, local, ids[0], session="sess-large", state_dir=state)
    read_item(synced, local, l_id, session="sess-large", state_dir=state)

    away = tmp_path / "synced-away"
    synced.rename(away)
    try:
        partial = replay_session(synced, local, session="sess-large", state_dir=state)
        assert [m.id for m in partial.replayed_items] == [l_id]
        assert _delivered_ids(state) == []
        saved = _load_session_state(_session_path(state, "sess-large"))
        assert ids[0] in saved.read and l_id not in saved.read
        assert saved.delivery is not None and len(saved.delivery.posts) == 1
    finally:
        away.rename(synced)

    assert len(_resumed_posts(ctx)) == 1
    restored = replay_session(synced, local, session="sess-large", state_dir=state)
    assert sorted(m.id for m in restored.replayed_items) == sorted([*ids, l_id])
    assert sorted(_delivered_ids(state)) == sorted(ids)


def test_replay_session_overflow_builds_fresh_postcompact_delivery_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, reply, ids, state = _large_batch(tmp_path, 90)
    for post in _handle_root(ctx, reply):
        post.on_delivered()

    monkeypatch.setattr("agentkit.memory._replay._MAX_HOOK_REPLY_BYTES", 12_000)
    replay_session(tmp_path / "synced", None, session="sess-large", state_dir=state)

    saved = _load_session_state(_session_path(state, "sess-large"))
    assert saved.delivery is not None and saved.delivery.posts
    assert saved.delivery.round == saved.round
    assert saved.delivery.log == {"session": "sess-large", "event": "PostCompact"}

    overflow_posts = _resumed_posts(ctx)
    for post in overflow_posts:
        post.on_delivered()
    postcompact_rows = [
        row
        for row in _read_selector_log(state)
        if row.get("event") == "PostCompact" and row.get("newly_injected")
    ]
    assert len(postcompact_rows) == len(overflow_posts)
    assert requests(ctx) == () and len(ids) == 90


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_fast_forward_sync_uses_wal_journal_on_mid_apply_failure(
    tmp_path: Path,
) -> None:
    _, host_a, host_b = init_pair(tmp_path)
    state_a, state_b = tmp_path / "sa", tmp_path / "sb"
    iid, _ = append_a1(
        host_a,
        Pool.SYNCED,
        state_dir=state_a,
        keywords="kw",
        summary="Remote card",
        sources=("repo:t.md#L1#sha:111111111111",),
        body="Body.",
    )
    ch = host_a / "v3" / "channels" / "global.md"
    ch.write_text(ch.read_text(encoding="utf-8").rstrip() + f"\n{iid}\n", "utf-8")
    git(host_a, "add", "-A")
    git(host_a, "commit", "-qm", "file card")
    git(host_a, "push", "-q")

    items_b = host_b / "v3" / "items"
    items_b.mkdir(exist_ok=True)
    items_b.chmod(0o555)
    try:
        res = sync_synced_pool(host_b, state_dir=state_b)
    finally:
        items_b.chmod(0o755)
    assert res.status == "error"
    assert (state_b / "tx" / "synced.committed.json").exists()

    report = lint_store(host_b, None, state_dir=state_b)
    assert report.ok and report.items_checked == 1
    assert (items_b / f"{iid}.md").is_file()
    assert not (state_b / "tx" / "synced.committed.json").exists()

    _, pub = append_item(
        host_b,
        Pool.SYNCED,
        host_tag="b2",
        state_dir=state_b,
        keywords="k2",
        summary="Local follow-up",
        sources=("repo:t.md#L1#sha:111111111111",),
        body="Another body.",
        auto_commit=False,
    )
    assert pub.status == "applied"
    assert lint_store(host_b, None, state_dir=state_b).ok


def test_read_channel_refreshes_redirects_rev_for_cas_retry(tmp_path: Path) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    i_1, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="k1",
        summary="Card 1",
        sources=("repo:a.md#L1#sha:0123456789ab",),
        body="Body 1.",
    )
    i_2, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="k2",
        summary="Card 2",
        sources=("repo:b.md#L1#sha:abcdef012345",),
        body="Body 2.",
    )
    snap = load_pool_snapshot(synced, Pool.SYNCED, synced_root=None, state_dir=state)
    sess = CompactorToolSession(
        CompactorToolContext(
            pool=Pool.SYNCED.value,
            pool_root=str(synced),
            synced_root=None,
            state_dir=str(state),
            host_tag="a1",
            transcript_roots=[],
            repo_root=None,
            receipt_log=str(tmp_path / "receipts.jsonl"),
            telemetry_log=str(tmp_path / "telemetry.jsonl"),
            drawer_soft_min=10,
            drawer_soft_max=100,
            now_epoch=1700000000.0,
            commit_message="test",
            initial_seen_revs={
                rel: sha
                for rel, raw in snap.before_files.items()
                if (sha := sha256_bytes(raw)) is not None
            },
        )
    )

    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(
            "v3/redirects.tsv",
            format_redirects(
                [RedirectEntry(synced_id(99), (i_2,), "2026-12-26")]
            ).encode("utf-8"),
        ),
    )

    op = {"operations": [{"op": "file", "id": i_1, "channels": ["global"]}]}
    stale = sess.apply_operations(op)
    assert stale.is_error and "redirects.tsv" in stale.text

    assert not sess.read_channel({"slug": "global"}).is_error
    retried = sess.apply_operations(op)
    assert not retried.is_error, retried.text
    assert (
        i_1
        in load_routing(synced, None, state_dir=state).channels["global"].synced_members
    )


def test_merge_v3_snapshots_updates_conflict_rev_when_remote_edits_item() -> None:
    s_1, s_2 = synced_id(1), synced_id(2)
    v0 = format_item(
        s_1,
        "k",
        "v0",
        ("repo:a.md#L1#sha:0123456789ab",),
        "Version 0.",
        recorded_at="2026-12-20T00:00:00Z",
    ).encode("utf-8")
    v1 = format_item(
        s_1,
        "k",
        "v1",
        ("repo:a.md#L1#sha:0123456789ab",),
        "Version 1.",
        recorded_at="2026-12-21T00:00:00Z",
    ).encode("utf-8")
    s2_bytes = format_item(
        s_2,
        "k",
        "s2",
        ("repo:b.md#L1#sha:abcdef012345",),
        "Card 2.",
        recorded_at="2026-12-20T00:00:00Z",
    ).encode("utf-8")
    ch = format_channel("global", "Global", "always", "2026-12-20", [s_1, s_2]).encode(
        "utf-8"
    )
    base = {
        "v3/store.toml": b"version = 3\n",
        f"v3/items/{s_1}.md": v0,
        f"v3/items/{s_2}.md": s2_bytes,
        "v3/channels/global.md": ch,
    }
    ours = {
        **base,
        "v3/conflicts.json": format_conflicts_json(
            [
                ConflictRecord(
                    id_a=s_1,
                    id_b=s_2,
                    rev_a=hashlib.sha256(v0).hexdigest(),
                    rev_b=hashlib.sha256(s2_bytes).hexdigest(),
                    noted_at="2026-12-21T01:00:00Z",
                )
            ]
        ).encode("utf-8"),
    }
    theirs = {**base, f"v3/items/{s_1}.md": v1}

    merged = merge_v3_snapshots(base, ours, theirs, mint_id=lambda _used: synced_id(9))
    conflicts = parse_conflicts_json(
        merged.merged_files["v3/conflicts.json"].decode("utf-8"), pool=Pool.SYNCED
    )
    assert len(conflicts) == 1
    assert conflicts[0].rev_a == hashlib.sha256(v1).hexdigest()
    assert conflicts[0].rev_b == hashlib.sha256(s2_bytes).hexdigest()
