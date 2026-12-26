"""Concurrent CAS regression tests for the agentic Compactor."""

from __future__ import annotations

from pathlib import Path

from agentkit.memory import (
    FileOp,
    HostConfig,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    RedirectEntry,
    format_channel,
    format_item,
    format_redirects,
    init_v3_pool,
    load_item,
    load_routing,
)
from agentkit.memory._compactor_context import load_pool_snapshot
from agentkit.memory._compactor_tool_state import CompactorToolContext
from agentkit.memory._compactor_tools import CompactorToolSession
from agentkit.memory._locks import sha256_bytes
from tests.memory._compactor_mcp_client import CompactorMcpClient, noop_compactor_runner
from tests.memory._support import (
    append_nocommit,
    compact,
    host_config,
    make_src,
    put,
    seed_alpha_pool,
)


def _make_cfg(tmp_path: Path, *, synced: Path) -> HostConfig:
    return host_config(
        tmp_path / "state",
        synced=synced,
        compactor={
            "buffer_high": 1,
            "patrol_interval_hours": 4.0,
            "min_gap_minutes": 0.0,
        },
    )


def test_concurrent_channel_addition_blocks_mark_checked_cas(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, synced=tmp_path / "synced")
    synced, i1, i2 = seed_alpha_pool(tmp_path, cfg, checked_date="1970-01-01")

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        assert i1 in req.prompt and i2 not in req.prompt
        (synced / "v3" / "channels" / "alpha.md").write_text(
            format_channel(
                "alpha", "Alpha", "matched", "1970-01-01", (i1, i2), pool=Pool.SYNCED
            ),
            encoding="utf-8",
        )
        return noop_compactor_runner(req)

    out = compact(
        synced,
        config=cfg,
        mode="patrol",
        channel="alpha",
        runner_override={"fake": _runner},
        enforce_min_gap=False,
        auto_commit=False,
    )
    assert out.status == "runner_failed"
    assert out.error_kind == "conflict"
    assert (
        load_routing(synced, None, state_dir=cfg.paths.state_dir)
        .channels["alpha"]
        .checked_synced
        == "1970-01-01"
    )


def test_concurrent_global_card_and_list_channels_edits_trigger_cas(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_cfg(tmp_path, synced=synced)
    gid, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        keywords="old-rule",
        summary="Stale global summary",
        sources=("repo:g.md#L1#sha:0123456789ab",),
        body="Stale global rule.",
    )
    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel(
            "global", "Global", "always", "2026-12-01", (gid,), pool=Pool.SYNCED
        ),
        encoding="utf-8",
    )
    (synced / "v3" / "channels" / "alpha.md").write_text(
        format_channel(
            "alpha", "Old label", "matched", "2026-12-01", (), pool=Pool.SYNCED
        ),
        encoding="utf-8",
    )
    bid, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        keywords="buf",
        summary="Buffered card",
        sources=("repo:b.md#L1#sha:abcdef012345",),
        body="Buffered card body.",
    )

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        assert gid in req.prompt and bid in req.prompt
        with CompactorMcpClient(req.mcp_server) as mcp:
            listed = mcp.call("list_channels", {})
            assert not listed.is_error
            (synced / "v3" / "items" / f"{gid}.md").write_text(
                format_item(
                    gid,
                    "durable-rule",
                    "Updated durable global rule",
                    ("repo:g.md#L1#sha:0123456789ab",),
                    "Concurrent durable global rule.",
                ),
                encoding="utf-8",
            )
            (synced / "v3" / "channels" / "alpha.md").write_text(
                format_channel(
                    "alpha",
                    "Concurrent new label",
                    "matched",
                    "2026-12-01",
                    (),
                    pool=Pool.SYNCED,
                ),
                encoding="utf-8",
            )
            del_res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {"op": "delete_item", "id": gid, "reason": "obsolete"}
                    ]
                },
            )
            assert del_res.is_error and "CAS mismatch" in del_res.text
            ren_res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "update_channel",
                            "slug": "alpha",
                            "label": "Stale overwrite label",
                        }
                    ]
                },
            )
            assert ren_res.is_error and "CAS mismatch" in ren_res.text
        return OrganizerResult(reply="Caught both concurrent CAS conflicts.")

    out = compact(
        synced,
        config=cfg,
        runner_override={"fake": _runner},
        enforce_min_gap=False,
        auto_commit=False,
    )
    assert out.status == "runner_failed" and out.error_kind == "conflict"
    assert (synced / "v3" / "items" / f"{gid}.md").exists()
    assert (
        "Concurrent durable global rule."
        in load_item(synced / "v3" / "items" / f"{gid}.md", pool=Pool.SYNCED).body
    )
    assert (
        load_routing(synced, None, state_dir=cfg.paths.state_dir)
        .channels["alpha"]
        .label
        == "Concurrent new label"
    )


def test_read_channel_refreshes_redirects_rev_for_cas_retry(tmp_path: Path) -> None:
    synced, state, code = tmp_path / "synced", tmp_path / "state", tmp_path / "code"
    init_v3_pool(synced, Pool.SYNCED)
    src = make_src(code, "a.txt", "Fact\n")
    s_old, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="k",
        summary="Old",
        sources=(src,),
        body="Old.",
    )
    s_new, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="k",
        summary="New",
        sources=(src,),
        body="New.",
    )
    s_buf, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="k",
        summary="Buffered",
        sources=(src,),
        body="Buffered.",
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

    stale = sess.apply_operations(
        {"operations": [{"op": "file", "id": s_buf, "channels": ["global"]}]}
    )
    assert stale.is_error and "v3/redirects.tsv" in stale.text

    refreshed = sess.read_channel({"slug": "__buffer__"})
    assert not refreshed.is_error

    retried = sess.apply_operations(
        {"operations": [{"op": "file", "id": s_buf, "channels": ["global"]}]}
    )
    assert not retried.is_error, retried.text
    assert (
        s_buf
        in load_routing(synced, None, state_dir=state).channels["global"].synced_members
    )
