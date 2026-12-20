"""Concurrent CAS regression tests for the agentic Compactor."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

from agentkit.memory import (
    CompactorConfig,
    ExtractorConfig,
    HostConfig,
    HostIdentity,
    HostPaths,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    WriteLintConfig,
    append_item,
    format_channel,
    format_item,
    init_v3_pool,
    load_item,
    load_routing,
    run_compactor,
)
from tests.memory._compactor_mcp_client import CompactorMcpClient, noop_compactor_runner


def _make_cfg(tmp_path: Path, *, synced: Path) -> HostConfig:
    seat = SeatProfile(name="compactor", runner="fake", model="m", effort="high")
    return HostConfig(
        host=HostIdentity(id="test-host", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced),
            state_dir=tmp_path / "state",
            sources=SourcesConfig(),
        ),
        extractor=ExtractorConfig(profile=seat),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(
            enabled=True,
            profile=seat,
            buffer_high=1,
            patrol_interval_hours=4.0,
            min_gap_minutes=0.0,
        ),
        custom_runners=MappingProxyType({}),
    )


def test_concurrent_channel_addition_blocks_mark_checked_cas(tmp_path: Path) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_cfg(tmp_path, synced=synced)
    i1, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="k1",
        summary="Item 1",
        sources=("repo:a.md#L1#sha:0123456789ab",),
        body="Body 1.",
        auto_commit=False,
    )
    i2, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="k2",
        summary="Item 2",
        sources=("repo:b.md#L1#sha:abcdef012345",),
        body="Body 2.",
        auto_commit=False,
    )
    (synced / "v3" / "channels" / "alpha.md").write_text(
        format_channel(
            "alpha", "Alpha", "matched", "1970-01-01", (i1,), pool=Pool.SYNCED
        ),
        encoding="utf-8",
    )

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        assert i1 in req.prompt and i2 not in req.prompt
        (synced / "v3" / "channels" / "alpha.md").write_text(
            format_channel(
                "alpha", "Alpha", "matched", "1970-01-01", (i1, i2), pool=Pool.SYNCED
            ),
            encoding="utf-8",
        )
        return noop_compactor_runner(req)

    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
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
    gid, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="old-rule",
        summary="Stale global summary",
        sources=("repo:g.md#L1#sha:0123456789ab",),
        body="Stale global rule.",
        auto_commit=False,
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
    bid, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="buf",
        summary="Buffered card",
        sources=("repo:b.md#L1#sha:abcdef012345",),
        body="Buffered card body.",
        auto_commit=False,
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

    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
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
