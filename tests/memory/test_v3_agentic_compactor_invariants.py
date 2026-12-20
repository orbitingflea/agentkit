"""Regression tests for PR #20 agentic compactor invariants (I01, I04, I05, I06, I07, I08)."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType

import pytest

from agentkit.memory import (
    CompactorConfig,
    ExtractorConfig,
    GateError,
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
    mint_repo_source,
    run_compactor,
)
from tests.memory._compactor_mcp_client import CompactorMcpClient, noop_compactor_runner


def _make_cfg(
    tmp_path: Path,
    *,
    synced: Path,
    repo_root: Path | None = None,
) -> HostConfig:
    seat = SeatProfile(name="compactor", runner="fake", model="m", effort="high")
    return HostConfig(
        host=HostIdentity(id="test-host", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced),
            state_dir=tmp_path / "state",
            sources=SourcesConfig(repo_root=repo_root),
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


def test_i01_unapplied_json_operations_in_reply_fail_loudly(tmp_path: Path) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_cfg(tmp_path, synced=synced)
    iid, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="k1",
        summary="Fact",
        sources=("repo:a.md#L1#sha:0123456789ab",),
        body="Body.",
        auto_commit=False,
    )

    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={
            "fake": lambda _: OrganizerResult(
                reply=json.dumps(
                    {"operations": [{"op": "file", "id": iid, "channels": ["global"]}]}
                )
            )
        },
        enforce_min_gap=False,
        auto_commit=False,
    )
    assert out.status == "runner_failed"
    assert out.error_kind == "protocol_error"
    assert (
        load_routing(synced, None, state_dir=cfg.paths.state_dir)
        .channels["global"]
        .checked_synced
        == "1970-01-01"
    )


def test_i04_mark_channel_checked_gate_error_returns_failure_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_cfg(tmp_path, synced=synced)

    def _boom_publish(_req: object) -> object:
        raise GateError("simulated delta lint gate failure")

    monkeypatch.setattr("agentkit.memory._compactor_exec.publish", _boom_publish)
    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": noop_compactor_runner},
        enforce_min_gap=False,
        auto_commit=False,
    )
    assert out.status == "runner_failed"
    assert out.error_kind == "gate_error"
    assert "simulated delta lint gate failure" in out.error_message


def test_i05_channel_cas_detects_concurrent_membership_change(tmp_path: Path) -> None:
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
            "alpha", "Alpha", "matched", "2026-12-01", (i1,), pool=Pool.SYNCED
        ),
        encoding="utf-8",
    )

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            ch = mcp.call("read_channel", {"slug": "alpha"})
            assert not ch.is_error
            (synced / "v3" / "channels" / "alpha.md").write_text(
                format_channel(
                    "alpha",
                    "Alpha",
                    "matched",
                    "2026-12-01",
                    (i1, i2),
                    pool=Pool.SYNCED,
                ),
                encoding="utf-8",
            )
            stale = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "update_channel",
                            "slug": "alpha",
                            "label": "Alpha renamed",
                            "members": [i1],
                        }
                    ]
                },
            )
            assert stale.is_error and "read_channel" in stale.text
            fresh = mcp.call("read_channel", {"slug": "alpha"})
            assert not fresh.is_error and fresh.data is not None
            assert {it["id"] for it in fresh.data["items"]} == {i1, i2}
            ok = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "update_channel",
                            "slug": "alpha",
                            "label": "Alpha renamed",
                            "members": [i1, i2],
                        }
                    ]
                },
            )
            assert not ok.is_error, ok.text
        return OrganizerResult(reply="Preserved concurrent channel member.")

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
    assert out.status == "applied"
    assert set(
        load_routing(synced, None, state_dir=cfg.paths.state_dir)
        .channels["alpha"]
        .synced_members
    ) == {i1, i2}


def test_i06_later_buffer_page_keeps_original_snapshot_revs_for_cas(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_cfg(tmp_path, synced=synced)
    buf_ids: list[str] = []
    for idx in range(3):
        bid, _ = append_item(
            synced,
            Pool.SYNCED,
            state_dir=cfg.paths.state_dir,
            host_tag="a1",
            keywords=f"buf-{idx}",
            summary=f"Buffered card {idx}",
            sources=(f"repo:b{idx}.md#L1#sha:{idx:012d}",),
            body=f"Original body {idx}. " + (f"payload_{idx} " * 55),
            auto_commit=False,
        )
        buf_ids.append(bid)

    page_idx = 0
    edited_target: list[str] = []

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        nonlocal page_idx
        cur_page = page_idx
        page_idx += 1
        visible = [b for b in buf_ids if f"### {b} " in req.prompt]
        with CompactorMcpClient(req.mcp_server) as mcp:
            if cur_page == 0:
                later = [b for b in buf_ids if b not in visible]
                assert later
                target = later[0]
                edited_target.append(target)
                (synced / "v3" / "items" / f"{target}.md").write_text(
                    format_item(
                        target,
                        "concurrent",
                        "Updated between pages",
                        ("repo:b.md#L1#sha:999999999999",),
                        "Fresh concurrent body between pages.",
                    ),
                    encoding="utf-8",
                )
                res = mcp.call(
                    "apply_operations",
                    {
                        "operations": [
                            {"op": "file", "id": b, "channels": ["global"]}
                            for b in visible
                        ]
                    },
                )
                assert not res.is_error, res.text
                return OrganizerResult(reply="Filed page 0.")

            target = edited_target[0]
            assert target in visible
            stale = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "update_item",
                            "id": target,
                            "body": "Stale overwrite from page 0 text.",
                        }
                    ]
                },
            )
            assert stale.is_error and "read_item" in stale.text
            return OrganizerResult(reply="Hit CAS conflict on edited page-1 card.")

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
        max_input_tokens=3400,
    )
    assert out.status == "runner_failed" and out.error_kind == "conflict"
    assert (
        "Fresh concurrent body between pages."
        in load_item(
            synced / "v3" / "items" / f"{edited_target[0]}.md", pool=Pool.SYNCED
        ).body
    )


def test_i07_verify_source_rejects_direct_source_locators(tmp_path: Path) -> None:
    synced = tmp_path / "synced"
    repo = tmp_path / "repo"
    repo.mkdir()
    secret_line = "Unrelated repo file content"
    (repo / "secret.md").write_text(secret_line + "\n", encoding="utf-8")
    locator = mint_repo_source("secret.md", 1, 1, secret_line)
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_cfg(tmp_path, synced=synced, repo_root=repo)

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call("verify_source", {"ids": [locator]})
            assert secret_line not in res.text
            assert "unverified" in res.text.lower() or "invalid" in res.text.lower()
            done = mcp.call("apply_operations", {"operations": []})
            assert not done.is_error
        return OrganizerResult(reply="Checked locator rejection.")

    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": _runner},
        enforce_min_gap=False,
        auto_commit=False,
    )
    assert out.unverified_conflicts == 1


def test_i08_later_unrecovered_apply_error_fails_slice_even_after_earlier_apply(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_cfg(tmp_path, synced=synced)
    iid, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="k1",
        summary="Fact",
        sources=("repo:a.md#L1#sha:0123456789ab",),
        body="Body.",
        auto_commit=False,
    )
    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel(
            "global", "Global", "always", "1970-01-01", (iid,), pool=Pool.SYNCED
        ),
        encoding="utf-8",
    )

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            ok = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {"op": "update_item", "id": iid, "body": "Updated body."}
                    ]
                },
            )
            assert not ok.is_error, ok.text
            bad = mcp.call("apply_operations", {"operations": [{"op": "unknown_op"}]})
            assert bad.is_error
        return OrganizerResult(reply="Stopped after second apply failed.")

    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": _runner},
        enforce_min_gap=False,
        auto_commit=False,
    )
    assert out.status == "runner_failed"
    assert out.error_kind == "validation_error"
    assert (
        load_routing(synced, None, state_dir=cfg.paths.state_dir)
        .channels["global"]
        .checked_synced
        == "1970-01-01"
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


@pytest.mark.parametrize(
    "reply",
    [
        "I could not inspect this channel. The memory tools are unavailable.",
        json.dumps({"discard_ids": ["s-03k9ma10001"]}),
    ],
)
def test_toolless_or_legacy_reply_fails_without_advancing_checked(
    tmp_path: Path, reply: str
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_cfg(tmp_path, synced=synced)
    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": lambda _: OrganizerResult(reply=reply)},
        enforce_min_gap=False,
        auto_commit=False,
    )
    assert out.status == "runner_failed"
    assert out.error_kind == "protocol_error"
    assert (
        load_routing(synced, None, state_dir=cfg.paths.state_dir)
        .channels["global"]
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
