"""Regression tests for PR #20 agentic compactor invariants (I01, I04, I05, I06, I07, I08)."""

from __future__ import annotations

import json
import os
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

    monkeypatch.setattr("agentkit.memory._compactor_wake.publish", _boom_publish)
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


def test_i06_later_buffer_page_reloads_fresh_snapshot_and_handles_conflict_resolution(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    repo = tmp_path / "repo"
    repo.mkdir()
    line1, line2 = "Old rule line", "New rule line"
    (repo / "r.md").write_text(f"{line1}\n{line2}\n", encoding="utf-8")
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_cfg(tmp_path, synced=synced, repo_root=repo)
    c1, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="conflict-a",
        summary="Conflicting card 1",
        sources=(mint_repo_source("r.md", 1, 1, line1),),
        body="Conflict card 1. " + ("payload_c1 " * 40),
        auto_commit=False,
    )
    c2, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="conflict-b",
        summary="Conflicting card 2",
        sources=(mint_repo_source("r.md", 2, 2, line2),),
        body="Conflict card 2. " + ("payload_c2 " * 40),
        revises=(c1,),
        auto_commit=False,
    )
    extra_id, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="buf-extra",
        summary="Later page card",
        sources=("repo:b2.md#L1#sha:000000000002",),
        body="Original body extra. " + ("payload_extra " * 55),
        auto_commit=False,
    )
    all_ids = [c1, c2, extra_id]
    page_idx = 0
    saw_fresh_body = False

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        nonlocal page_idx, saw_fresh_body
        cur_page = page_idx
        page_idx += 1
        visible = [b for b in all_ids if f"### {b} " in req.prompt]
        with CompactorMcpClient(req.mcp_server) as mcp:
            if cur_page == 0:
                (synced / "v3" / "items" / f"{extra_id}.md").write_text(
                    format_item(
                        extra_id,
                        "concurrent",
                        "Updated between pages",
                        ("repo:b2.md#L1#sha:000000000002",),
                        "Fresh concurrent body between pages.",
                    ),
                    encoding="utf-8",
                )
                v_res = mcp.call("verify_source", {"ids": [c1, c2]})
                assert not v_res.is_error
                ops = [
                    {
                        "op": "resolve_conflict",
                        "id_a": c1,
                        "id_b": c2,
                        "action": "keep_b",
                    },
                    {"op": "file", "id": c2, "channels": ["global"]},
                ]
                res = mcp.call("apply_operations", {"operations": ops})
                assert not res.is_error, res.text
                return OrganizerResult(reply="Resolved page-0 conflict and filed c2.")

            assert extra_id in visible
            saw_fresh_body = "Fresh concurrent body between pages." in req.prompt
            c_path = synced / "v3" / "conflicts.json"
            c_path.write_text(
                c_path.read_text(encoding="utf-8") + "\n", encoding="utf-8"
            )
            stale = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {"op": "record_conflict", "id_a": extra_id, "id_b": c2}
                    ]
                },
            )
            assert stale.is_error and "conflicts.json" in stale.text
            refreshed = mcp.call("read_item", {"id": extra_id})
            assert not refreshed.is_error
            retry = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {"op": "file", "id": extra_id, "channels": ["global"]}
                    ]
                },
            )
            assert not retry.is_error, retry.text
            return OrganizerResult(reply="Filed page-1 card after conflict CAS retry.")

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
        max_input_tokens=3600,
    )
    assert out.status == "applied", f"{out.error_kind}: {out.error_message}"
    assert page_idx >= 2 and saw_fresh_body
    rt = load_routing(synced, None, state_dir=cfg.paths.state_dir)
    assert rt.buffer_ids == () and rt.conflicts == ()
    assert {c2, extra_id} <= set(rt.channels["global"].synced_members)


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


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_a_store_error_after_a_good_apply_fails_the_run(tmp_path: Path) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_cfg(tmp_path, synced=synced)
    journals = cfg.paths.state_dir / "tx"

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            replies = []
            for slug, mode in (("alpha", 0o700), ("beta", 0o500)):
                journals.mkdir(parents=True, exist_ok=True)
                journals.chmod(mode)
                op = {"op": "create_channel", "slug": slug, "label": slug}
                replies.append(mcp.call("apply_operations", {"operations": [op]}))
            journals.chmod(0o700)
        assert [reply.is_error for reply in replies] == [False, True], replies
        return OrganizerResult(reply="Done.")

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
    assert (out.status, out.error_kind) == ("runner_failed", "store_error")
    assert "Permission denied" in out.error_message
    channels = load_routing(synced, None, state_dir=cfg.paths.state_dir).channels
    assert "alpha" in channels and "beta" not in channels
    assert channels["global"].checked_synced == "1970-01-01"
