"""Tests for one-way legacy-conflict retirement and sync-merge verification."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from types import MappingProxyType

import pytest

from agentkit.memory import (
    CompactorConfig,
    ExtractorConfig,
    FileOp,
    GateError,
    HostConfig,
    HostIdentity,
    HostPaths,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    PublishRequest,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    WriteLintConfig,
    append_item,
    format_channel,
    format_item,
    init_v3_pool,
    lint_store,
    load_routing,
    mint_repo_source,
    publish,
    run_compactor,
    show_source,
)
from agentkit.memory._source import load_receipts
from tests.memory._compactor_mcp_client import CompactorMcpClient


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "test"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "t@test"], check=True
    )


def _make_config(tmp_path: Path, *, synced: Path, repo_root: Path) -> HostConfig:
    seat = SeatProfile(
        name="compactor", runner="fake", model="test-model", effort="high"
    )
    ext_seat = SeatProfile(
        name="extractor", runner="fake", model="ext-model", effort="low"
    )
    return HostConfig(
        host=HostIdentity(id="test-host", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced),
            state_dir=tmp_path / "state",
            sources=SourcesConfig(repo_root=repo_root),
        ),
        extractor=ExtractorConfig(profile=ext_seat),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(
            enabled=True,
            profile=seat,
            drawer_soft_min=2,
            drawer_soft_max=5,
            buffer_high=2,
            buffer_batch_size=10,
            patrol_interval_hours=4.0,
            min_gap_minutes=10.0,
        ),
        custom_runners=MappingProxyType({}),
    )


def _make_repo_src(code: Path, rel: str, text: str) -> str:
    p = code / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return mint_repo_source(rel, 1, len(text.splitlines()), text)


def test_one_way_legacy_retirement_gate_and_sync_merge_verification(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    code = tmp_path / "code"
    _init_git_repo(synced)
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_config(tmp_path, synced=synced, repo_root=code)

    src_v3 = _make_repo_src(code, "v3_rule.txt", "Verified v3 uses port 9090\n")
    id_leg, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="port, legacy",
        summary="Legacy v2 port 8080",
        sources=("legacy:session:old-v2",),
        body="Use port 8080.",
        as_of="unknown",
        allow_legacy_sources=True,
    )
    id_v3, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="port, v3",
        summary="Live v3 port 9090",
        sources=(src_v3,),
        body="Use port 9090.",
        as_of="2026-12-14",
        revises=(id_leg,),
    )
    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel("global", "Global.", "always", "2026-12-14", [id_leg, id_v3]),
        encoding="utf-8",
    )

    def _retire_v3_wrong(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            v_res = mcp.call("verify_source", {"ids": [id_leg, id_v3]})
            assert "Verified v3 uses port 9090" in v_res.text
            a_res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "resolve_conflict",
                            "id_a": id_leg,
                            "id_b": id_v3,
                            "action": "keep_a",
                        }
                    ]
                },
            )
            assert a_res.is_error and "H7 conflict gate blocked" in a_res.text
        return OrganizerResult(reply="Blocked retiring v3 card.")

    out_wrong = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": _retire_v3_wrong},
        enforce_min_gap=False,
        repo_root=code,
    )
    assert out_wrong.status == "runner_failed"
    assert out_wrong.error_kind == "gate_error"

    def _dismiss_wrong(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            v_res = mcp.call("verify_source", {"ids": [id_leg, id_v3]})
            assert "Verified v3 uses port 9090" in v_res.text
            a_res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "resolve_conflict",
                            "id_a": id_leg,
                            "id_b": id_v3,
                            "action": "dismiss",
                        }
                    ]
                },
            )
            assert a_res.is_error and "H7 conflict gate blocked" in a_res.text
        return OrganizerResult(reply="Blocked dismissing without retiring legacy.")

    out_dismiss = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": _dismiss_wrong},
        enforce_min_gap=False,
        repo_root=code,
    )
    assert out_dismiss.status == "runner_failed"
    assert out_dismiss.error_kind == "gate_error"

    def _retire_legacy_ok(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            v_res = mcp.call("verify_source", {"ids": [id_leg, id_v3]})
            assert "Verified v3 uses port 9090" in v_res.text
            assert "legacy_unverifiable" in v_res.text
            a_res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "resolve_conflict",
                            "id_a": id_leg,
                            "id_b": id_v3,
                            "action": "keep_b",
                        }
                    ]
                },
            )
            assert not a_res.is_error, a_res.text
        return OrganizerResult(reply="Retired legacy card with verified v3 receipt.")

    out_ok = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": _retire_legacy_ok},
        enforce_min_gap=False,
        repo_root=code,
    )
    assert out_ok.status == "applied"
    assert out_ok.conflicts_resolved == 1
    assert id_leg in out_ok.deleted_ids
    assert load_routing(synced, None, state_dir=cfg.paths.state_dir).conflicts == ()
    assert lint_store(synced, None, state_dir=cfg.paths.state_dir).ok

    # 4b. Single-transaction publish gate blocks stripping verified sources from survivor (I07).
    id_leg_s, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="strip",
        summary="Legacy to retire",
        sources=("legacy:session:strip-1",),
        body="Legacy claim.",
        as_of="unknown",
        allow_legacy_sources=True,
    )
    id_mix_s, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="strip",
        summary="Mixed verified survivor",
        sources=(src_v3, "legacy:session:strip-2"),
        body="Verified claim.",
        as_of="2026-12-14",
        revises=(id_leg_s,),
        allow_legacy_sources=True,
    )
    rlog_strip = tmp_path / "rlog_strip.jsonl"
    show_source(
        synced,
        None,
        id_mix_s,
        repo_root=code,
        receipt_log=rlog_strip,
        state_dir=cfg.paths.state_dir,
    )
    stripped_body = format_item(
        id_mix_s,
        "strip",
        "Mixed verified survivor",
        ("legacy:session:strip-2",),
        "Verified claim.",
        as_of="unknown",
        recorded_at="2026-12-14T00:00:00Z",
    ).encode("utf-8")
    with pytest.raises(GateError, match="H7 conflict gate blocked"):
        publish(
            PublishRequest(
                pool=Pool.SYNCED,
                pool_root=synced,
                state_dir=cfg.paths.state_dir,
                receipt_log=rlog_strip,
                ops=(
                    FileOp(rel_path=f"v3/items/{id_leg_s}.md", content=None),
                    FileOp(rel_path=f"v3/items/{id_mix_s}.md", content=stripped_body),
                    FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),
                ),
                allow_legacy_sources=True,
                auto_commit=False,
            )
        )
    # Clean up the temporary conflict before section 5.
    publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=cfg.paths.state_dir,
            receipt_log=rlog_strip,
            ops=(
                FileOp(rel_path=f"v3/items/{id_leg_s}.md", content=None),
                FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),
            ),
            allow_legacy_sources=True,
            auto_commit=False,
        )
    )

    # 5. Legacy-vs-legacy conflict remains strictly blocked (with real item revisions, I06).
    id_leg1, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="leg1",
        summary="Legacy 1",
        sources=("legacy:session:old-1",),
        body="Legacy claim 1.",
        as_of="unknown",
        allow_legacy_sources=True,
    )
    _id_leg2, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="leg2",
        summary="Legacy 2",
        sources=("legacy:session:old-2",),
        body="Legacy claim 2.",
        as_of="unknown",
        revises=(id_leg1,),
        allow_legacy_sources=True,
    )
    with pytest.raises(GateError, match="H7 conflict gate blocked"):
        publish(
            PublishRequest(
                pool=Pool.SYNCED,
                pool_root=synced,
                state_dir=cfg.paths.state_dir,
                ops=(
                    FileOp(rel_path=f"v3/items/{id_leg1}.md", content=None),
                    FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),
                ),
            )
        )


def test_damaged_receipt_lines_do_not_count(tmp_path: Path) -> None:
    good = {
        "item_id": "s-3fka0v10000",
        "item_rev": "a" * 64,
        "source_ref": "repo:a.md#L1#sha:0123456789ab",
        "excerpt_sha256": "b" * 64,
    }
    damaged = [{**good, "source_ref": "docs/x.md"}, {**good, "item_rev": 1}, {}, []]
    log = tmp_path / "receipts.jsonl"
    rows = "".join(json.dumps(row) + "\n" for row in [*damaged, good])
    log.write_text(f"\n{{\n{rows}", encoding="utf-8")
    assert [asdict(receipt) for receipt in load_receipts(log)] == [good]
