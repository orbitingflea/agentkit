"""Tests for Compactor prompt polish, cold-start zero-read gating, and 6b orphaned partner."""

from __future__ import annotations

import datetime
import json
import subprocess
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
    load_routing,
    mint_repo_source,
    publish,
    run_compactor,
    show_source,
)
from agentkit.memory._compactor_context import (
    build_channel_context_data,
    load_pool_snapshot,
)
from agentkit.memory._compactor_scheduler import CompactorState
from agentkit.memory._conflicts import RedirectEntry, format_redirects
from agentkit.memory._prompts import COMPACTOR_OPERATING_GUIDE
from agentkit.memory._stats_signals import compute_channel_signals
from tests.memory._compactor_mcp_client import CompactorMcpClient


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "test"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "t@test"], check=True
    )


def _make_config(
    tmp_path: Path,
    *,
    synced: Path | None,
    local: Path | None,
    repo_root: Path | None = None,
) -> HostConfig:
    seat = SeatProfile(
        name="compactor", runner="fake", model="test-model", effort="high"
    )
    ext_seat = SeatProfile(
        name="extractor", runner="fake", model="ext-model", effort="low"
    )
    return HostConfig(
        host=HostIdentity(id="test-host", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced, local=local),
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


def _iso_days_ago(now_epoch: float, days_ago: int) -> str:
    dt = datetime.datetime.fromtimestamp(
        now_epoch - days_ago * 86400.0, tz=datetime.UTC
    )
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def test_compactor_operating_guide_rules_3_4_5() -> None:
    assert (
        "disabled-schedule or retired-feature tombstones" in COMPACTOR_OPERATING_GUIDE
    )
    assert "superseded old-generation architecture cards" in COMPACTOR_OPERATING_GUIDE
    assert "rejected-alternative rationale" in COMPACTOR_OPERATING_GUIDE
    assert "unrecorded contradictions" in COMPACTOR_OPERATING_GUIDE
    assert "Never decide by recency" not in COMPACTOR_OPERATING_GUIDE
    assert "with the newest `as_of`" in COMPACTOR_OPERATING_GUIDE
    assert "one best-supported card" in COMPACTOR_OPERATING_GUIDE
    assert "Never edit synced from local" in COMPACTOR_OPERATING_GUIDE
    assert "if local wins, leave the conflict open" in COMPACTOR_OPERATING_GUIDE
    assert "legacy_unverifiable" in COMPACTOR_OPERATING_GUIDE
    assert "orphaned_synced_partner" in COMPACTOR_OPERATING_GUIDE
    assert "~40-80" in COMPACTOR_OPERATING_GUIDE


def test_zero_read_signals_gated_on_telemetry_span_and_item_age(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    state = tmp_path / "state"
    state.mkdir(parents=True)
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_config(tmp_path, synced=synced, local=None)
    now = 1_797_300_000.0

    id_old_unread = "s-3fka0v10001"
    id_old_read = "s-3fka0v10002"
    id_young_unread = "s-3fka0v10003"
    for iid, days_ago in (
        (id_old_unread, 25),
        (id_old_read, 25),
        (id_young_unread, 5),
    ):
        (synced / "v3" / "items" / f"{iid}.md").write_text(
            format_item(
                iid,
                "kw",
                f"Summary {iid}",
                ("legacy:session:test",),
                f"Body for {iid}.",
                as_of="unknown",
                recorded_at=_iso_days_ago(now, days_ago),
            ),
            encoding="utf-8",
        )
    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel(
            "global",
            "Global rules.",
            "always",
            "2026-12-14",
            [id_old_unread, id_old_read, id_young_unread],
        ),
        encoding="utf-8",
    )

    snap = load_pool_snapshot(synced, Pool.SYNCED, synced_root=None, state_dir=state)

    # 1. Empty telemetry -> span=0, zero_read gated empty, signal notes cold start.
    _, _, _, sig_lines_0, _ = build_channel_context_data(
        snap,
        slug="global",
        state=CompactorState(),
        state_dir=state,
        config=cfg,
        now=now,
    )
    assert any("telemetry_span_days=0" in ln for ln in sig_lines_0)
    assert not any(ln.startswith("- zero_read_items") for ln in sig_lines_0)

    # 1b. Other-pool or malformed telemetry rows do not inflate synced telemetry_span_days.
    (state / "telemetry.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "ts": _iso_days_ago(now, 30),
                        "id": "l-3fka0v10001",
                        "session": "s0",
                    }
                ),
                json.dumps(
                    {
                        "ts": _iso_days_ago(now, 40),
                        "id": "not-an-id",
                        "session": "s0",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    sig_other_pool = compute_channel_signals(state, snap.routing, days=14, now=now)[
        "global"
    ]
    assert sig_other_pool.telemetry_span_days == 0
    assert sig_other_pool.zero_read_ids == ()

    # 2. Telemetry span < 14d (10d) -> still gated empty.
    (state / "telemetry.jsonl").write_text(
        json.dumps({"ts": _iso_days_ago(now, 10), "id": id_old_read, "session": "s1"})
        + "\n",
        encoding="utf-8",
    )
    sig_10 = compute_channel_signals(state, snap.routing, days=14, now=now)["global"]
    assert sig_10.telemetry_span_days == 10
    assert sig_10.zero_read_ids == ()

    # 3. Telemetry span >= 14d (20d) -> only old unread item flagged, young excluded.
    (state / "telemetry.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {"ts": _iso_days_ago(now, 20), "id": id_old_read, "session": "s0"}
                ),
                json.dumps(
                    {"ts": _iso_days_ago(now, 2), "id": id_old_read, "session": "s1"}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    _, _, _, sig_lines_20, _ = build_channel_context_data(
        snap,
        slug="global",
        state=CompactorState(),
        state_dir=state,
        config=cfg,
        now=now,
    )
    assert any(ln == "- telemetry_span_days=20" for ln in sig_lines_20)
    zero_lines = [ln for ln in sig_lines_20 if ln.startswith("- zero_read_items")]
    assert len(zero_lines) == 1
    assert id_old_unread in zero_lines[0]
    assert id_old_read not in zero_lines[0]
    assert id_young_unread not in zero_lines[0]


def test_cross_pool_orphaned_synced_partner_closeout_and_redirect_strictness(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    code = tmp_path / "code"
    _init_git_repo(synced)
    _init_git_repo(local)
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    cfg = _make_config(tmp_path, synced=synced, local=local, repo_root=code)

    src_l1 = _make_repo_src(code, "local_rule.txt", "Local rule evidence\n")
    src_s2 = _make_repo_src(code, "synced_replacement.txt", "Synced replacement fact\n")
    remote_unreachable = "session:remote-host@deadbeef#L1-L1#sha:0123456789ab"

    id_s1, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="k1",
        summary="Remote synced rule",
        sources=(remote_unreachable,),
        body="Remote synced claim.",
        as_of="2026-12-10",
    )
    id_l1, _ = append_item(
        local,
        Pool.LOCAL,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="k1",
        summary="Local override",
        sources=(src_l1,),
        body="Local host override claim.",
        as_of="2026-12-13",
        revises=(id_s1,),
        synced_root=synced,
    )
    (local / "v3" / "channels" / "global.md").write_text(
        format_channel(
            "global", "Global.", "always", "2026-12-14", [id_l1], pool=Pool.LOCAL
        ),
        encoding="utf-8",
    )

    # Delete synced partner WITHOUT redirect -> orphaned_synced_partner.
    (synced / "v3" / "items" / f"{id_s1}.md").unlink()

    def _no_local_verify(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "resolve_conflict",
                            "id_a": id_l1,
                            "id_b": id_s1,
                            "action": "dismiss",
                        }
                    ]
                },
            )
            assert res.is_error and "H7 conflict gate blocked" in res.text
        return OrganizerResult(reply="Blocked without local receipt.")

    out_no_local = run_compactor(
        synced,
        local,
        pool=Pool.LOCAL,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": _no_local_verify},
        enforce_min_gap=False,
        repo_root=code,
    )
    assert out_no_local.status == "runner_failed"
    assert out_no_local.error_kind == "gate_error"
    assert id_l1 in out_no_local.error_message
    assert f"{id_s1}@" not in out_no_local.error_message

    def _close_orphan(req: OrganizerRequest) -> OrganizerResult:
        assert "orphaned_synced_partner" in req.prompt
        assert "deleted without redirect" in req.prompt
        assert "action=prune" not in req.prompt
        assert "action=dismiss" in req.prompt
        with CompactorMcpClient(req.mcp_server) as mcp:
            v_res = mcp.call("verify_source", {"ids": [id_l1]})
            assert "Local rule evidence" in v_res.text
            a_res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "resolve_conflict",
                            "id_a": id_l1,
                            "id_b": id_s1,
                            "action": "dismiss",
                        }
                    ]
                },
            )
            assert not a_res.is_error, a_res.text
        return OrganizerResult(reply="Closed orphaned conflict.")

    out_ok = run_compactor(
        synced,
        local,
        pool=Pool.LOCAL,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": _close_orphan},
        enforce_min_gap=False,
        repo_root=code,
    )
    assert out_ok.status == "applied"
    assert out_ok.conflicts_resolved == 1
    assert load_routing(synced, local, state_dir=cfg.paths.state_dir).conflicts == ()

    # Redirected synced partner still demands double-source verification.
    id_s_old, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="k2",
        summary="Old synced",
        sources=(remote_unreachable,),
        body="Old synced.",
        as_of="2026-12-10",
    )
    id_l2, _ = append_item(
        local,
        Pool.LOCAL,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="k2",
        summary="Local 2",
        sources=(src_l1,),
        body="Local 2.",
        as_of="2026-12-13",
        revises=(id_s_old,),
        synced_root=synced,
    )
    id_s_new, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="k2",
        summary="Replacement synced",
        sources=(src_s2,),
        body="Replacement synced.",
        as_of="2026-12-14",
    )
    publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=cfg.paths.state_dir,
            ops=(
                FileOp(rel_path=f"v3/items/{id_s_old}.md", content=None),
                FileOp(
                    rel_path="v3/redirects.tsv",
                    content=format_redirects(
                        [
                            RedirectEntry(
                                old_id=id_s_old,
                                new_ids=(id_s_new,),
                                date="2026-12-14",
                            )
                        ]
                    ).encode("utf-8"),
                ),
            ),
            auto_commit=False,
        )
    )
    (local / "v3" / "channels" / "global.md").write_text(
        format_channel(
            "global",
            "Global.",
            "always",
            "2026-12-14",
            [id_l1, id_l2],
            pool=Pool.LOCAL,
        ),
        encoding="utf-8",
    )

    def _only_local_on_redirect(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            mcp.call("verify_source", {"ids": [id_l2]})
            res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "resolve_conflict",
                            "id_a": id_l2,
                            "id_b": id_s_old,
                            "action": "dismiss",
                        }
                    ]
                },
            )
            assert res.is_error and "H7 conflict gate blocked" in res.text
        return OrganizerResult(reply="Blocked on missing redirect target receipt.")

    out_redir_blocked = run_compactor(
        synced,
        local,
        pool=Pool.LOCAL,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": _only_local_on_redirect},
        enforce_min_gap=False,
        repo_root=code,
    )
    assert out_redir_blocked.status == "runner_failed"
    assert out_redir_blocked.error_kind == "gate_error"
    assert id_s_new in out_redir_blocked.error_message

    # I11: synced_root=None or malformed synced/v3/redirects.tsv must NOT mark orphaned.
    rlog = tmp_path / "rlog_i11.jsonl"
    show_source(
        synced,
        local,
        id_l2,
        repo_root=code,
        receipt_log=rlog,
        state_dir=cfg.paths.state_dir,
    )
    with pytest.raises(GateError, match="H7 conflict gate blocked"):
        publish(
            PublishRequest(
                pool=Pool.LOCAL,
                pool_root=local,
                state_dir=cfg.paths.state_dir,
                synced_root=None,
                receipt_log=rlog,
                ops=(FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),),
                auto_commit=False,
            )
        )
    (synced / "v3" / "redirects.tsv").write_text("malformed-row\n", encoding="utf-8")
    with pytest.raises(GateError, match="H7 conflict gate blocked"):
        publish(
            PublishRequest(
                pool=Pool.LOCAL,
                pool_root=local,
                state_dir=cfg.paths.state_dir,
                synced_root=synced,
                receipt_log=rlog,
                ops=(FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),),
                auto_commit=False,
            )
        )

    # I03: invalid/missing synced/v3/store.toml must NOT mark orphaned.
    good_redir = format_redirects(
        [RedirectEntry(old_id=id_s_old, new_ids=(id_s_new,), date="2026-12-14")]
    )
    (synced / "v3" / "redirects.tsv").write_text(good_redir, encoding="utf-8")
    store_toml_path = synced / "v3" / "store.toml"
    saved_store_toml = store_toml_path.read_text(encoding="utf-8")
    store_toml_path.unlink()
    with pytest.raises(GateError, match="H7 conflict gate blocked"):
        publish(
            PublishRequest(
                pool=Pool.LOCAL,
                pool_root=local,
                state_dir=cfg.paths.state_dir,
                synced_root=synced,
                receipt_log=rlog,
                ops=(FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),),
                auto_commit=False,
            )
        )
    store_toml_path.write_text(saved_store_toml, encoding="utf-8")

    # I09: redirected-then-deleted synced partner IS orphaned and allows closeout with L2 receipt.
    (synced / "v3" / "items" / f"{id_s_new}.md").unlink()
    res_i09 = publish(
        PublishRequest(
            pool=Pool.LOCAL,
            pool_root=local,
            state_dir=cfg.paths.state_dir,
            synced_root=synced,
            receipt_log=rlog,
            ops=(FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),),
            auto_commit=False,
        )
    )
    assert res_i09.status == "applied"

    # I01: orphaned legacy local card cannot be rewritten without a receipt, but dismiss/delete works.
    id_s_gone, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="k3",
        summary="Synced to delete",
        sources=(src_s2,),
        body="Synced claim.",
        as_of="2026-12-14",
    )
    id_l_leg, _ = append_item(
        local,
        Pool.LOCAL,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="k3",
        summary="Legacy local",
        sources=("legacy:session:orphan-l",),
        body="Old local claim.",
        as_of="unknown",
        revises=(id_s_gone,),
        synced_root=synced,
        allow_legacy_sources=True,
    )
    (synced / "v3" / "items" / f"{id_s_gone}.md").unlink()
    rewritten_leg = (
        (local / "v3" / "items" / f"{id_l_leg}.md")
        .read_text(encoding="utf-8")
        .replace("Old local claim.", "Unverified replacement claim.")
        .encode("utf-8")
    )
    with pytest.raises(GateError, match="H7 conflict gate blocked"):
        publish(
            PublishRequest(
                pool=Pool.LOCAL,
                pool_root=local,
                state_dir=cfg.paths.state_dir,
                synced_root=synced,
                ops=(
                    FileOp(rel_path=f"v3/items/{id_l_leg}.md", content=rewritten_leg),
                    FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),
                ),
                allow_legacy_sources=True,
                auto_commit=False,
            )
        )
    res_i01 = publish(
        PublishRequest(
            pool=Pool.LOCAL,
            pool_root=local,
            state_dir=cfg.paths.state_dir,
            synced_root=synced,
            ops=(FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),),
            allow_legacy_sources=True,
            auto_commit=False,
        )
    )
    assert res_i01.status == "applied"
