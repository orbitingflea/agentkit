"""Regression tests for Slice 5 Compactor engine, scheduler, slicing, and gate findings."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import pytest

from agentkit.memory import (
    CompactorConfig,
    ConfigError,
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
    ValidationError,
    WriteLintConfig,
    append_item,
    format_item,
    init_v3_pool,
    lint_store,
    load_host_config,
    load_item,
    load_routing,
    mint_repo_source,
    next_unit,
    run_compactor,
)
from agentkit.memory._compactor_ops import compile_compactor_operations
from agentkit.memory._compactor_scheduler import CompactorState, load_compactor_state
from agentkit.memory._compactor_slice import paginate_compactor_slices
from agentkit.memory._lint import snapshot_pool_v3_files
from agentkit.memory._prompts import COMPACTOR_OPERATING_GUIDE
from agentkit.memory._quota import (
    clear_profile_quota_backoff,
    load_profile_quota_not_before,
)
from agentkit.memory._routing import Channel, PoolRouting
from agentkit.memory._selector_format import _est_tokens, available_input_tokens
from tests.memory._compactor_mcp_client import CompactorMcpClient


def _make_cfg(
    tmp_path: Path,
    *,
    synced: Path,
    repo_root: Path | None = None,
) -> HostConfig:
    seat = SeatProfile(name="compactor", runner="fake", model="m", effort="high")
    ext = SeatProfile(name="extractor", runner="fake", model="m", effort="low")
    return HostConfig(
        host=HostIdentity(id="test-host", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced),
            state_dir=tmp_path / "state",
            sources=SourcesConfig(repo_root=repo_root),
        ),
        extractor=ExtractorConfig(profile=ext),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(
            enabled=True,
            profile=seat,
            drawer_soft_min=2,
            drawer_soft_max=5,
            buffer_high=1,
            buffer_batch_size=10,
            patrol_interval_hours=4.0,
            min_gap_minutes=0.0,
        ),
        custom_runners=MappingProxyType({}),
    )


def test_i04_i13_i14_i46_outage_backoff_scrub_cas_rerender_and_verify_cap(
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
        summary="Initial",
        sources=("repo:a.md#L1#sha:111111111111",),
        body="Original body.",
    )

    def _file_iid(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call(
                "apply_operations",
                {"operations": [{"op": "file", "id": iid, "channels": ["global"]}]},
            )
            assert not res.is_error, res.text
        return OrganizerResult(reply="Filed item.")

    run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": _file_iid},
        enforce_min_gap=False,
    )

    now = 1_700_000_000.0
    secret = "sk-compactor-secret-12345"
    out_q1 = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={
            "fake": lambda _: OrganizerResult(
                error_kind="rate_limited",
                error_message=f"429 using {secret}",
                retry_after_s=240.0,
                secrets=(secret,),
            )
        },
        enforce_min_gap=False,
        now_fn=lambda: now,
    )
    assert out_q1.status == "runner_failed"
    assert secret not in out_q1.error_message
    nb1 = load_profile_quota_not_before(cfg.paths.state_dir, "compactor", now=now)
    assert nb1 is not None and nb1 == pytest.approx(now + 240.0)
    st1 = load_compactor_state(cfg.paths.state_dir, Pool.SYNCED)
    assert st1.last_run_at == now
    assert secret not in (cfg.paths.state_dir / "compactor.jsonl").read_text(
        encoding="utf-8"
    )

    run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={
            "fake": lambda _: OrganizerResult(
                error_kind="quota_exhausted", error_message="still exhausted"
            )
        },
        enforce_min_gap=False,
        now_fn=lambda: now + 300.0,
    )
    nb2 = load_profile_quota_not_before(
        cfg.paths.state_dir, "compactor", now=now + 300.0
    )
    assert nb2 is not None and nb2 == pytest.approx(now + 600.0)
    clear_profile_quota_backoff(cfg.paths.state_dir, "compactor")

    def _bad_tool_runner(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            bad = mcp.call("apply_operations", {"operations": "not-a-list"})
            assert bad.is_error
        return OrganizerResult(reply="Unrecovered validation error.")

    out_bad = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": _bad_tool_runner},
        enforce_min_gap=False,
        now_fn=lambda: now + 700.0,
    )
    assert out_bad.status == "runner_failed"
    assert (
        load_routing(synced, None, state_dir=cfg.paths.state_dir)
        .channels["global"]
        .checked_synced
        == "1970-01-01"
    )

    def _cas_reread_runner(req: OrganizerRequest) -> OrganizerResult:
        assert "Original body." in req.prompt
        with CompactorMcpClient(req.mcp_server) as mcp:
            (synced / "v3" / "items" / f"{iid}.md").write_text(
                format_item(
                    iid,
                    "k1",
                    "Updated concurrently",
                    ("repo:a.md#L1#sha:111111111111",),
                    "Fresh concurrent body.",
                ),
                encoding="utf-8",
            )
            stale = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {"op": "update_item", "id": iid, "body": "Attempt 1."}
                    ]
                },
            )
            assert stale.is_error and "read_item" in stale.text
            fresh = mcp.call("read_item", {"id": iid})
            assert not fresh.is_error and fresh.data is not None
            assert "Fresh concurrent body." in fresh.data["body"]
            retry = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "update_item",
                            "id": iid,
                            "body": "Fresh concurrent body refined.",
                        }
                    ]
                },
            )
            assert not retry.is_error, retry.text
        return OrganizerResult(reply="Re-read after CAS conflict and updated cleanly.")

    out_retry = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={"fake": _cas_reread_runner},
        enforce_min_gap=False,
        now_fn=lambda: now + 800.0,
    )
    assert out_retry.status == "applied"
    assert (
        "Fresh concurrent body refined."
        in load_item(synced / "v3" / "items" / f"{iid}.md", pool=Pool.SYNCED).body
    )


def test_i05_i06_i22_i23_i24_i26_i29_i51_guide_slicing_legacy_repo_root_and_plan(
    tmp_path: Path,
) -> None:
    assert "soft_band" in COMPACTOR_OPERATING_GUIDE

    with pytest.raises(ValidationError, match="too small"):
        paginate_compactor_slices(
            wake_header="Wake: patrol",
            guide_tokens=2000,
            channel_labels=[],
            global_lines=[],
            conflict_lines=[],
            signal_lines=[],
            primary_items=[("s-03k9ma10001", "card")],
            max_input_tokens=1600,
        )

    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text(
        '[host]\nid="h"\ntag="a1"\n[profiles.e]\nrunner="claude"\nmodel="m"\n'
        '[extractor]\nprofile="e"\n[compactor]\nenabled=true\nprofile="e"\n'
        "patrol_interval_hours=0.1\nmin_gap_minutes=10\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="patrol_interval_hours"):
        load_host_config(bad_toml)

    now = 1_700_000_000.0
    policy = CompactorConfig(
        enabled=True,
        profile=SeatProfile(name="c", runner="claude", model="m"),
        patrol_interval_hours=0.1,
        min_gap_minutes=10.0,
        buffer_max_age_hours=1.0,
    )
    rt = PoolRouting(
        pool=Pool.SYNCED,
        root=tmp_path,
        item_ids=("s-03k9ma10001", "s-03k9ma10002"),
        channels={
            "global": Channel(
                "global",
                Pool.SYNCED,
                "Global",
                "always",
                "2026-01-01",
                ("s-03k9ma10001",),
            )
        },
        buffer_ids=("s-03k9ma10002",),
        conflicts=(),
        redirects=(),
    )
    st = CompactorState(last_run_at=now - 700.0, last_patrol_at=now - 700.0)
    u = next_unit(
        rt, st, policy, now, buffer_created_at={"s-03k9ma10002": now - 7200.0}
    )
    assert u is not None and u.kind == "buffer"

    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "doc.md").write_text("Line one verified repo fact\n", encoding="utf-8")
    (repo_dir / "doc2.md").write_text("Line two verified repo fact\n", encoding="utf-8")
    rsrc1 = mint_repo_source("doc.md", 1, 1, "Line one verified repo fact")
    rsrc2 = mint_repo_source("doc2.md", 1, 1, "Line two verified repo fact")
    cfg = _make_cfg(tmp_path, synced=synced, repo_root=repo_dir)

    i1, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="repo",
        summary="Repo fact 1",
        sources=(rsrc1,),
        body="Body 1.",
    )
    i2, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="repo",
        summary="Repo fact 2",
        sources=(rsrc2,),
        body="Body 2.",
        revises=(i1,),
    )
    (synced / "v3" / "items" / ".gitkeep").write_bytes(b"")
    before, _ = snapshot_pool_v3_files(synced, Pool.SYNCED)
    rt_live = load_routing(synced, None, state_dir=cfg.paths.state_dir).pools[
        Pool.SYNCED
    ]
    items_live = {
        i1: load_item(synced / "v3" / "items" / f"{i1}.md", pool=Pool.SYNCED),
        i2: load_item(synced / "v3" / "items" / f"{i2}.md", pool=Pool.SYNCED),
    }
    plan_empty = compile_compactor_operations(
        pool=Pool.SYNCED,
        routing=rt_live,
        items=items_live,
        before_files=before,
        operations=[],
        host_tag="a1",
        state_dir=cfg.paths.state_dir,
    )
    assert plan_empty.ops == ()

    with pytest.raises(ValidationError, match="legacy source"):
        compile_compactor_operations(
            pool=Pool.SYNCED,
            routing=rt_live,
            items=items_live,
            before_files=before,
            operations=[{"op": "update_item", "id": i1, "sources": ["legacy:fake#1"]}],
            host_tag="a1",
            state_dir=cfg.paths.state_dir,
        )

    (synced / "v3" / "items" / ".gitkeep").unlink()

    def _repo_verify_runner(req: OrganizerRequest) -> OrganizerResult:
        assert _est_tokens(req.prompt) <= available_input_tokens(4000)
        with CompactorMcpClient(req.mcp_server) as mcp:
            v_res = mcp.call("verify_source", {"ids": [i1, i2]})
            assert "Line one verified repo fact" in v_res.text
            a_res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "resolve_conflict",
                            "id_a": i1,
                            "id_b": i2,
                            "action": "keep_b",
                        },
                        {"op": "file", "id": i2, "channels": ["global"]},
                    ]
                },
            )
            assert not a_res.is_error, a_res.text
        return OrganizerResult(reply="Verified repo sources and resolved conflict.")

    out_repo = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": _repo_verify_runner},
        enforce_min_gap=False,
        max_input_tokens=4000,
    )
    assert out_repo.status == "applied"
    assert load_routing(synced, None, state_dir=cfg.paths.state_dir).conflicts == ()
    assert lint_store(synced, None, state_dir=cfg.paths.state_dir).ok


def test_compactor_success_resets_profile_outage_attempts(tmp_path: Path) -> None:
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
        sources=("repo:a.md#L1#sha:111111111111",),
        body="Body.",
    )
    now = 1_700_000_000.0
    cur = [now]

    for ts in (now, now + 61.0):
        cur[0] = ts
        out = run_compactor(
            synced,
            None,
            pool=Pool.SYNCED,
            config=cfg,
            state_dir=cfg.paths.state_dir,
            mode="flush",
            runner_override={
                "fake": lambda _: OrganizerResult(
                    error_kind="quota_exhausted", error_message="outage"
                )
            },
            enforce_min_gap=False,
            now_fn=lambda: cur[0],
        )
        assert out.status == "runner_failed"

    assert load_profile_quota_not_before(
        cfg.paths.state_dir, "compactor", now=now + 61.0
    ) == pytest.approx(now + 361.0)

    def _file_ok(req: OrganizerRequest) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call(
                "apply_operations",
                {"operations": [{"op": "file", "id": iid, "channels": ["global"]}]},
            )
            assert not res.is_error, res.text
        return OrganizerResult(reply="Filed item.")

    cur[0] = now + 362.0
    ok_out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": _file_ok},
        enforce_min_gap=False,
        now_fn=lambda: cur[0],
    )
    assert ok_out.status == "applied"
    assert (
        load_profile_quota_not_before(cfg.paths.state_dir, "compactor", now=now + 362.0)
        is None
    )

    cur[0] = now + 400.0
    out_fresh = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="global",
        runner_override={
            "fake": lambda _: OrganizerResult(
                error_kind="quota_exhausted", error_message="new outage"
            )
        },
        enforce_min_gap=False,
        now_fn=lambda: cur[0],
    )
    assert out_fresh.status == "runner_failed"
    assert load_profile_quota_not_before(
        cfg.paths.state_dir, "compactor", now=now + 400.0
    ) == pytest.approx(now + 460.0)
