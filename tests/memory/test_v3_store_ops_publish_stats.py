"""Regression tests for v3 store ops, compactor, routing, publish, journal, and stats."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

import agentkit.memory._ops as ops_mod
import agentkit.memory._stats_signals as signals_mod
from agentkit.memory import (
    CompactorConfig,
    ConflictError,
    ExtractorConfig,
    HostConfig,
    HostIdentity,
    HostPaths,
    OrganizerResult,
    Pool,
    PublishRequest,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    ValidationError,
    WriteLintConfig,
    append_item,
    compute_stats,
    format_channel,
    init_v3_pool,
    load_routing,
    publish,
    run_compactor,
)
from agentkit.memory._compactor_context import (
    RunAccumulator,
    load_pool_snapshot,
    record_plan_telemetry,
)
from agentkit.memory._compactor_ops import compile_compactor_operations
from agentkit.memory._compactor_plan import CompiledCompactorPlan
from agentkit.memory._compactor_scheduler import (
    ChannelProgress,
    CompactorState,
    load_compactor_state,
    save_compactor_state,
)
from agentkit.memory._publish import PublishResult
from agentkit.memory._stats_signals import (
    _iter_jsonl,
    _iter_jsonl_since,
    compute_channel_signals,
    was_item_delivered_to_session,
)
from tests.memory._compactor_mcp_client import CompactorMcpClient

SRC = "repo:notes.md#L1#sha:111111111111"


def _make_cfg(
    tmp_path: Path,
    *,
    synced: Path | None,
    local: Path | None = None,
) -> HostConfig:
    seat = SeatProfile(name="compactor", runner="fake", model="m", effort="high")
    ext = SeatProfile(name="extractor", runner="fake", model="m", effort="low")
    return HostConfig(
        host=HostIdentity(id="test-host", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced, local=local),
            state_dir=tmp_path / "state",
            sources=SourcesConfig(),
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


def test_i003_append_item_without_revises_skips_conflicts_cas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    seen_deps: list[dict[str, str | None]] = []
    real_publish = ops_mod.publish

    def _racing_publish(req: PublishRequest, **kwargs: Any) -> Any:
        seen_deps.append(dict(req.read_deps))
        (synced / "v3" / "conflicts.json").write_text("[ ]\n", encoding="utf-8")
        return real_publish(req, **kwargs)

    monkeypatch.setattr(ops_mod, "publish", _racing_publish)
    first_id, res = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="k1",
        summary="First item.",
        sources=(SRC,),
        body="First body.",
        auto_commit=False,
    )
    assert res.status == "applied"
    assert "v3/conflicts.json" not in seen_deps[-1]

    def _mutating_publish(req: PublishRequest, **kwargs: Any) -> Any:
        seen_deps.append(dict(req.read_deps))
        (synced / "v3" / "conflicts.json").write_text("[]\n", encoding="utf-8")
        return real_publish(req, **kwargs)

    monkeypatch.setattr(ops_mod, "publish", _mutating_publish)
    with pytest.raises(ConflictError, match="conflicts.json"):
        append_item(
            synced,
            Pool.SYNCED,
            state_dir=state,
            host_tag="a1",
            keywords="k2",
            summary="Revising item.",
            sources=(SRC,),
            body="Revises first.",
            revises=(first_id,),
            auto_commit=False,
        )
    assert "v3/conflicts.json" in seen_deps[-1]


def test_i009_create_and_update_channel_track_member_read_deps(tmp_path: Path) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    iid, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="k1",
        summary="Tracked item.",
        sources=(SRC,),
        body="Tracked body.",
        auto_commit=False,
    )
    (synced / "v3" / "channels" / "misc.md").write_text(
        format_channel(
            "misc", "Misc rules", "matched", "2026-12-01", (), pool=Pool.SYNCED
        ),
        encoding="utf-8",
    )
    item_path = synced / "v3" / "items" / f"{iid}.md"
    item_bytes = item_path.read_bytes()

    snap = load_pool_snapshot(synced, Pool.SYNCED, synced_root=None, state_dir=state)
    plan_create = compile_compactor_operations(
        pool=Pool.SYNCED,
        routing=snap.routing,
        items=snap.items,
        before_files=snap.before_files,
        operations=[
            {
                "op": "create_channel",
                "slug": "alpha",
                "label": "Alpha rules",
                "members": [iid],
            }
        ],
        host_tag="a1",
        state_dir=state,
    )
    assert f"v3/items/{iid}.md" in plan_create.read_deps
    item_path.unlink()
    with pytest.raises(ConflictError, match=iid):
        publish(
            PublishRequest(
                pool=Pool.SYNCED,
                pool_root=synced,
                state_dir=state,
                ops=plan_create.ops,
                read_deps=plan_create.read_deps,
                auto_commit=False,
            )
        )

    item_path.write_bytes(item_bytes)
    snap2 = load_pool_snapshot(synced, Pool.SYNCED, synced_root=None, state_dir=state)
    plan_update = compile_compactor_operations(
        pool=Pool.SYNCED,
        routing=snap2.routing,
        items=snap2.items,
        before_files=snap2.before_files,
        operations=[{"op": "update_channel", "slug": "misc", "members": [iid]}],
        host_tag="a1",
        state_dir=state,
    )
    assert f"v3/items/{iid}.md" in plan_update.read_deps
    item_path.unlink()
    with pytest.raises(ConflictError, match=iid):
        publish(
            PublishRequest(
                pool=Pool.SYNCED,
                pool_root=synced,
                state_dir=state,
                ops=plan_update.ops,
                read_deps=plan_update.read_deps,
                auto_commit=False,
            )
        )


def test_i047_load_routing_non_utf8_conflicts_and_redirects_raise_validation_error(
    tmp_path: Path,
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)

    conflicts_path = synced / "v3" / "conflicts.json"
    conflicts_path.write_bytes(b"\xff\xfe")
    with pytest.raises(ValidationError, match="UTF-8"):
        load_routing(synced, None, state_dir=state)
    snap = load_routing(synced, local, state_dir=state, pools=(Pool.LOCAL,))
    assert Pool.LOCAL in snap.pools

    conflicts_path.unlink()
    (synced / "v3" / "redirects.tsv").write_bytes(b"\xff\xfe")
    with pytest.raises(ValidationError, match="UTF-8"):
        load_routing(synced, None, state_dir=state)


def test_i093_merge_and_update_item_reject_non_string_fields(tmp_path: Path) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    id1, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="k1",
        summary="First summary.",
        sources=(SRC,),
        body="First body.",
        auto_commit=False,
    )
    id2, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="k2",
        summary="Second summary.",
        sources=(SRC,),
        body="Second body.",
        auto_commit=False,
    )
    snap = load_pool_snapshot(synced, Pool.SYNCED, synced_root=None, state_dir=state)

    bad_ops: list[dict[str, Any]] = [
        {"op": "merge", "source_ids": [id2], "target_id": id1, "keywords": ["a", "b"]},
        {"op": "merge", "source_ids": [id2], "target_id": id1, "summary": 123},
        {"op": "merge", "source_ids": [id2], "target_id": id1, "body": {"x": 1}},
        {"op": "merge", "source_ids": [id2], "target_id": id1, "as_of": 2026},
        {"op": "update_item", "id": id1, "keywords": ["k"]},
        {"op": "update_item", "id": id1, "summary": True},
        {"op": "update_item", "id": id1, "body": 99},
        {"op": "update_item", "id": id1, "as_of": ["2026-12-01"]},
    ]
    for raw_op in bad_ops:
        with pytest.raises(ValidationError):
            compile_compactor_operations(
                pool=Pool.SYNCED,
                routing=snap.routing,
                items=snap.items,
                before_files=snap.before_files,
                operations=[raw_op],
                host_tag="a1",
                state_dir=state,
            )


def test_i094_multipage_patrol_deleting_channel_advances_patrol(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _make_cfg(tmp_path, synced=synced)
    ids: list[str] = []
    for idx in range(6):
        iid, _ = append_item(
            synced,
            Pool.SYNCED,
            state_dir=cfg.paths.state_dir,
            host_tag="a1",
            keywords=f"topic-{idx}, rule-{idx}",
            summary=f"Summary for item {idx}.",
            sources=(SRC,),
            body=f"Rule {idx}: " + ("word " * 120),
            auto_commit=False,
        )
        ids.append(iid)
    (synced / "v3" / "channels" / "alpha.md").write_text(
        format_channel(
            "alpha", "Alpha channel", "matched", "2026-12-01", ids, pool=Pool.SYNCED
        ),
        encoding="utf-8",
    )
    now = 1_700_050_000.0
    save_compactor_state(
        cfg.paths.state_dir,
        Pool.SYNCED,
        CompactorState(
            last_run_at=now - 5000.0,
            last_patrol_at=now - 5000.0,
            channels={"alpha": ChannelProgress(cursor_item_id=ids[0], failures=1)},
        ),
    )

    calls = 0

    def _delete_on_first_page(req: Any) -> OrganizerResult:
        nonlocal calls
        calls += 1
        assert "(page 1, more pages follow)" in req.prompt
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "delete_channel",
                            "slug": "alpha",
                            "merge_into": "global",
                        }
                    ]
                },
            )
            assert not res.is_error, res.text
        return OrganizerResult(reply="Deleted alpha channel.")

    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="patrol",
        channel="alpha",
        runner_override={"fake": _delete_on_first_page},
        enforce_min_gap=False,
        auto_commit=False,
        max_input_tokens=4500,
        now_fn=lambda: now,
    )
    assert out.status == "applied"
    assert calls == 1
    assert not (synced / "v3" / "channels" / "alpha.md").exists()
    loaded = load_compactor_state(cfg.paths.state_dir, Pool.SYNCED)
    assert loaded.last_run_at == now
    assert loaded.last_patrol_at == now
    assert loaded.channels["alpha"].cursor_item_id == ""
    assert loaded.channels["alpha"].failures == 0


def test_406_i097_apply_operations_rejects_bad_types_and_recovers(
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
        summary="Buffered card.",
        sources=(SRC,),
        body="Buffered body.",
        auto_commit=False,
    )

    def _runner(req: Any) -> OrganizerResult:
        with CompactorMcpClient(req.mcp_server) as mcp:
            assert mcp.call("apply_operations", {"operations": "bad"}).is_error
            assert mcp.call(
                "apply_operations", {"operations": [], "resolved_pairs": "bad"}
            ).is_error
            assert mcp.call(
                "apply_operations", {"operations": [], "notes": 123}
            ).is_error
            ok = mcp.call(
                "apply_operations",
                {"operations": [{"op": "file", "id": iid, "channels": ["global"]}]},
            )
            assert not ok.is_error, ok.text
        return OrganizerResult(reply="Recovered and filed.")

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


def test_iter_jsonl_streaming_reverse_and_since(tmp_path: Path) -> None:
    log = tmp_path / "events.jsonl"
    rows = [
        {"ts": "2026-01-01T00:00:00Z", "n": 1, "text": f"a\u2028b{'é' * 40000}"},
        {"ts": "2026-01-10T00:00:00Z", "n": 2, "text": "c\u2029d"},
        {"ts": "2026-01-20T00:00:00Z", "n": 3, "text": "e"},
    ]
    raw_lines = [
        json.dumps(rows[0]),
        "not-json",
        "[1, 2]",
        json.dumps(rows[1]),
        "",
        json.dumps(rows[2]),
    ]
    log.write_text("\n".join(raw_lines), encoding="utf-8")
    assert list(_iter_jsonl(log)) == rows
    assert list(_iter_jsonl(log, reverse=True)) == list(reversed(rows))
    cutoff = datetime.datetime(2026, 1, 10, tzinfo=datetime.UTC).timestamp()
    assert [r["n"] for _, r in _iter_jsonl_since(log, cutoff)] == [3, 2]
    ooo_log = tmp_path / "ooo.jsonl"
    ooo_rows = [
        {"ts": "2026-01-09T23:55:00Z", "n": 0},
        {"ts": "2026-01-10T00:00:05Z", "n": 1},
        {"ts": "2026-01-09T23:59:55Z", "n": 2},
        {"ts": "2026-01-10T00:00:20Z", "n": 3},
    ]
    ooo_log.write_text(
        "".join(json.dumps(r) + "\n" for r in ooo_rows), encoding="utf-8"
    )
    assert [r["n"] for _, r in _iter_jsonl_since(ooo_log, cutoff)] == [3, 1]
    link = tmp_path / "link.jsonl"
    link.symlink_to(log)
    assert list(_iter_jsonl(link)) == []
    assert list(_iter_jsonl(tmp_path / "missing.jsonl", reverse=True)) == []
    assert list(_iter_jsonl(tmp_path, reverse=True)) == []


def test_record_plan_telemetry_batches_selector_scan_and_boundary_lookback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    state.mkdir()
    now = datetime.datetime(2026, 12, 25, tzinfo=datetime.UTC).timestamp()

    def _iso(age_s: float) -> str:
        dt = datetime.datetime.fromtimestamp(now - age_s, tz=datetime.UTC)
        return dt.isoformat().replace("+00:00", "Z")

    def _add(kw: str, src: str, age_s: float) -> str:
        return append_item(
            synced,
            Pool.SYNCED,
            state_dir=state,
            host_tag="a1",
            keywords=kw,
            summary=f"Summary {kw}.",
            sources=(src,),
            body=f"Body {kw}.",
            recorded_at=_iso(age_s),
            auto_commit=False,
        )[0]

    targets = [_add(f"t{i}", SRC, 30 * 86400) for i in range(3)]
    bufs = [
        _add(f"b{i}", f"session:s{i}@deadbeef#L1-L1#sha:111111111111", 3600)
        for i in range(3)
    ]
    sel_rows = [
        {
            "ts": _iso(10 * 86400),
            "session": "s_old",
            "status": "ok",
            "newly_injected": [targets[0]],
        },
        {
            "ts": _iso(7 * 86400 + 3600),
            "session": "s0",
            "status": "ok",
            "newly_injected": [targets[0]],
        },
    ]
    tel_rows = [
        {
            "ts": _iso(30 * 86400),
            "id": targets[0],
            "session": "s_old",
            "pool": "synced",
        },
        {
            "ts": _iso(7 * 86400 - 3600),
            "id": targets[0],
            "session": "s0",
            "pool": "synced",
        },
    ]
    (state / "selector.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in sel_rows), encoding="utf-8"
    )
    (state / "telemetry.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in tel_rows), encoding="utf-8"
    )
    snap = load_pool_snapshot(synced, Pool.SYNCED, synced_root=None, state_dir=state)
    calls = 0
    real_iter = signals_mod._iter_jsonl

    def _counting_iter(path: Path, *, reverse: bool = False) -> Any:
        nonlocal calls
        if path.name == "selector.jsonl":
            calls += 1
        return real_iter(path, reverse=reverse)

    monkeypatch.setattr(signals_mod, "_iter_jsonl", _counting_iter)
    acc = RunAccumulator()
    plan = CompiledCompactorPlan(
        ops=(),
        read_deps={},
        synced_read_deps={},
        resolved_pairs=(),
        merged_pairs=tuple((bufs[i], targets[i], False) for i in range(3)),
    )
    record_plan_telemetry(
        acc, plan, snap=snap, state_dir=state, published=PublishResult(status="applied")
    )
    assert calls == 1
    assert acc.rediscovery_merges == 2
    assert acc.rediscovery_target_ids == [targets[1], targets[2]]
    assert was_item_delivered_to_session(state, "s0", targets[0]) is True
    assert was_item_delivered_to_session(state, "s1", targets[1]) is False

    stats = compute_stats(synced, None, state_dir=state, days=7, now=now)
    assert stats["recall"]["reads_total"] == 1
    assert stats["recall"]["undelivered_reads"] == 0
    sigs = compute_channel_signals(state, snap.routing, days=14, now=now)
    assert sigs["global"].telemetry_span_days == 30


def test_multi_day_session_deliveries_past_cutoff_are_not_miscounted(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    state.mkdir()
    now = datetime.datetime(2026, 12, 25, tzinfo=datetime.UTC).timestamp()

    def _iso(age_s: float) -> str:
        dt = datetime.datetime.fromtimestamp(now - age_s, tz=datetime.UTC)
        return dt.isoformat().replace("+00:00", "Z")

    item_id, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="k1",
        summary="Long-lived session card.",
        sources=(SRC,),
        body="Body.",
        recorded_at=_iso(30 * 86400),
        auto_commit=False,
    )
    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel(
            "global", "Global", "always", "2026-12-01", (item_id,), pool=Pool.SYNCED
        ),
        encoding="utf-8",
    )
    sel_rows = [
        {
            "ts": _iso(16 * 86400),
            "session": "s_16d",
            "status": "ok",
            "newly_injected": [item_id],
        },
        {
            "ts": _iso(9 * 86400),
            "session": "s_9d",
            "status": "ok",
            "newly_injected": [item_id],
        },
        {
            "ts": _iso(7.5 * 86400),
            "session": "s_7_5d",
            "status": "ok",
            "newly_injected": [item_id],
        },
        {
            "ts": _iso(3 * 86400),
            "session": "s_3d",
            "status": "ok",
            "newly_injected": [item_id],
        },
        {
            "ts": _iso(600),
            "session": "s_3d",
            "status": "ok",
            "newly_injected": [item_id],
        },
    ]
    tel_rows = [
        {
            "ts": _iso(6 * 86400),
            "id": item_id,
            "session": "s_16d",
            "pool": "synced",
        },
        {
            "ts": _iso(5 * 86400),
            "id": item_id,
            "session": "s_9d",
            "pool": "synced",
        },
        {
            "ts": _iso(4 * 86400),
            "id": item_id,
            "session": "s_7_5d",
            "pool": "synced",
        },
        {
            "ts": _iso(3600),
            "id": item_id,
            "session": "s_3d",
            "pool": "synced",
        },
    ]
    (state / "selector.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in sel_rows), encoding="utf-8"
    )
    (state / "telemetry.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in tel_rows), encoding="utf-8"
    )
    snap = load_pool_snapshot(synced, Pool.SYNCED, synced_root=None, state_dir=state)

    stats_7d = compute_stats(synced, None, state_dir=state, days=7, now=now)
    assert stats_7d["recall"]["reads_total"] == 4
    assert stats_7d["recall"]["undelivered_reads"] == 0

    stats_1d = compute_stats(synced, None, state_dir=state, days=1, now=now)
    assert stats_1d["recall"]["reads_total"] == 1
    assert stats_1d["recall"]["undelivered_reads"] == 0

    sigs_14d = compute_channel_signals(state, snap.routing, days=14, now=now)
    assert sigs_14d["global"].miss_count_14d == 0

    tel_rows.append(
        {
            "ts": _iso(1800),
            "id": item_id,
            "session": "s_never",
            "pool": "synced",
        }
    )
    (state / "telemetry.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in tel_rows), encoding="utf-8"
    )
    stats_with_miss = compute_stats(synced, None, state_dir=state, days=7, now=now)
    assert stats_with_miss["recall"]["undelivered_reads"] == 1
    sigs_with_miss = compute_channel_signals(state, snap.routing, days=14, now=now)
    assert sigs_with_miss["global"].miss_count_14d == 1
