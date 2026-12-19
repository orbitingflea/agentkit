"""Regression tests for v3 store ops, compactor, routing, publish, journal, and stats."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

import agentkit.memory._ops as ops_mod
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
    format_channel,
    init_v3_pool,
    load_routing,
    publish,
    run_compactor,
)
from agentkit.memory._compactor_context import load_pool_snapshot
from agentkit.memory._compactor_ops import (
    compile_compactor_operations,
    validate_triage_reply,
)
from agentkit.memory._compactor_scheduler import (
    ChannelProgress,
    CompactorState,
    load_compactor_state,
    save_compactor_state,
)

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
        assert "(page 1/" in req.prompt
        assert "(page 1/1)" not in req.prompt
        return OrganizerResult(
            reply=json.dumps(
                {
                    "operations": [
                        {
                            "op": "delete_channel",
                            "slug": "alpha",
                            "merge_into": "global",
                        }
                    ]
                }
            )
        )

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


def test_406_i097_validate_triage_reply_rejects_non_list_fields(tmp_path: Path) -> None:
    assert (
        validate_triage_reply({"channel_assignments": {}, "discard_ids": True})
        is not None
    )
    assert (
        validate_triage_reply({"channel_assignments": {}, "discard_ids": "s-1"})
        is not None
    )
    assert (
        validate_triage_reply({"channel_assignments": {}, "new_channels": 1})
        is not None
    )
    assert (
        validate_triage_reply(
            {"channel_assignments": {}, "new_channels": {"slug": "alpha"}}
        )
        is not None
    )
    assert (
        validate_triage_reply({"discard_ids": [], "discard_reasons": ["bad"]})
        is not None
    )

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
    replies = iter(
        [
            OrganizerResult(
                reply=json.dumps({"channel_assignments": {}, "discard_ids": True})
            ),
            OrganizerResult(
                reply=json.dumps({"channel_assignments": {iid: ["global"]}})
            ),
            OrganizerResult(
                reply=json.dumps(
                    {"operations": [{"op": "file", "id": iid, "channels": ["global"]}]}
                )
            ),
        ]
    )
    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"fake": lambda _: next(replies)},
        enforce_min_gap=False,
        auto_commit=False,
    )
    assert out.status == "applied"
