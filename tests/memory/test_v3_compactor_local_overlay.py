"""Tests for omitting synced overlay in local selection/list_channels while keeping full wakes and tools."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

import agentkit.memory._compactor_context as ctx_mod
from agentkit.memory import (
    FileOp,
    HostConfig,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    SourcesConfig,
    ValidationError,
    format_channel,
    format_item,
    init_v3_pool,
    load_routing,
)
from agentkit.memory._compactor_context import load_pool_snapshot
from agentkit.memory._compactor_scheduler import (
    ChannelProgress,
    CompactorState,
    save_compactor_state,
)
from agentkit.memory._compactor_tool_state import CompactorToolContext
from agentkit.memory._compactor_tools import CompactorToolSession
from agentkit.memory._locks import sha256_bytes
from agentkit.memory._store import item_rel_path
from tests.memory._compactor_mcp_client import CompactorMcpClient
from tests.memory._support import (
    SMALL_DRAWERS,
    append_nocommit,
    compact,
    host_config,
    make_src,
    put,
)


def _setup_cross_pool_pair(
    tmp_path: Path,
    *,
    buffer_high: int = 10,
) -> tuple[Path, Path, Path, HostConfig, str, str, str, str]:
    synced, local, code = tmp_path / "synced", tmp_path / "local", tmp_path / "code"
    init_v3_pool(synced, Pool.SYNCED, checked_date="2026-12-02")
    init_v3_pool(local, Pool.LOCAL, checked_date="2026-12-02")
    cfg = host_config(
        tmp_path / "state",
        synced=synced,
        local=local,
        sources=SourcesConfig(repo_root=code),
        compactor={
            **SMALL_DRAWERS,
            "buffer_high": buffer_high,
            "patrol_interval_hours": 4.0,
            "min_gap_minutes": 0.0,
        },
    )
    state = cfg.paths.state_dir
    src_s1 = make_src(code, "s1.txt", "Synced rule v1\n")
    src_s2 = make_src(code, "s2.txt", "Synced rule v2\n")
    src_l1 = make_src(code, "l1.txt", "Local rule\n")
    s_1, _ = append_nocommit(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="k",
        summary="Synced v1",
        sources=(src_s1,),
        body="Synced v1 body.",
    )
    l_1, _ = append_nocommit(
        local,
        Pool.LOCAL,
        state_dir=state,
        keywords="k",
        summary="Local rule",
        sources=(src_l1,),
        body="Local rule body.",
        revises=(s_1,),
        synced_root=synced,
    )
    return synced, local, code, cfg, s_1, l_1, src_s1, src_s2


def _spy_synced_overlay(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Pool]]:
    synced_calls: list[tuple[str, Pool]] = []
    real_items = ctx_mod.load_pool_items
    real_routing = ctx_mod._load_pool_routing_unlocked

    def spy_items(pool_root: Path, pool: Pool):
        if pool is Pool.SYNCED:
            synced_calls.append(("items", pool))
        return real_items(pool_root, pool)

    def spy_routing(pool_root: Path, pool: Pool):
        if pool is Pool.SYNCED:
            synced_calls.append(("routing", pool))
        return real_routing(pool_root, pool)

    monkeypatch.setattr(ctx_mod, "load_pool_items", spy_items)
    monkeypatch.setattr(ctx_mod, "_load_pool_routing_unlocked", spy_routing)
    return synced_calls


def test_local_run_unit_selection_omits_synced_overlay_and_keeps_local_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, local, code, cfg, _s_1, _l_1, _src_s1, _src_s2 = _setup_cross_pool_pair(
        tmp_path, buffer_high=10
    )
    now = time.time()
    state = cfg.paths.state_dir
    save_compactor_state(
        state,
        Pool.LOCAL,
        CompactorState(last_run_at=now - 1200.0, last_patrol_at=now - 3600.0),
    )

    selection_calls: list[tuple[Pool, Path | None]] = []
    real_load = load_pool_snapshot

    def spy_compactor_load(
        pool_root: Path,
        pool: Pool,
        *,
        synced_root: Path | None,
        state_dir: Path,
    ):
        selection_calls.append((pool, synced_root))
        return real_load(pool_root, pool, synced_root=synced_root, state_dir=state_dir)

    monkeypatch.setattr(
        "agentkit.memory._compactor.load_pool_snapshot", spy_compactor_load
    )
    synced_calls = _spy_synced_overlay(monkeypatch)

    out = compact(
        synced,
        local,
        pool=Pool.LOCAL,
        config=cfg,
        mode="auto",
        enforce_min_gap=False,
        auto_commit=False,
        repo_root=code,
        now_fn=lambda: now,
    )
    assert out.status == "noop"
    assert selection_calls == [(Pool.LOCAL, None)]
    assert synced_calls == []

    bad_item = local / "v3" / "items" / "l-03k9ma10001.md"
    bad_item.write_text("not valid frontmatter\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        compact(
            synced,
            local,
            pool=Pool.LOCAL,
            config=cfg,
            mode="auto",
            enforce_min_gap=False,
            auto_commit=False,
            repo_root=code,
            now_fn=lambda: now,
        )
    bad_item.unlink()

    hazard = local / "v3" / "items" / "l-03k9ma10002.md"
    hazard.symlink_to(code / "l1.txt")
    with pytest.raises(ValidationError, match="filesystem hazard"):
        compact(
            synced,
            local,
            pool=Pool.LOCAL,
            config=cfg,
            mode="auto",
            enforce_min_gap=False,
            auto_commit=False,
            repo_root=code,
            now_fn=lambda: now,
        )


def test_local_list_channels_omits_synced_overlay_while_other_tools_keep_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, local, code, cfg, s_1, l_1, _src_s1, src_s2 = _setup_cross_pool_pair(
        tmp_path
    )
    state = cfg.paths.state_dir
    put(
        Pool.LOCAL,
        local,
        state,
        FileOp(
            rel_path="v3/channels/alpha.md",
            content=format_channel(
                "alpha", "Alpha channel", "matched", "2026-12-01", (), pool=Pool.LOCAL
            ).encode("utf-8"),
        ),
    )
    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(
            rel_path=f"v3/items/{s_1}.md",
            content=format_item(
                s_1,
                "k",
                "Synced v2",
                (src_s2,),
                "Synced v2 body.",
                as_of="2026-12-26",
            ).encode("utf-8"),
        ),
    )
    save_compactor_state(
        state,
        Pool.LOCAL,
        CompactorState(channels={"alpha": ChannelProgress(small_streak=2)}),
    )

    full_snap = load_pool_snapshot(
        local, Pool.LOCAL, synced_root=synced, state_dir=state
    )
    sess = CompactorToolSession(
        CompactorToolContext(
            pool=Pool.LOCAL.value,
            pool_root=str(local),
            synced_root=str(synced),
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
                for rel, raw in full_snap.before_files.items()
                if (sha := sha256_bytes(raw)) is not None
            },
            initial_seen_synced_revs={
                item_rel_path(iid): item.revision.sha256
                for iid, item in full_snap.synced_items.items()
            },
        )
    )

    tool_snap_calls: list[tuple[Pool, Path | None]] = []
    real_load = load_pool_snapshot

    def spy_tool_load(
        pool_root: Path,
        pool: Pool,
        *,
        synced_root: Path | None,
        state_dir: Path,
    ):
        tool_snap_calls.append((pool, synced_root))
        return real_load(pool_root, pool, synced_root=synced_root, state_dir=state_dir)

    monkeypatch.setattr(
        "agentkit.memory._compactor_tools.load_pool_snapshot", spy_tool_load
    )
    synced_calls = _spy_synced_overlay(monkeypatch)

    reply = sess.list_channels({})
    assert not reply.is_error
    payload = json.loads(reply.text)
    assert payload == {
        "pool": "local",
        "buffer_count": 1,
        "open_conflicts": 1,
        "channels": [
            {
                "slug": "global",
                "scan": "always",
                "count": 0,
                "checked": "2026-12-02",
                "small_streak": 0,
                "label": full_snap.routing.channels["global"].label,
            },
            {
                "slug": "alpha",
                "scan": "matched",
                "count": 0,
                "checked": "2026-12-01",
                "small_streak": 2,
                "label": "Alpha channel",
            },
        ],
    }
    assert tool_snap_calls == [(Pool.LOCAL, None)]
    assert synced_calls == []

    tool_snap_calls.clear()
    ch_reply = sess.read_channel({"slug": "__buffer__"})
    assert not ch_reply.is_error
    assert any(
        "partner_changed" in line for line in json.loads(ch_reply.text)["conflicts"]
    )
    assert tool_snap_calls == [(Pool.LOCAL, synced)]

    tool_snap_calls.clear()
    item_reply = sess.read_item({"id": s_1})
    assert not item_reply.is_error
    assert json.loads(item_reply.text)["summary"] == "Synced v2"
    assert tool_snap_calls == [(Pool.LOCAL, synced)]

    tool_snap_calls.clear()
    local_item_reply = sess.read_item({"id": l_1})
    assert not local_item_reply.is_error
    assert any(
        "partner_changed" in line
        for line in json.loads(local_item_reply.text)["conflicts"]
    )
    assert tool_snap_calls == [(Pool.LOCAL, synced)]

    tool_snap_calls.clear()
    apply_reply = sess.apply_operations({"operations": []})
    assert not apply_reply.is_error
    assert tool_snap_calls == [(Pool.LOCAL, synced)]
    assert ("items", Pool.SYNCED) in synced_calls
    assert ("routing", Pool.SYNCED) in synced_calls

    bad_item = local / "v3" / "items" / "l-03k9ma10001.md"
    bad_item.write_text("not valid frontmatter\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        sess.list_channels({})


def test_local_wake_and_tools_retain_full_synced_overlay_cas_and_h7(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, local, code, cfg, s_1, l_1, src_s1, src_s2 = _setup_cross_pool_pair(
        tmp_path, buffer_high=1
    )
    now = time.time()
    state = cfg.paths.state_dir
    save_compactor_state(
        state,
        Pool.LOCAL,
        CompactorState(last_run_at=now - 1200.0, last_patrol_at=now - 3600.0),
    )

    put(
        Pool.SYNCED,
        synced,
        state,
        FileOp(
            rel_path=f"v3/items/{s_1}.md",
            content=format_item(
                s_1,
                "k",
                "Synced v2",
                (src_s2,),
                "Updated synced rule before wake.",
                as_of="2026-12-26",
            ).encode("utf-8"),
        ),
    )

    selection_calls: list[Path | None] = []
    wake_calls: list[Path | None] = []
    real_load = load_pool_snapshot

    def spy_sel(
        pool_root: Path, pool: Pool, *, synced_root: Path | None, state_dir: Path
    ):
        selection_calls.append(synced_root)
        return real_load(pool_root, pool, synced_root=synced_root, state_dir=state_dir)

    def spy_wake(
        pool_root: Path, pool: Pool, *, synced_root: Path | None, state_dir: Path
    ):
        wake_calls.append(synced_root)
        return real_load(pool_root, pool, synced_root=synced_root, state_dir=state_dir)

    monkeypatch.setattr("agentkit.memory._compactor.load_pool_snapshot", spy_sel)
    monkeypatch.setattr("agentkit.memory._compactor_wake.load_pool_snapshot", spy_wake)

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        assert "partner_changed" in req.prompt
        with CompactorMcpClient(req.mcp_server) as mcp:
            listed = mcp.call("list_channels", {})
            assert not listed.is_error
            assert json.loads(listed.text)["open_conflicts"] == 1

            buf_page = mcp.call("read_channel", {"slug": "__buffer__"})
            assert not buf_page.is_error
            buf_payload = json.loads(buf_page.text)
            assert any("partner_changed" in line for line in buf_payload["conflicts"])

            read_s = mcp.call("read_item", {"id": s_1})
            assert not read_s.is_error
            assert json.loads(read_s.text)["summary"] == "Synced v2"

            assert not mcp.call("verify_source", {"ids": [l_1, s_1]}).is_error

            put(
                Pool.SYNCED,
                synced,
                state,
                FileOp(
                    rel_path=f"v3/items/{s_1}.md",
                    content=format_item(
                        s_1,
                        "k",
                        "Synced v3",
                        (src_s1,),
                        "Concurrent synced update during wake.",
                        as_of="2026-12-26",
                    ).encode("utf-8"),
                ),
            )
            blocked = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "resolve_conflict",
                            "id_a": l_1,
                            "id_b": s_1,
                            "action": "keep_b",
                        }
                    ]
                },
            )
            assert blocked.is_error and "synced CAS mismatch" in blocked.text

            read_s_v3 = mcp.call("read_item", {"id": s_1})
            assert not read_s_v3.is_error
            assert json.loads(read_s_v3.text)["summary"] == "Synced v3"
            assert not mcp.call("verify_source", {"ids": [s_1]}).is_error

            applied = mcp.call(
                "apply_operations",
                {
                    "operations": [
                        {
                            "op": "resolve_conflict",
                            "id_a": l_1,
                            "id_b": s_1,
                            "action": "dismiss",
                        },
                        {"op": "file", "id": l_1, "channels": ["global"]},
                    ]
                },
            )
            assert not applied.is_error, applied.text
        return OrganizerResult(reply="Completed local wake with full overlay.")

    out = compact(
        synced,
        local,
        pool=Pool.LOCAL,
        config=cfg,
        mode="auto",
        runner_override={"fake": _runner},
        enforce_min_gap=False,
        auto_commit=False,
        repo_root=code,
        now_fn=lambda: now,
    )
    assert out.status == "applied"
    assert selection_calls == [None]
    assert wake_calls and all(sr == synced for sr in wake_calls)
    assert load_routing(synced, local, state_dir=state).conflicts == ()
