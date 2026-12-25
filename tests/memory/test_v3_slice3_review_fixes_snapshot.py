"""Regression tests for Slice 3 snapshot, conflict rendering, and replay fixes."""

from __future__ import annotations

from pathlib import Path

from agentkit.memory import (
    CandidatePick,
    ConflictRecord,
    Pool,
    RedirectEntry,
    StoreLayout,
    format_conflicts_json,
    format_redirects,
    load_selector_snapshot,
    plan_delivery,
)
from agentkit.memory._conflicts import partner_snapshot_from_item
from agentkit.memory._selector_snapshot import extend_selector_snapshot
from agentkit.memory._store import load_item
from tests.memory._support import local_id, synced_id, write_channel, write_item

SRC_A = "session:s-a@a1b2c3d4#L1-L5#sha:0123456789ab"
TS = "2026-12-13T20:15:00Z"


def test_i18_multi_local_conflict_preserves_warnings_and_local_only_renders_snapshot(
    tmp_path: Path,
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    s1, l1, l2 = synced_id(1), local_id(1), local_id(2)
    p_s1, rev_s_v1 = write_item(synced, s1, summary="Synced v1 claim")
    snap_v1 = partner_snapshot_from_item(load_item(p_s1, pool=Pool.SYNCED))
    _, rev_l1 = write_item(local, l1, summary="Local 1 claim")
    _, rev_s_v2 = write_item(synced, s1, summary="Synced v2 claim")
    snap_v2 = partner_snapshot_from_item(load_item(p_s1, pool=Pool.SYNCED))
    _, rev_l2 = write_item(local, l2, summary="Local 2 claim")

    (local / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [
                ConflictRecord(
                    id_a=l1,
                    id_b=s1,
                    rev_a=rev_l1,
                    rev_b=rev_s_v1,
                    noted_at=TS,
                    partner_snapshot=snap_v1,
                ),
                ConflictRecord(
                    id_a=l2,
                    id_b=s1,
                    rev_a=rev_l2,
                    rev_b=rev_s_v2,
                    noted_at=TS,
                    partner_snapshot=snap_v2,
                ),
            ]
        ),
        encoding="utf-8",
    )

    snap_both = load_selector_snapshot(
        StoreLayout(synced=synced, local=local), state_dir=state
    )
    plan_both = plan_delivery(
        [CandidatePick(id=l1, grade=3, source_key="buffer", source_rank=0)],
        snap_both,
        session_id="s-i18a",
        session_round=0,
        injected={},
        read_map={},
        seen_conflicts={},
        turn_key="k1",
    )
    assert "partner changed" in plan_both.chunks[0].text
    assert "Synced v1 claim" in plan_both.chunks[0].text
    assert "Synced v2 claim" in plan_both.chunks[0].text

    snap_local = load_selector_snapshot(StoreLayout(local=local), state_dir=state)
    plan_local = plan_delivery(
        [CandidatePick(id=l1, grade=3, source_key="buffer", source_rank=0)],
        snap_local,
        session_id="s-i18b",
        session_round=0,
        injected={},
        read_map={},
        seen_conflicts={},
        turn_key="k2",
    )
    assert "synced pool unavailable; preserved snapshot" in plan_local.chunks[0].text
    assert "Synced v1 claim" in plan_local.chunks[0].text
    assert "[unavailable" not in plan_local.chunks[0].text


def test_i28_extend_selector_snapshot_reloads_wave0_items_consistently(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    s_mod, s_red, s_tgt, s_ch = synced_id(1), synced_id(2), synced_id(3), synced_id(4)
    write_item(synced, s_mod, summary="Old summary")
    p_red, _ = write_item(synced, s_red, summary="Will redirect")
    write_item(synced, s_ch, summary="Matched item")
    write_channel(synced, "backend", "Backend", [s_ch], scan="matched")

    snap0 = load_selector_snapshot(StoreLayout(synced=synced), state_dir=state)
    assert snap0.items[s_mod].is_buffer is True
    assert s_red in snap0.items

    write_item(synced, s_mod, summary="Fresh summary")
    write_channel(synced, "backend", "Backend", [s_ch, s_mod], scan="matched")
    p_red.unlink()
    write_item(synced, s_tgt, summary="Redirect target")
    (synced / "v3" / "redirects.tsv").write_text(
        format_redirects(
            [RedirectEntry(old_id=s_red, new_ids=(s_tgt,), date="2026-12-13")]
        ),
        encoding="utf-8",
    )

    snap1 = extend_selector_snapshot(
        snap0, StoreLayout(synced=synced), state_dir=state, channel_slugs=("backend",)
    )
    assert snap1.items[s_mod].summary == "Fresh summary"
    assert snap1.items[s_mod].is_buffer is False
    assert s_red not in snap1.items
    assert s_tgt in snap1.items
    assert s_ch in snap1.items
