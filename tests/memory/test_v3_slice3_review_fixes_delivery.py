"""Regression tests for Slice 3 review findings (delivery, replay, overflow, lifecycle)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from agentkit.memory import (
    CandidatePick,
    ConflictRecord,
    Pool,
    RedirectEntry,
    StoreLayout,
    check_read_freshness,
    encode_base32,
    format_conflicts_json,
    format_item,
    format_read_freshness,
    format_redirects,
    init_v3_pool,
    load_selector_snapshot,
    plan_delivery,
    plan_replay,
    read_item,
    replay_session,
)
from agentkit.memory._conflicts import partner_snapshot_from_item
from agentkit.memory._overflow import (
    commit_delivery,
    reconcile_delivered_receipts,
    record_pending_delivery,
)
from agentkit.memory._session_state import (
    _load_session_state,
    _locked_session,
    _session_path,
)
from agentkit.memory._store import load_item

SRC_A = "session:s-a@a1b2c3d4#L1-L5#sha:0123456789ab"
SRC_B = "session:s-b@b2c3d4e5#L10-L15#sha:abcdef012345"
TS = "2026-12-13T20:15:00Z"


def _sid(n: int) -> str:
    return f"s-03k9ma1{encode_base32(n, 4)}"


def _lid(n: int) -> str:
    return f"l-03k9ma1{encode_base32(n, 4)}"


def _write_item(
    pool_root: Path,
    item_id: str,
    *,
    keywords: str = "kw",
    summary: str = "Summary",
    body: str = "Body text.",
    as_of: str = "2026-12-13",
) -> tuple[Path, str]:
    pool = Pool.SYNCED if item_id.startswith("s-") else Pool.LOCAL
    init_v3_pool(pool_root, pool)
    raw = format_item(
        item_id, keywords, summary, [SRC_A], body, as_of=as_of, recorded_at=TS
    )
    path = pool_root / "v3" / "items" / f"{item_id}.md"
    path.write_text(raw, encoding="utf-8")
    return path, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def test_i03_plan_replay_redirect_metadata_is_deterministic_and_takes_max(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    s_old1, s_old2, s_tgt, s_mid = _sid(1), _sid(2), _sid(3), _sid(4)
    _write_item(synced, s_tgt, summary="Merged live target")
    _write_item(synced, s_mid, summary="Mid-grade item")
    (synced / "v3" / "redirects.tsv").write_text(
        format_redirects(
            [
                RedirectEntry(old_id=s_old1, new_ids=(s_tgt,), date="2026-12-13"),
                RedirectEntry(old_id=s_old2, new_ids=(s_tgt,), date="2026-12-13"),
            ]
        ),
        encoding="utf-8",
    )
    snap = load_selector_snapshot(
        StoreLayout(synced=synced), state_dir=state, include_all=True
    )

    # Order A vs Order B: both must pick max((1, 2), (3, 1)) == (3, 1) -> s_tgt before s_mid.
    meta_a = {
        s_old1: {"grade": 1, "round": 2},
        s_old2: {"grade": 3, "round": 1},
        s_mid: {"grade": 2, "round": 5},
    }
    meta_b = {
        s_old2: {"grade": 3, "round": 1},
        s_old1: {"grade": 1, "round": 2},
        s_mid: {"grade": 2, "round": 5},
    }
    p_a = plan_replay(
        snap,
        session_id="s-i03",
        injected=meta_a,
        read_map={},
        pending_deliveries={},
        overflow_token="1111aaaa",
    )
    p_b = plan_replay(
        snap,
        session_id="s-i03",
        injected=meta_b,
        read_map={},
        pending_deliveries={},
        overflow_token="1111aaaa",
    )
    assert [m.id for m in p_a.replayed_items] == [s_tgt, s_mid]
    assert [m.grade for m in p_a.replayed_items] == [3, 2]
    assert p_a.text == p_b.text


def test_i04_empty_replay_clears_seen_conflicts_and_deferred(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    with _locked_session(state, "sess-i04") as st:
        st.seen_conflicts["conflict:a,b"] = {"state_hash": "deadbeef", "round": 3}
        st.deferred = {"round": 3, "items": [{"id": _sid(1), "grade": 2}]}

    plan = replay_session(synced, None, session="sess-i04", state_dir=state)
    assert plan.text == ""
    after = _load_session_state(_session_path(state, "sess-i04"))
    assert after.seen_conflicts == {}
    assert after.injected == {}
    assert after.deferred == {}


def test_i06_late_receipt_cannot_clobber_newer_state_or_revive_deferrals(
    tmp_path: Path,
) -> None:
    state = tmp_path / "state"
    s1, s_def = _sid(1), _sid(2)
    # Token "ffffffff" is older (round 2), token "00000001" is newer (round 5).
    record_pending_delivery(
        state,
        "sess-i06",
        "ffffffff",
        target_round=2,
        items=[{"id": s1, "line_hash": "old-hash", "grade": 1}],
        seen_conflicts={"conflict:x": "old-chash"},
        deferred=[{"id": s_def, "grade": 3}],
    )
    record_pending_delivery(
        state,
        "sess-i06",
        "00000001",
        target_round=5,
        items=[{"id": s1, "line_hash": "new-hash", "grade": 3}],
        seen_conflicts={"conflict:x": "new-chash"},
        deferred=[],
    )
    # Apply newer first, then late older receipt.
    commit_delivery(state, "sess-i06", "00000001")
    commit_delivery(state, "sess-i06", "ffffffff")
    st = _load_session_state(_session_path(state, "sess-i06"))
    assert st.round == 5
    assert st.injected[s1] == {
        "round": 5,
        "line_hash": "new-hash",
        "grade": 3,
        "seq": 1,
    }
    assert st.seen_conflicts["conflict:x"] == {"state_hash": "new-chash", "round": 5}
    assert st.deferred == {}

    # Concurrent reconcile of both tokens must also apply round 2 before round 5.
    record_pending_delivery(
        state,
        "sess-i06b",
        "ffffffff",
        target_round=2,
        items=[{"id": s1, "line_hash": "old-hash", "grade": 1}],
        seen_conflicts={"conflict:x": "old-chash"},
        deferred=[{"id": s_def, "grade": 3}],
    )
    record_pending_delivery(
        state,
        "sess-i06b",
        "00000001",
        target_round=5,
        items=[{"id": s1, "line_hash": "new-hash", "grade": 3}],
        seen_conflicts={"conflict:x": "new-chash"},
        deferred=[],
    )
    reconcile_delivered_receipts(state, "sess-i06b", ["00000001", "ffffffff"])
    st_b = _load_session_state(_session_path(state, "sess-i06b"))
    assert st_b.injected[s1]["line_hash"] == "new-hash"
    assert st_b.seen_conflicts["conflict:x"]["state_hash"] == "new-chash"
    assert st_b.deferred == {}


def test_i07_pending_delivery_eviction_removes_oldest_not_smallest_token(
    tmp_path: Path,
) -> None:
    state = tmp_path / "state"
    s1 = _sid(1)
    # Insert oldest entry with lexicographically LARGE token "ffffffff".
    record_pending_delivery(
        state,
        "sess-i07",
        "ffffffff",
        target_round=1,
        items=[{"id": s1, "line_hash": "h", "grade": 2}],
        seen_conflicts={},
        deferred=[],
    )
    # Insert 32 newer entries with smaller hex tokens "00000000".."0000001f".
    for idx in range(32):
        record_pending_delivery(
            state,
            "sess-i07",
            f"{idx:08x}",
            target_round=idx + 2,
            items=[{"id": s1, "line_hash": "h", "grade": 2}],
            seen_conflicts={},
            deferred=[],
        )
    st = _load_session_state(_session_path(state, "sess-i07"))
    assert len(st.pending_deliveries) == 32
    assert "ffffffff" not in st.pending_deliveries
    assert "00000000" in st.pending_deliveries


def test_i08_deferred_item_resolves_redirect_between_rounds(tmp_path: Path) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    s_old, s_new, s_other = _sid(1), _sid(2), _sid(3)
    _write_item(synced, s_new, summary="Redirected target")
    _write_item(synced, s_other, summary="Normal pick")
    (synced / "v3" / "redirects.tsv").write_text(
        format_redirects(
            [RedirectEntry(old_id=s_old, new_ids=(s_new,), date="2026-12-13")]
        ),
        encoding="utf-8",
    )
    snap = load_selector_snapshot(
        StoreLayout(synced=synced),
        state_dir=state,
        extra_item_ids=[s_old],
        include_wave0=True,
    )
    plan = plan_delivery(
        [CandidatePick(id=s_other, grade=2, source_key="global", source_rank=0)],
        snap,
        session_id="sess-i08",
        session_round=3,
        injected={},
        read_map={},
        seen_conflicts={},
        deferred={"round": 3, "items": [{"id": s_old, "grade": 2}]},
        turn_key="t08",
        overflow_token="12345678",
    )
    assert [m.id for m in plan.delivered_items] == [s_new, s_other]


def test_i10_i16_changed_read_item_delivered_once_and_legacy_injected_resurfaces(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    s_read, s_legacy = _sid(1), _sid(2)
    _, rev1 = _write_item(synced, s_read, summary="Same summary", body="Old body.")
    _write_item(synced, s_legacy, summary="Legacy item")
    snap_v1 = load_selector_snapshot(
        StoreLayout(synced=synced), state_dir=state, include_wave0=True
    )
    lh_v1 = snap_v1.items[s_read].line_hash

    # Body-only edit changes rev AND line_hash.
    _write_item(synced, s_read, summary="Same summary", body="New updated body.")
    snap_v2 = load_selector_snapshot(
        StoreLayout(synced=synced), state_dir=state, include_wave0=True
    )
    lh_v2 = snap_v2.items[s_read].line_hash
    assert lh_v2 != lh_v1

    read_map = {s_read: {"sha256": rev1, "mtime_ns": 0, "size": 1, "read_seq": 1}}
    # Round 2: delivered once despite stale read_map.
    p2 = plan_delivery(
        [CandidatePick(id=s_read, grade=3, source_key="buffer", source_rank=0)],
        snap_v2,
        session_id="sess-i16",
        session_round=1,
        injected={s_read: {"round": 1, "line_hash": lh_v1, "grade": 2}},
        read_map=read_map,
        seen_conflicts={},
        deferred={},
        turn_key="r2",
        overflow_token="aaaa0002",
    )
    assert [m.id for m in p2.delivered_items] == [s_read]

    p3 = plan_delivery(
        [CandidatePick(id=s_read, grade=3, source_key="buffer", source_rank=0)],
        snap_v2,
        session_id="sess-i16",
        session_round=2,
        injected={s_read: {"round": 2, "line_hash": lh_v2, "grade": 3}},
        read_map=read_map,
        seen_conflicts={},
        deferred={},
        turn_key="r3",
        overflow_token="aaaa0003",
    )
    assert p3.text == ""

    p_leg_11 = plan_delivery(
        [CandidatePick(id=s_legacy, grade=2, source_key="buffer", source_rank=0)],
        snap_v2,
        session_id="sess-i10",
        session_round=10,
        injected={s_legacy: {}},
        read_map={},
        seen_conflicts={},
        deferred={},
        turn_key="l11",
        overflow_token="aaaa0011",
    )
    assert p_leg_11.text == ""

    p_leg_12 = plan_delivery(
        [CandidatePick(id=s_legacy, grade=2, source_key="buffer", source_rank=0)],
        snap_v2,
        session_id="sess-i10",
        session_round=11,
        injected={s_legacy: {}},
        read_map={},
        seen_conflicts={},
        deferred={},
        turn_key="l12",
        overflow_token="aaaa0012",
    )
    assert [m.id for m in p_leg_12.delivered_items] == [s_legacy]


def test_i14_orphaned_conflict_member_preserved_in_replay_and_delivery(
    tmp_path: Path,
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    s_orph, l1 = _sid(1), _lid(1)
    p_s, rev_s = _write_item(synced, s_orph, summary="Orphaned synced claim")
    _, rev_l = _write_item(local, l1, summary="Local claim")
    snap_s = partner_snapshot_from_item(load_item(p_s, pool=Pool.SYNCED))
    (local / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [
                ConflictRecord(
                    id_a=l1,
                    id_b=s_orph,
                    rev_a=rev_l,
                    rev_b=rev_s,
                    noted_at=TS,
                    partner_snapshot=snap_s,
                )
            ]
        ),
        encoding="utf-8",
    )
    # Delete synced item without redirect -> orphaned_synced_partner.
    p_s.unlink()
    snap = load_selector_snapshot(
        StoreLayout(synced=synced, local=local), state_dir=state, include_wave0=True
    )

    # Only the orphaned ID is in injected -> replay must still surface its conflict group!
    rp = plan_replay(
        snap,
        session_id="sess-i14",
        injected={s_orph: {"grade": 2, "round": 1}},
        read_map={},
        pending_deliveries={},
        overflow_token="11223344",
    )
    assert "[CONFLICT" in rp.text
    assert "Orphaned synced claim" in rp.text
    assert l1 in rp.text

    dp = plan_delivery(
        [CandidatePick(id=s_orph, grade=3, source_key="buffer", source_rank=0)],
        snap,
        session_id="sess-i14b",
        session_round=0,
        injected={},
        read_map={},
        seen_conflicts={},
        deferred={},
        turn_key="k14",
        overflow_token="55667788",
    )
    assert "[CONFLICT" in dp.text and "Orphaned synced claim" in dp.text


def test_i19_oversized_redirect_does_not_block_later_redirects(tmp_path: Path) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    s_big, s_small = _sid(1), _sid(2)
    many_targets = tuple(_sid(10 + i) for i in range(40))
    s_ok_target = _sid(99)
    p_big, _ = _write_item(synced, s_big, summary="Big redirect source")
    p_small, _ = _write_item(synced, s_small, summary="Small redirect source")
    for tid in (*many_targets, s_ok_target):
        _write_item(synced, tid, summary="Target")
    read_item(synced, None, s_big, session="sess-i19", state_dir=state)
    read_item(synced, None, s_small, session="sess-i19", state_dir=state)
    p_big.unlink()
    p_small.unlink()
    (synced / "v3" / "redirects.tsv").write_text(
        format_redirects(
            [
                RedirectEntry(old_id=s_big, new_ids=many_targets, date="2026-12-13"),
                RedirectEntry(
                    old_id=s_small, new_ids=(s_ok_target,), date="2026-12-13"
                ),
            ]
        ),
        encoding="utf-8",
    )

    f = check_read_freshness(
        synced, None, session="sess-i19", state_dir=state, max_chars=260
    )
    assert f.redirected_read == ((s_small, (s_ok_target,)),)
    assert len(format_read_freshness(f)) <= 260


def test_i29_delivery_and_replay_strictly_obey_tiny_max_chars(tmp_path: Path) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    s1 = _sid(1)
    _write_item(synced, s1, summary="Normal item")
    snap = load_selector_snapshot(
        StoreLayout(synced=synced), state_dir=state, include_wave0=True
    )

    for limit in (0, 25, 80, 120):
        dp = plan_delivery(
            [CandidatePick(id=s1, grade=3, source_key="buffer", source_rank=0)],
            snap,
            session_id="sess-i29",
            session_round=0,
            injected={},
            read_map={},
            seen_conflicts={},
            deferred={},
            turn_key="k29",
            overflow_token="deadbeef",
            max_chars=limit,
        )
        assert len(dp.text) <= limit

        rp = plan_replay(
            snap,
            session_id="sess-i29",
            injected={s1: {"grade": 3, "round": 1}},
            read_map={},
            pending_deliveries={},
            overflow_token="deadbeef",
            max_chars=limit,
        )
        assert len(rp.text) <= limit
