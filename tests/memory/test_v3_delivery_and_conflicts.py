"""Tests for v3 conflict-aware delivery, R3 snapshots, R8 resurfacing, and grade filtering."""

from __future__ import annotations

import hashlib
from pathlib import Path

from agentkit.memory import (
    MIN_DELIVERY_GRADE,
    CandidatePick,
    ConflictRecord,
    Pool,
    RedirectEntry,
    StoreLayout,
    canonical_conflict_pair,
    format_conflicts_json,
    format_item,
    format_redirects,
    init_v3_pool,
    load_selector_snapshot,
    plan_delivery,
)
from agentkit.memory._conflicts import partner_snapshot_from_item
from agentkit.memory._ids import item_sort_key
from agentkit.memory._selector_snapshot import (
    build_conflict_groups,
    format_conflict_group,
)
from agentkit.memory._store import load_item
from tests.memory._support import local_id, synced_id, write_channel

SRC_A = "session:s-a@a1b2c3d4#L1-L5#sha:0123456789ab"
SRC_B = "session:s-b@b2c3d4e5#L10-L15#sha:abcdef012345"
SRC_C = "session:s-c@c3d4e5f6#L20-L25#sha:112233445566"
TS = "2026-12-13T20:15:00Z"


def _write_item(
    pool_root: Path,
    item_id: str,
    *,
    keywords: str = "rule, test",
    summary: str = "Summary text",
    body: str = "Durable fact body.",
    as_of: str = "2026-12-13",
    sources: tuple[str, ...] = (SRC_A,),
) -> tuple[Path, str]:
    pool = Pool.SYNCED if item_id.startswith("s-") else Pool.LOCAL
    init_v3_pool(pool_root, pool)
    raw = format_item(
        item_id,
        keywords,
        summary,
        list(sources),
        body,
        as_of=as_of,
        recorded_at=TS,
    )
    path = pool_root / "v3" / "items" / f"{item_id}.md"
    path.write_text(raw, encoding="utf-8")
    return path, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def test_conflict_first_expansion_surfaces_unopened_partner_and_overrides_read(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    s1, s2 = synced_id(1), synced_id(2)
    _, rev1 = _write_item(
        synced, s1, body="Body A.", as_of="2026-11-01", sources=(SRC_A,)
    )
    _, rev2 = _write_item(
        synced, s2, body="Body B.", as_of="2026-12-13", sources=(SRC_B,)
    )
    write_channel(synced, "global", "Global", [], scan="always")
    write_channel(synced, "unopened-ops", "Ops", [s1], scan="matched")
    id_a, id_b = canonical_conflict_pair(s1, s2)
    (synced / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [ConflictRecord(id_a=id_a, id_b=id_b, rev_a=rev1, rev_b=rev2, noted_at=TS)]
        ),
        encoding="utf-8",
    )

    snap = load_selector_snapshot(StoreLayout(synced=synced), state_dir=state)
    assert s1 in snap.items and s2 in snap.items

    # Even if BOTH sides were already read, a new conflict must surface immediately (R8).
    read_map = {
        s1: {"sha256": rev1, "read_seq": 1},
        s2: {"sha256": rev2, "read_seq": 2},
    }
    plan1 = plan_delivery(
        [CandidatePick(id=s2, grade=8)],
        snap,
        session_id="sess-c1",
        session_round=0,
        injected={s1: {}, s2: {}},
        read_map=read_map,
        seen_conflicts={},
    )
    assert "[CONFLICT" in plan1.chunks[0].text
    assert s1 in plan1.chunks[0].text and s2 in plan1.chunks[0].text
    assert "Body A." in plan1.chunks[0].text and "Body B." in plan1.chunks[0].text
    assert SRC_A in plan1.chunks[0].text and SRC_B in plan1.chunks[0].text
    assert "agentkit memory source show" in plan1.chunks[0].text
    assert len(plan1.chunks[0].delivered_conflicts) == 1
    cg_key, cg_hash = next(iter(plan1.chunks[0].delivered_conflicts.items()))

    seen_c = {cg_key: {"state_hash": cg_hash, "round": 1}}
    plan2 = plan_delivery(
        [CandidatePick(id=s2, grade=8)],
        snap,
        session_id="sess-c1",
        session_round=1,
        injected={s1: {}, s2: {}},
        read_map=read_map,
        seen_conflicts=seen_c,
    )
    assert plan2.chunks == ()

    plan13 = plan_delivery(
        [CandidatePick(id=s2, grade=8)],
        snap,
        session_id="sess-c1",
        session_round=12,
        injected={s1: {}, s2: {}},
        read_map=read_map,
        seen_conflicts=seen_c,
    )
    assert (
        "[CONFLICT" in plan13.chunks[0].text
        and s1 in plan13.chunks[0].text
        and s2 in plan13.chunks[0].text
    )


def test_large_conflict_group_is_split_into_whole_pairs_across_posts(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    ids = [synced_id(n) for n in range(1, 122)]
    revs = {
        iid: _write_item(synced, iid, summary=f"规则 {iid} " + "说明" * 40)[1]
        for iid in ids
    }
    hub, *others, single = ids
    (synced / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [
                ConflictRecord(
                    id_a=hub, id_b=iid, rev_a=revs[hub], rev_b=revs[iid], noted_at=TS
                )
                for iid in others
            ]
        ),
        encoding="utf-8",
    )
    plan = plan_delivery(
        [
            CandidatePick(id=hub, grade=8),
            CandidatePick(id=single, grade=5),
        ],
        load_selector_snapshot(StoreLayout(synced=synced), state_dir=state),
        session_id="sess-big-conflict",
        session_round=0,
        injected={},
        read_map={},
        seen_conflicts={},
    )
    assert len(plan.chunks) >= 3
    for chunk in plan.chunks:
        assert len(chunk.text.encode("utf-16-le")) // 2 <= 8500
        assert len(chunk.text.encode("utf-8")) <= 60_000
        # Each part shows both sides of its conflicts.
        assert "[CONFLICT" in chunk.text and hub in chunk.text
        assert [i for i in ids if i in chunk.text] == sorted(
            m.id for m in chunk.delivered_items
        )
    delivered = {m.id for chunk in plan.chunks for m in chunk.delivered_items}
    assert delivered == set(ids)
    # The group counts as shown only when its last part arrives.
    assert [len(c.delivered_conflicts) for c in plan.chunks] == [
        *([0] * (len(plan.chunks) - 1)),
        1,
    ]


def test_r3_cross_pool_conflict_preserves_snapshot_on_redirect_change_and_orphan(
    tmp_path: Path,
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    s_old, s_new, l1 = synced_id(1), synced_id(2), local_id(1)
    p_s_old, rev_s = _write_item(
        synced, s_old, summary="Original synced claim", sources=(SRC_A,)
    )
    _, rev_l = _write_item(local, l1, summary="Local override claim", sources=(SRC_B,))
    snap_s = partner_snapshot_from_item(load_item(p_s_old, pool=Pool.SYNCED))

    (local / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [
                ConflictRecord(
                    id_a=l1,
                    id_b=s_old,
                    rev_a=rev_l,
                    rev_b=rev_s,
                    noted_at=TS,
                    partner_snapshot=snap_s,
                )
            ]
        ),
        encoding="utf-8",
    )

    # Case 1: synced partner mutated in-place -> partner_changed warning + preserved snapshot
    _write_item(synced, s_old, summary="Mutated synced claim", sources=(SRC_A,))
    snap1 = load_selector_snapshot(
        StoreLayout(synced=synced, local=local), state_dir=state
    )
    plan_chg = plan_delivery(
        [CandidatePick(id=l1, grade=8)],
        snap1,
        session_id="s-r3",
        session_round=0,
        injected={},
        read_map={},
        seen_conflicts={},
    )
    assert "partner changed" in plan_chg.chunks[0].text
    assert "Original synced claim" in plan_chg.chunks[0].text
    assert "Mutated synced claim" in plan_chg.chunks[0].text

    p_s_old.unlink()
    _write_item(synced, s_new, summary="Merged synced target", sources=(SRC_A,))
    (synced / "v3" / "redirects.tsv").write_text(
        format_redirects(
            [RedirectEntry(old_id=s_old, new_ids=(s_new,), date="2026-12-13")]
        ),
        encoding="utf-8",
    )
    snap2 = load_selector_snapshot(
        StoreLayout(synced=synced, local=local), state_dir=state
    )
    plan_red = plan_delivery(
        [CandidatePick(id=l1, grade=8)],
        snap2,
        session_id="s-r3",
        session_round=0,
        injected={},
        read_map={},
        seen_conflicts={},
    )
    assert f"redirected -> {s_new}" in plan_red.chunks[0].text
    assert "Original synced claim" in plan_red.chunks[0].text
    assert "Merged synced target" in plan_red.chunks[0].text

    (synced / "v3" / "redirects.tsv").write_text("", encoding="utf-8")
    snap3 = load_selector_snapshot(
        StoreLayout(synced=synced, local=local), state_dir=state
    )
    plan_orph = plan_delivery(
        [CandidatePick(id=l1, grade=8)],
        snap3,
        session_id="s-r3",
        session_round=0,
        injected={},
        read_map={},
        seen_conflicts={},
    )
    assert "orphaned synced partner" in plan_orph.chunks[0].text
    assert "Original synced claim" in plan_orph.chunks[0].text


def test_low_grades_are_dropped_while_conflicts_deliver_untruncated(
    tmp_path: Path,
) -> None:
    assert MIN_DELIVERY_GRADE == 3
    synced, state = tmp_path / "synced", tmp_path / "state"
    s1, s2, s3, s4 = synced_id(1), synced_id(2), synced_id(3), synced_id(4)
    _, r1 = _write_item(
        synced, s1, keywords="k1 " * 20, summary="Conflict side A " + "a" * 100
    )
    _, r2 = _write_item(
        synced, s2, keywords="k2 " * 20, summary="Conflict side B " + "b" * 100
    )
    _write_item(synced, s3, keywords="bg", summary="Low grade item")
    _write_item(synced, s4, keywords="rel", summary="Useful item")
    id_a, id_b = canonical_conflict_pair(s1, s2)
    (synced / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [ConflictRecord(id_a=id_a, id_b=id_b, rev_a=r1, rev_b=r2, noted_at=TS)]
        ),
        encoding="utf-8",
    )
    snap = load_selector_snapshot(StoreLayout(synced=synced), state_dir=state)

    plan_only_g1 = plan_delivery(
        [
            CandidatePick(id=s1, grade=2),
            CandidatePick(id=s3, grade=2),
        ],
        snap,
        session_id="sess-g1",
        session_round=0,
        injected={},
        read_map={},
        seen_conflicts={},
    )
    assert plan_only_g1.chunks == ()
    plan_mixed = plan_delivery(
        [
            CandidatePick(id=s1, grade=8),
            CandidatePick(id=s3, grade=2),
            CandidatePick(id=s4, grade=2),
            CandidatePick(id=s4, grade=3),
        ],
        snap,
        session_id="sess-g2",
        session_round=0,
        injected={},
        read_map={},
        seen_conflicts={},
    )
    assert "[CONFLICT" in plan_mixed.chunks[0].text
    assert s1 in plan_mixed.chunks[0].text and s2 in plan_mixed.chunks[0].text
    assert s4 in plan_mixed.chunks[0].text
    assert s3 not in plan_mixed.chunks[0].text
    assert [m.id for m in plan_mixed.chunks[0].delivered_items] == [s1, s2, s4]


def test_12_round_resurfacing_and_read_suppression(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    s1, s2 = synced_id(1), synced_id(2)
    _write_item(synced, s1, summary="Unread item")
    _, r2 = _write_item(synced, s2, summary="Read item")
    snap = load_selector_snapshot(StoreLayout(synced=synced), state_dir=state)
    lh1 = snap.items[s1].line_hash

    injected = {s1: {"round": 1, "line_hash": lh1}, s2: {}}
    read_map = {s2: {"sha256": r2, "read_seq": 1}}

    p11 = plan_delivery(
        [
            CandidatePick(id=s1, grade=5),
            CandidatePick(id=s2, grade=8),
        ],
        snap,
        session_id="sess-res",
        session_round=11,
        injected=injected,
        read_map=read_map,
        seen_conflicts={},
    )
    assert p11.chunks == ()

    p12 = plan_delivery(
        [
            CandidatePick(id=s1, grade=5),
            CandidatePick(id=s2, grade=8),
        ],
        snap,
        session_id="sess-res",
        session_round=12,
        injected=injected,
        read_map=read_map,
        seen_conflicts={},
    )
    assert [m.id for m in p12.chunks[0].delivered_items] == [s1]


def test_single_redirected_conflict_record_splits_across_posts(
    tmp_path: Path,
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    l1, s_old = local_id(1), synced_id(1)
    targets = [synced_id(n) for n in range(2, 87)]
    p_old, rev_old = _write_item(
        synced, s_old, summary="Original broad synced rule", sources=(SRC_A,)
    )
    _, rev_l = _write_item(local, l1, summary="Local override rule", sources=(SRC_B,))
    snap_old = partner_snapshot_from_item(load_item(p_old, pool=Pool.SYNCED))
    (local / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [
                ConflictRecord(
                    id_a=l1,
                    id_b=s_old,
                    rev_a=rev_l,
                    rev_b=rev_old,
                    noted_at=TS,
                    partner_snapshot=snap_old,
                )
            ]
        ),
        encoding="utf-8",
    )
    p_old.unlink()
    for tid in targets:
        _write_item(
            synced,
            tid,
            summary=f"Split synced rule {tid}",
            body=f"Detailed body for {tid}: " + ("x" * 740),
            sources=(SRC_A,),
        )
    (synced / "v3" / "redirects.tsv").write_text(
        format_redirects(
            [RedirectEntry(old_id=s_old, new_ids=tuple(targets), date="2026-12-13")]
        ),
        encoding="utf-8",
    )

    snap = load_selector_snapshot(
        StoreLayout(synced=synced, local=local), state_dir=state
    )
    full_group = build_conflict_groups(snap.routing, snap.items)[l1]
    unsplit = format_conflict_group(full_group, snap.items)
    assert len(unsplit.encode("utf-16-le")) // 2 > 8500
    assert len(unsplit.encode("utf-8")) > 65_536

    plan = plan_delivery(
        [CandidatePick(id=l1, grade=8)],
        snap,
        session_id="sess-redir-split",
        session_round=0,
        injected={},
        read_map={},
        seen_conflicts={},
    )
    assert len(plan.chunks) >= 2
    live_ids = [l1, *targets]
    for chunk in plan.chunks:
        assert len(chunk.text.encode("utf-16-le")) // 2 <= 8500
        assert len(chunk.text.encode("utf-8")) <= 60_000
        assert "[CONFLICT" in chunk.text
        assert l1 in chunk.text and s_old in chunk.text
        assert "redirected ->" in chunk.text
        assert sorted((i for i in live_ids if i in chunk.text), key=item_sort_key) == [
            m.id for m in chunk.delivered_items
        ]
    delivered = {m.id for chunk in plan.chunks for m in chunk.delivered_items}
    assert delivered == set(live_ids)
    assert [len(c.delivered_conflicts) for c in plan.chunks] == [
        *([0] * (len(plan.chunks) - 1)),
        1,
    ]
    cg_key, cg_hash = next(iter(plan.chunks[-1].delivered_conflicts.items()))
    suppressed = plan_delivery(
        [CandidatePick(id=l1, grade=8)],
        snap,
        session_id="sess-redir-split",
        session_round=1,
        injected={
            m.id: {"round": 1, "line_hash": m.line_hash}
            for c in plan.chunks
            for m in c.delivered_items
        },
        read_map={},
        seen_conflicts={cg_key: {"state_hash": cg_hash, "round": 1}},
    )
    assert suppressed.chunks == ()


def test_partner_changed_conflict_includes_current_live_sources(
    tmp_path: Path,
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    s1, l1 = synced_id(1), local_id(1)
    p_s1, rev_s = _write_item(
        synced, s1, summary="Original synced claim", body="Old body.", sources=(SRC_A,)
    )
    _, rev_l = _write_item(local, l1, summary="Local claim", sources=(SRC_B,))
    snap_s = partner_snapshot_from_item(load_item(p_s1, pool=Pool.SYNCED))
    (local / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [
                ConflictRecord(
                    id_a=l1,
                    id_b=s1,
                    rev_a=rev_l,
                    rev_b=rev_s,
                    noted_at=TS,
                    partner_snapshot=snap_s,
                )
            ]
        ),
        encoding="utf-8",
    )

    _write_item(
        synced,
        s1,
        summary="Updated synced claim",
        body="Updated body.",
        sources=(SRC_C,),
    )
    snap = load_selector_snapshot(
        StoreLayout(synced=synced, local=local), state_dir=state
    )
    plan = plan_delivery(
        [CandidatePick(id=l1, grade=8)],
        snap,
        session_id="sess-partner-sources",
        session_round=0,
        injected={},
        read_map={},
        seen_conflicts={},
    )
    text = plan.chunks[0].text
    assert SRC_A in text
    assert SRC_B in text
    assert SRC_C in text
    current_lines = [line for line in text.splitlines() if "(current live " in line]
    assert len(current_lines) == 1
    assert "Updated body." in current_lines[0]
    assert SRC_C in current_lines[0]
