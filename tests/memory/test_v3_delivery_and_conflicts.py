"""Tests for v3 conflict-aware delivery, R3 snapshots, R8 resurfacing, fair ranking, and overflow CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from agentkit.memory import (
    CandidatePick,
    ConflictRecord,
    Pool,
    RedirectEntry,
    StoreLayout,
    canonical_conflict_pair,
    encode_base32,
    format_channel,
    format_conflicts_json,
    format_item,
    format_redirects,
    init_v3_pool,
    load_selector_snapshot,
    plan_delivery,
    save_overflow_batch,
)
from agentkit.memory._cli import main as cli_main
from agentkit.memory._conflicts import partner_snapshot_from_item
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


def _write_channel(
    pool_root: Path,
    slug: str,
    label: str,
    members: list[str],
    *,
    pool: Pool = Pool.SYNCED,
    scan: str = "matched",
) -> None:
    init_v3_pool(pool_root, pool)
    scan_lit = "always" if scan == "always" else "matched"
    (pool_root / "v3" / "channels" / f"{slug}.md").write_text(
        format_channel(slug, label, scan_lit, "2026-12-13", members, pool=pool),
        encoding="utf-8",
    )


def test_conflict_first_expansion_surfaces_unopened_partner_and_overrides_read(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    s1, s2 = _sid(1), _sid(2)
    _, rev1 = _write_item(
        synced, s1, summary="Old rule A", as_of="2026-11-01", sources=(SRC_A,)
    )
    _, rev2 = _write_item(
        synced, s2, summary="New rule B", as_of="2026-12-13", sources=(SRC_B,)
    )
    _write_channel(synced, "global", "Global", [], scan="always")
    _write_channel(synced, "unopened-ops", "Ops", [s1], scan="matched")
    id_a, id_b = canonical_conflict_pair(s1, s2)
    (synced / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [ConflictRecord(id_a=id_a, id_b=id_b, rev_a=rev1, rev_b=rev2, noted_at=TS)]
        ),
        encoding="utf-8",
    )

    snap = load_selector_snapshot(
        StoreLayout(synced=synced), state_dir=state, include_wave0=True
    )
    assert s1 in snap.items and s2 in snap.items

    # Even if BOTH sides were already read, a new conflict must surface immediately (R8).
    read_map = {
        s1: {"sha256": rev1, "mtime_ns": 0, "size": 1, "read_seq": 1},
        s2: {"sha256": rev2, "mtime_ns": 0, "size": 1, "read_seq": 2},
    }
    plan1 = plan_delivery(
        [CandidatePick(id=s2, grade=3, source_key="buffer", source_rank=0)],
        snap,
        session_id="sess-c1",
        session_round=0,
        injected={s1: {}, s2: {}},
        read_map=read_map,
        seen_conflicts={},
        deferred={},
        turn_key="t1",
        overflow_token="1111aaaa",
    )
    assert "[CONFLICT" in plan1.text
    assert s1 in plan1.text and s2 in plan1.text
    assert SRC_A in plan1.text and SRC_B in plan1.text
    assert "agentkit memory source show" in plan1.text
    assert len(plan1.delivered_conflicts) == 1
    cg_key, cg_hash = next(iter(plan1.delivered_conflicts.items()))

    # Same state_hash on next round is suppressed (< 12 rounds).
    seen_c = {cg_key: {"state_hash": cg_hash, "round": 1}}
    plan2 = plan_delivery(
        [CandidatePick(id=s2, grade=3, source_key="buffer", source_rank=0)],
        snap,
        session_id="sess-c1",
        session_round=1,
        injected={s1: {}, s2: {}},
        read_map=read_map,
        seen_conflicts=seen_c,
        deferred={},
        turn_key="t2",
        overflow_token="2222bbbb",
    )
    assert plan2.text == ""

    # After 12 rounds, same conflict resurfaces.
    plan13 = plan_delivery(
        [CandidatePick(id=s2, grade=3, source_key="buffer", source_rank=0)],
        snap,
        session_id="sess-c1",
        session_round=12,
        injected={s1: {}, s2: {}},
        read_map=read_map,
        seen_conflicts=seen_c,
        deferred={},
        turn_key="t13",
        overflow_token="3333cccc",
    )
    assert "[CONFLICT" in plan13.text and s1 in plan13.text and s2 in plan13.text


def test_r3_cross_pool_conflict_preserves_snapshot_on_redirect_change_and_orphan(
    tmp_path: Path,
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    s_old, s_new, l1 = _sid(1), _sid(2), _lid(1)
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
        StoreLayout(synced=synced, local=local), state_dir=state, include_wave0=True
    )
    plan_chg = plan_delivery(
        [CandidatePick(id=l1, grade=3, source_key="buffer", source_rank=0)],
        snap1,
        session_id="s-r3",
        session_round=0,
        injected={},
        read_map={},
        seen_conflicts={},
        deferred={},
        turn_key="chg",
        overflow_token="aaaa1111",
    )
    assert "partner changed" in plan_chg.text
    assert "Original synced claim" in plan_chg.text
    assert "Mutated synced claim" in plan_chg.text

    # Case 2: synced partner redirected s_old -> s_new -> preserved snapshot + redirect target
    p_s_old.unlink()
    _write_item(synced, s_new, summary="Merged synced target", sources=(SRC_A,))
    (synced / "v3" / "redirects.tsv").write_text(
        format_redirects(
            [RedirectEntry(old_id=s_old, new_ids=(s_new,), date="2026-12-13")]
        ),
        encoding="utf-8",
    )
    snap2 = load_selector_snapshot(
        StoreLayout(synced=synced, local=local), state_dir=state, include_wave0=True
    )
    plan_red = plan_delivery(
        [CandidatePick(id=l1, grade=3, source_key="buffer", source_rank=0)],
        snap2,
        session_id="s-r3",
        session_round=0,
        injected={},
        read_map={},
        seen_conflicts={},
        deferred={},
        turn_key="red",
        overflow_token="aaaa2222",
    )
    assert f"redirected -> {s_new}" in plan_red.text
    assert "Original synced claim" in plan_red.text
    assert "Merged synced target" in plan_red.text

    # Case 3: synced partner deleted without redirect -> orphaned_synced_partner warning
    (synced / "v3" / "redirects.tsv").write_text("", encoding="utf-8")
    snap3 = load_selector_snapshot(
        StoreLayout(synced=synced, local=local), state_dir=state, include_wave0=True
    )
    plan_orph = plan_delivery(
        [CandidatePick(id=l1, grade=3, source_key="buffer", source_rank=0)],
        snap3,
        session_id="s-r3",
        session_round=0,
        injected={},
        read_map={},
        seen_conflicts={},
        deferred={},
        turn_key="orph",
        overflow_token="aaaa3333",
    )
    assert "orphaned synced partner" in plan_orph.text
    assert "Original synced claim" in plan_orph.text


def test_indivisible_conflict_overflow_and_cli_overflow_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    s1, s2, s3 = _sid(1), _sid(2), _sid(3)
    _, r1 = _write_item(
        synced, s1, keywords="k1 " * 20, summary="Conflict side A " + "a" * 100
    )
    _, r2 = _write_item(
        synced, s2, keywords="k2 " * 20, summary="Conflict side B " + "b" * 100
    )
    _write_item(synced, s3, keywords="small", summary="Tiny item")
    id_a, id_b = canonical_conflict_pair(s1, s2)
    (synced / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [ConflictRecord(id_a=id_a, id_b=id_b, rev_a=r1, rev_b=r2, noted_at=TS)]
        ),
        encoding="utf-8",
    )
    snap = load_selector_snapshot(
        StoreLayout(synced=synced), state_dir=state, include_wave0=True
    )

    # Tight budget: tiny item fits, conflict group (both sides) does NOT fit -> never half-delivered!
    plan = plan_delivery(
        [
            CandidatePick(id=s1, grade=3, source_key="buffer", source_rank=0),
            CandidatePick(id=s3, grade=2, source_key="buffer", source_rank=1),
        ],
        snap,
        session_id="sess-ovf",
        session_round=0,
        injected={},
        read_map={},
        seen_conflicts={},
        deferred={},
        turn_key="ovf",
        overflow_token="deadbeef",
        max_chars=420,
    )
    assert len(plan.text) <= 420
    assert s3 in plan.text
    assert s1 not in plan.text and s2 not in plan.text
    assert (
        "[overflow: 1 conflict group, 0 items -> run agentkit memory overflow deadbeef]"
        in plan.text
    )
    assert plan.overflow_token == "deadbeef"
    assert [m.id for m in plan.delivered_items] == [s3]
    assert {did for did, _ in plan.deferred_items} == {s1, s2}

    save_overflow_batch(
        state,
        "deadbeef",
        session="sess-ovf",
        conflict_groups=plan.overflow_groups,
        items=plan.overflow_items,
    )
    assert cli_main(["overflow", "deadbeef", "--state-dir", str(state)]) == 0
    out = capsys.readouterr().out
    assert s1 in out and s2 in out and "[CONFLICT" in out

    assert cli_main(["overflow", "deadbeef", "--state-dir", str(state), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["token"] == "deadbeef"
    assert len(data["conflict_groups"]) == 1

    assert cli_main(["overflow", "not-hex!", "--state-dir", str(state)]) == 2
    assert cli_main(["overflow", "00000000", "--state-dir", str(state)]) == 2


def test_12_round_resurfacing_read_suppression_and_one_round_deferral(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    s1, s2, s3 = _sid(1), _sid(2), _sid(3)
    _write_item(synced, s1, summary="Unread item")
    _, r2 = _write_item(synced, s2, summary="Read item")
    _write_item(synced, s3, summary="Deferred candidate")
    snap = load_selector_snapshot(
        StoreLayout(synced=synced), state_dir=state, include_wave0=True
    )
    lh1 = snap.items[s1].line_hash

    injected = {s1: {"round": 1, "line_hash": lh1, "grade": 2}, s2: {}}
    read_map = {s2: {"sha256": r2, "mtime_ns": 0, "size": 1, "read_seq": 1}}

    # Round 12 (next_round=12, delta=11 < 12): both s1 and s2 suppressed.
    p11 = plan_delivery(
        [
            CandidatePick(id=s1, grade=2, source_key="global", source_rank=0),
            CandidatePick(id=s2, grade=3, source_key="global", source_rank=1),
        ],
        snap,
        session_id="sess-res",
        session_round=11,
        injected=injected,
        read_map=read_map,
        seen_conflicts={},
        deferred={},
        turn_key="r12",
        overflow_token="abcd0001",
    )
    assert p11.text == ""

    # Round 13 (next_round=13, delta=12 >= 12): unread s1 resurfaces, unchanged read s2 stays suppressed.
    p12 = plan_delivery(
        [
            CandidatePick(id=s1, grade=2, source_key="global", source_rank=0),
            CandidatePick(id=s2, grade=3, source_key="global", source_rank=1),
        ],
        snap,
        session_id="sess-res",
        session_round=12,
        injected=injected,
        read_map=read_map,
        seen_conflicts={},
        deferred={},
        turn_key="r13",
        overflow_token="abcd0002",
    )
    assert [m.id for m in p12.delivered_items] == [s1]

    # Deferred grade>=2 item from round 5 gets priority on round 6, but expires by round 7.
    p_def_hit = plan_delivery(
        [CandidatePick(id=s1, grade=2, source_key="global", source_rank=0)],
        snap,
        session_id="sess-def",
        session_round=5,
        injected={},
        read_map={},
        seen_conflicts={},
        deferred={"round": 5, "items": [{"id": s3, "grade": 2}]},
        turn_key="d6",
        overflow_token="abcd0003",
    )
    assert [m.id for m in p_def_hit.delivered_items] == [s3, s1]

    p_def_expired = plan_delivery(
        [CandidatePick(id=s1, grade=2, source_key="global", source_rank=0)],
        snap,
        session_id="sess-def",
        session_round=6,
        injected={},
        read_map={},
        seen_conflicts={},
        deferred={"round": 5, "items": [{"id": s3, "grade": 2}]},
        turn_key="d7",
        overflow_token="abcd0004",
    )
    assert [m.id for m in p_def_expired.delivered_items] == [s1]
