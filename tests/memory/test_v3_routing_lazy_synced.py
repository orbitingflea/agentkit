"""Regression tests for lazy `synced` routing load in `_load_routing_unlocked`."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from agentkit.memory import (
    ConflictRecord,
    PartnerSnapshot,
    Pool,
    RedirectEntry,
    ValidationError,
    _routing,
    format_channel,
    format_conflicts_json,
    format_item,
    format_redirects,
    init_v3_pool,
    load_routing,
    read_item_detail,
)

S1 = "s-03k9ma10001"
S2 = "s-03k9ma10002"
L1 = "l-03k9ma10001"
L2 = "l-03k9ma10002"
SRC = "session:sess-1@a1b2c3d4#L1-L2#sha:0123456789ab"
TS = "2026-12-13T20:15:00Z"


def _put_item(pool_root: Path, pool: Pool, item_id: str, summary: str = "Rule.") -> str:
    init_v3_pool(pool_root, pool)
    raw = format_item(
        item_id,
        "kw",
        summary,
        [SRC],
        f"Body for {item_id}.",
        as_of="2026-12-13",
        recorded_at=TS,
    )
    (pool_root / "v3" / "items" / f"{item_id}.md").write_text(raw, encoding="utf-8")
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _write_global(pool_root: Path, pool: Pool, members: list[str]) -> None:
    (pool_root / "v3" / "channels" / "global.md").write_text(
        format_channel("global", "Global rules.", "always", "2026-12-13", members),
        encoding="utf-8",
    )


def _spy_pool_loads(monkeypatch: pytest.MonkeyPatch) -> list[Pool]:
    calls: list[Pool] = []
    real_load = _routing._load_pool_routing_unlocked

    def _spy(pool_root: Path, pool: Pool) -> _routing.PoolRouting:
        calls.append(pool)
        return real_load(pool_root, pool)

    monkeypatch.setattr(_routing, "_load_pool_routing_unlocked", _spy)
    return calls


def test_local_routing_and_reads_skip_synced_when_no_cross_pool_conflicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    _put_item(synced, Pool.SYNCED, S1, "Synced rule.")
    rev_l1 = _put_item(local, Pool.LOCAL, L1, "Local rule 1.")
    rev_l2 = _put_item(local, Pool.LOCAL, L2, "Local rule 2.")
    _write_global(synced, Pool.SYNCED, [S1])
    _write_global(local, Pool.LOCAL, [L1, L2])

    calls = _spy_pool_loads(monkeypatch)

    # 1. Explicit LOCAL routing with empty conflicts skips synced completely.
    snap = load_routing(synced, local, state_dir=state, pools=(Pool.LOCAL,))
    assert Pool.LOCAL in snap.pools and Pool.SYNCED not in snap.pools
    assert calls == [Pool.LOCAL]

    # 2. Reading a local item skips synced completely.
    calls.clear()
    detail_l = read_item_detail(synced, local, L1, state_dir=state, log_telemetry=False)
    assert detail_l.channels == ("global",)
    assert detail_l.conflicts == ()
    assert calls == [Pool.LOCAL]

    # 3. Reading a synced item scans synced once (not twice).
    calls.clear()
    detail_s = read_item_detail(synced, local, S1, state_dir=state, log_telemetry=False)
    assert detail_s.channels == ("global",)
    assert detail_s.conflicts == ()
    assert calls == [Pool.SYNCED, Pool.LOCAL]

    # 4. Local-only conflict also skips synced.
    (local / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [
                ConflictRecord(
                    id_a=L1,
                    id_b=L2,
                    rev_a=rev_l1,
                    rev_b=rev_l2,
                    noted_at=TS,
                )
            ]
        ),
        encoding="utf-8",
    )
    calls.clear()
    snap_local_only = load_routing(synced, local, state_dir=state, pools=(Pool.LOCAL,))
    assert len(snap_local_only.conflicts) == 1
    assert snap_local_only.conflicts[0].id_a == L1
    assert snap_local_only.conflicts[0].id_b == L2
    assert calls == [Pool.LOCAL]


def test_cross_pool_conflict_loads_synced_and_reconciles_all_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    rev_s1 = _put_item(synced, Pool.SYNCED, S1, "Original synced rule.")
    rev_l1 = _put_item(local, Pool.LOCAL, L1, "Local override.")
    _write_global(synced, Pool.SYNCED, [S1])
    _write_global(local, Pool.LOCAL, [L1])

    snap_s1 = PartnerSnapshot(
        id=S1,
        rev=rev_s1,
        keywords="kw",
        summary="Original synced rule.",
        as_of="2026-12-13",
        sources=(SRC,),
    )
    (local / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [
                ConflictRecord(
                    id_a=L1,
                    id_b=S1,
                    rev_a=rev_l1,
                    rev_b=rev_s1,
                    noted_at=TS,
                    partner_snapshot=snap_s1,
                )
            ]
        ),
        encoding="utf-8",
    )

    calls = _spy_pool_loads(monkeypatch)

    # Live unchanged partner -> loads local then synced, reconciles as open.
    r_live = load_routing(synced, local, state_dir=state, pools=(Pool.LOCAL,))
    assert calls == [Pool.LOCAL, Pool.SYNCED]
    assert r_live.conflicts[0].status == "open"
    assert not r_live.conflicts[0].needs_recheck
    assert r_live.conflicts[0].resolved_partner_ids == (S1,)

    # Reading S1 still surfaces the cross-pool conflict from local.
    calls.clear()
    detail_s1 = read_item_detail(
        synced, local, S1, state_dir=state, log_telemetry=False
    )
    assert calls == [Pool.SYNCED, Pool.LOCAL, Pool.SYNCED]
    assert len(detail_s1.conflicts) == 1
    assert detail_s1.conflicts[0].id_a == L1
    assert detail_s1.conflicts[0].status == "open"

    # Mutated synced partner -> partner_changed.
    _put_item(synced, Pool.SYNCED, S1, "Mutated synced rule.")
    r_changed = load_routing(synced, local, state_dir=state, pools=(Pool.LOCAL,))
    assert r_changed.conflicts[0].status == "partner_changed"
    assert r_changed.conflicts[0].needs_recheck
    assert r_changed.conflicts[0].partner_snapshot == snap_s1

    # Redirected synced partner -> follows redirect to S2 and surfaces on S2 read.
    _put_item(synced, Pool.SYNCED, S2, "Replacement synced rule.")
    (synced / "v3" / "items" / f"{S1}.md").unlink()
    _write_global(synced, Pool.SYNCED, [S2])
    (synced / "v3" / "redirects.tsv").write_text(
        format_redirects([RedirectEntry(old_id=S1, new_ids=(S2,), date="2026-12-13")]),
        encoding="utf-8",
    )
    detail_s2 = read_item_detail(
        synced, local, S2, state_dir=state, log_telemetry=False
    )
    assert len(detail_s2.conflicts) == 1
    assert detail_s2.conflicts[0].resolved_partner_ids == (S2,)
    assert detail_s2.conflicts[0].needs_recheck

    # Orphaned synced partner -> orphaned_synced_partner.
    (synced / "v3" / "items" / f"{S2}.md").unlink()
    _write_global(synced, Pool.SYNCED, [])
    r_orph = load_routing(synced, local, state_dir=state, pools=(Pool.LOCAL,))
    assert r_orph.conflicts[0].status == "orphaned_synced_partner"
    assert r_orph.conflicts[0].needs_recheck
    assert r_orph.conflicts[0].partner_snapshot == snap_s1


def test_cross_pool_conflict_suppresses_synced_errors_while_explicit_synced_stays_strict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    rev_s1 = _put_item(synced, Pool.SYNCED, S1, "Synced rule.")
    rev_l1 = _put_item(local, Pool.LOCAL, L1, "Local override.")
    _write_global(synced, Pool.SYNCED, [S1])
    _write_global(local, Pool.LOCAL, [L1])

    snap_s1 = PartnerSnapshot(
        id=S1,
        rev=rev_s1,
        keywords="kw",
        summary="Synced rule.",
        as_of="2026-12-13",
        sources=(SRC,),
    )
    (local / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [
                ConflictRecord(
                    id_a=L1,
                    id_b=S1,
                    rev_a=rev_l1,
                    rev_b=rev_s1,
                    noted_at=TS,
                    partner_snapshot=snap_s1,
                )
            ]
        ),
        encoding="utf-8",
    )

    # Corrupt synced pool (missing global.md -> ValidationError) is suppressed for LOCAL-only load.
    (synced / "v3" / "channels" / "global.md").unlink()
    r_val = load_routing(synced, local, state_dir=state, pools=(Pool.LOCAL,))
    assert r_val.conflicts[0].status == "orphaned_synced_partner"
    assert r_val.conflicts[0].partner_snapshot == snap_s1

    # Explicit SYNCED load still fails loud.
    with pytest.raises(ValidationError, match="corrupt-index guard"):
        load_routing(synced, local, state_dir=state, pools=(Pool.SYNCED,))
    with pytest.raises(ValidationError, match="corrupt-index guard"):
        load_routing(synced, local, state_dir=state)

    # OSError from synced load is also suppressed for LOCAL-only load, but not for explicit SYNCED.
    real_load = _routing._load_pool_routing_unlocked

    def _raise_oserror(pool_root: Path, pool: Pool) -> _routing.PoolRouting:
        if pool is Pool.SYNCED:
            raise OSError("unreadable synced pool")
        return real_load(pool_root, pool)

    monkeypatch.setattr(_routing, "_load_pool_routing_unlocked", _raise_oserror)
    r_os = load_routing(synced, local, state_dir=state, pools=(Pool.LOCAL,))
    assert r_os.conflicts[0].status == "orphaned_synced_partner"
    with pytest.raises(OSError, match="unreadable synced pool"):
        load_routing(synced, local, state_dir=state, pools=(Pool.SYNCED,))


def test_uninitialized_local_raises_without_touching_synced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, uninit_local, state = (
        tmp_path / "synced",
        tmp_path / "uninit_local",
        tmp_path / "state",
    )
    _put_item(synced, Pool.SYNCED, S1, "Synced rule.")
    _write_global(synced, Pool.SYNCED, [S1])
    uninit_local.mkdir()

    calls = _spy_pool_loads(monkeypatch)
    with pytest.raises(ValidationError, match="version fence"):
        load_routing(synced, uninit_local, state_dir=state, pools=(Pool.LOCAL,))
    assert calls == [Pool.LOCAL]
