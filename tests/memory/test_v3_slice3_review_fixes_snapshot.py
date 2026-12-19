"""Regression tests for Slice 3 snapshot, conflict rendering, and replay overflow fixes."""

from __future__ import annotations

import hashlib
import shlex
from pathlib import Path
from typing import Any

import pytest

from agentkit.memory import (
    CandidatePick,
    ConflictRecord,
    Pool,
    RedirectEntry,
    StoreLayout,
    encode_base32,
    format_channel,
    format_conflicts_json,
    format_item,
    format_redirects,
    init_v3_pool,
    load_selector_snapshot,
    plan_delivery,
    replay_session,
)
from agentkit.memory._conflicts import partner_snapshot_from_item
from agentkit.memory._selector_snapshot import extend_selector_snapshot
from agentkit.memory._store import load_item
from tests.memory.conftest import record_injected

SRC_A = "session:s-a@a1b2c3d4#L1-L5#sha:0123456789ab"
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
) -> tuple[Path, str]:
    pool = Pool.SYNCED if item_id.startswith("s-") else Pool.LOCAL
    init_v3_pool(pool_root, pool)
    raw = format_item(
        item_id, keywords, summary, [SRC_A], body, as_of="2026-12-13", recorded_at=TS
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


def test_i18_multi_local_conflict_preserves_warnings_and_local_only_renders_snapshot(
    tmp_path: Path,
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    s1, l1, l2 = _sid(1), _lid(1), _lid(2)
    p_s1, rev_s_v1 = _write_item(synced, s1, summary="Synced v1 claim")
    snap_v1 = partner_snapshot_from_item(load_item(p_s1, pool=Pool.SYNCED))
    _, rev_l1 = _write_item(local, l1, summary="Local 1 claim")
    _, rev_s_v2 = _write_item(synced, s1, summary="Synced v2 claim")
    snap_v2 = partner_snapshot_from_item(load_item(p_s1, pool=Pool.SYNCED))
    _, rev_l2 = _write_item(local, l2, summary="Local 2 claim")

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
        StoreLayout(synced=synced, local=local), state_dir=state, include_wave0=True
    )
    plan_both = plan_delivery(
        [CandidatePick(id=l1, grade=3, source_key="buffer", source_rank=0)],
        snap_both,
        session_id="s-i18a",
        session_round=0,
        injected={},
        read_map={},
        seen_conflicts={},
        deferred={},
        turn_key="k1",
        overflow_token="1111aaaa",
    )
    assert "partner changed" in plan_both.text
    assert "Synced v1 claim" in plan_both.text
    assert "Synced v2 claim" in plan_both.text

    snap_local = load_selector_snapshot(
        StoreLayout(local=local), state_dir=state, include_wave0=True
    )
    plan_local = plan_delivery(
        [CandidatePick(id=l1, grade=3, source_key="buffer", source_rank=0)],
        snap_local,
        session_id="s-i18b",
        session_round=0,
        injected={},
        read_map={},
        seen_conflicts={},
        deferred={},
        turn_key="k2",
        overflow_token="2222bbbb",
    )
    assert "synced pool unavailable; preserved snapshot" in plan_local.text
    assert "Synced v1 claim" in plan_local.text
    assert "[unavailable" not in plan_local.text


def test_i28_extend_selector_snapshot_reloads_wave0_items_consistently(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    s_mod, s_red, s_tgt, s_ch = _sid(1), _sid(2), _sid(3), _sid(4)
    _write_item(synced, s_mod, summary="Old summary")
    p_red, _ = _write_item(synced, s_red, summary="Will redirect")
    _write_item(synced, s_ch, summary="Matched item")
    _write_channel(synced, "backend", "Backend", [s_ch], scan="matched")

    snap0 = load_selector_snapshot(
        StoreLayout(synced=synced), state_dir=state, include_wave0=True
    )
    assert snap0.items[s_mod].is_buffer is True
    assert s_red in snap0.items

    _write_item(synced, s_mod, summary="Fresh summary")
    _write_channel(synced, "backend", "Backend", [s_ch, s_mod], scan="matched")
    p_red.unlink()
    _write_item(synced, s_tgt, summary="Redirect target")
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


def test_i11_i24_replay_overflow_host_flag_and_storage_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    cfg = tmp_path / "host.toml"
    cfg.write_text(
        f'[paths]\nsynced = "{synced}"\nstate_dir = "{state}"\n', encoding="utf-8"
    )
    s1, s2 = _sid(1), _sid(2)
    _write_item(synced, s1, keywords="k1 " * 20, summary="Item 1 " + "a" * 120)
    _write_item(synced, s2, keywords="k2 " * 20, summary="Item 2 " + "b" * 120)
    record_injected(state, "sess-r-host", [s1, s2])

    plan_ok = replay_session(
        synced,
        None,
        session="sess-r-host",
        state_dir=state,
        host_config=cfg,
        max_chars=520,
    )
    assert plan_ok.overflow_token is not None
    assert f"--host {shlex.quote(str(cfg.resolve()))}" in plan_ok.text
    assert len(plan_ok.text) <= 520

    record_injected(state, "sess-r-fail", [s1, s2])

    def _boom(*args: Any, **kwargs: Any) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr("agentkit.memory._session_lifecycle.save_overflow_batch", _boom)
    plan_fail = replay_session(
        synced,
        None,
        session="sess-r-fail",
        state_dir=state,
        host_config=cfg,
        max_chars=520,
    )
    assert plan_fail.overflow_token is None
    assert "agentkit memory overflow" not in plan_fail.text
    assert "overflow storage unavailable" in plan_fail.text
    assert len(plan_fail.text) <= 520
