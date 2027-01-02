"""Regression tests for selector JSONL prefiltering and single-channel signals."""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import pytest

from agentkit.memory import (
    CompactorConfig,
    ConflictRecord,
    Pool,
    format_channel,
    format_conflicts_json,
    init_v3_pool,
    read_item,
    replay_session,
)
from agentkit.memory._compactor_context import (
    channel_sections,
    item_created_epoch,
    load_pool_snapshot,
)
from agentkit.memory._compactor_scheduler import CompactorState
from agentkit.memory._locks import _parse_jsonl_line
from agentkit.memory._ops import append_item
from agentkit.memory._stats_signals import (
    _may_have_newly_injected,
    _may_match_session,
    _selector_deliveries,
    compute_channel_signals,
    find_delivered_session_items,
)

SRC = "repo:README.md#L1-L1#sha:0123456789ab"


def _iso(now: float, age_s: float) -> str:
    dt = datetime.datetime.fromtimestamp(now - age_s, tz=datetime.UTC)
    return dt.isoformat().replace("+00:00", "Z")


def test_selector_prefilter_handles_unicode_escapes_duplicate_keys_and_nested_arrays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prefilter skips unambiguous empty/absent lines but parses every ambiguous JSON edge case."""
    state = tmp_path / "state"
    state.mkdir()
    now = datetime.datetime(2026, 12, 26, tzinfo=datetime.UTC).timestamp()
    ts_deliv = _iso(now, 3600)

    id_uni_key = "s-3fkab1a0001"
    id_uni_sess = "s-3fkab1a0002"
    id_dup_key = "s-3fkab1a0003"
    id_nested_obj = "s-3fkab1a0004"
    id_nested_arr = "s-3fkab1a0005"
    id_str_mention = "s-3fkab1a0006"
    id_empty_then_uni_dup = "s-3fkab1a0007"

    raw_lines = [
        # Matching edge-case lines placed earlier in the file so reverse scans must
        # traverse all trailing skippable lines before finding these deliveries.
        # Unicode-escaped key name (\u006e = 'n')
        f'{{"ts": "{ts_deliv}", "session": "s-uni-key", "status": "ok", "\\u006eewly_injected": ["{id_uni_key}"]}}',
        # Empty literal key followed by Unicode-escaped duplicate key
        f'{{"ts": "{ts_deliv}", "session": "s-empty-uni", "status": "ok", "newly_injected": [], "\\u006eewly_injected": ["{id_empty_then_uni_dup}"]}}',
        # Unicode-escaped session ID (\u0073 = 's')
        f'{{"ts": "{ts_deliv}", "session": "\\u0073-uni-sess", "status": "ok", "newly_injected": ["{id_uni_sess}"]}}',
        # Duplicate key: empty first, non-empty second
        f'{{"ts": "{ts_deliv}", "session": "s-dup", "status": "ok", "newly_injected": [], "newly_injected": ["{id_dup_key}"]}}',
        # Nested object with empty newly_injected alongside top-level non-empty newly_injected
        f'{{"ts": "{ts_deliv}", "session": "s-nested-obj", "status": "ok", "meta": {{"newly_injected": []}}, "newly_injected": ["{id_nested_obj}"]}}',
        # Nested empty array inside newly_injected value
        f'{{"ts": "{ts_deliv}", "session": "s-nested-arr", "status": "ok", "newly_injected": [[], "{id_nested_arr}"]}}',
        # Quoted string containing newly_injected: [] before real key
        f'{{"ts": "{ts_deliv}", "session": "s-str", "status": "ok", "note": "\\"newly_injected\\": []", "newly_injected": ["{id_str_mention}"]}}',
        # Clearly skippable lines at the tail so reverse=True scans visit them first.
        f'{{"ts": "{ts_deliv}", "session": "s-skip", "status": "ok", "selected": ["{id_uni_key}"]}}',
        f'{{"ts": "{ts_deliv}", "session": "s-skip", "status": "ok", "newly_injected": []}}',
        f'{{"ts": "{ts_deliv}", "session": "s-skip", "status": "ok", "newly_injected":[]}}',
        f'{{"ts": "{ts_deliv}", "session": "s-skip", "status": "ok", "newly_injected" : [ \t ] }}',
    ]
    (state / "selector.jsonl").write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    # Verify the skippable lines are rejected by _may_have_newly_injected and never JSON-parsed.
    for line in raw_lines[:7]:
        assert _may_have_newly_injected(line.encode("utf-8"))
    for line in raw_lines[7:]:
        assert not _may_have_newly_injected(line.encode("utf-8"))

    parsed_count = 0
    import agentkit.memory._locks as locks_mod

    def _counting_parse(raw: bytes) -> dict[str, object] | None:
        nonlocal parsed_count
        parsed_count += 1
        return _parse_jsonl_line(raw)

    monkeypatch.setattr(locks_mod, "_parse_jsonl_line", _counting_parse)

    expected_pairs = {
        ("s-uni-key", id_uni_key),
        ("s-empty-uni", id_empty_then_uni_dup),
        ("s-uni-sess", id_uni_sess),
        ("s-dup", id_dup_key),
        ("s-nested-obj", id_nested_obj),
        ("s-nested-arr", id_nested_arr),
        ("s-str", id_str_mention),
    }
    read_rows = [(sid, iid, now) for sid, iid in expected_pairs]
    delivered_ts = _selector_deliveries(state, read_rows)
    assert set(delivered_ts) == expected_pairs
    assert parsed_count == 7

    parsed_count = 0
    found = find_delivered_session_items(state, expected_pairs)
    assert found == expected_pairs
    assert parsed_count == 7


def test_compute_channel_signals_single_channel_matches_unfiltered_parity(
    tmp_path: Path,
) -> None:
    """`compute_channel_signals(..., channel_slug=slug)` matches unfiltered output identically."""
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    state.mkdir()
    now = datetime.datetime(2026, 12, 26, tzinfo=datetime.UTC).timestamp()

    def _add(kw: str, age_days: float) -> str:
        iid, res = append_item(
            synced,
            Pool.SYNCED,
            state_dir=state,
            host_tag="ab",
            keywords=kw,
            summary=f"Summary {kw}.",
            sources=(SRC,),
            body=f"Body {kw}.",
            recorded_at=_iso(now, age_days * 86400),
            auto_commit=False,
        )
        assert res.status == "applied"
        return iid

    id_g_read = _add("global-read", 30)
    id_g_miss = _add("global-miss", 30)
    id_alpha_zero = _add("alpha-zero", 30)
    id_alpha_young = _add("alpha-young", 3)
    id_alpha_redisc = _add("alpha-redisc", 30)

    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel(
            "global", "Global", "always", "2026-12-01", (id_g_read, id_g_miss)
        ),
        encoding="utf-8",
    )
    (synced / "v3" / "channels" / "alpha.md").write_text(
        format_channel(
            "alpha",
            "Alpha",
            "matched",
            "2026-12-01",
            (id_alpha_zero, id_alpha_young, id_alpha_redisc),
        ),
        encoding="utf-8",
    )
    (synced / "v3" / "channels" / "empty.md").write_text(
        format_channel("empty", "Empty", "matched", "2026-12-01", ()),
        encoding="utf-8",
    )

    # Earliest pool telemetry (25d ago) belongs ONLY to global; alpha has zero telemetry rows.
    # Alpha must still inherit pool telemetry_span_days=25 and flag its aged zero-read items.
    tel_rows = [
        {"ts": _iso(now, 25 * 86400), "id": id_g_read, "session": "s-old"},
        {"ts": _iso(now, 2 * 86400), "id": id_g_read, "session": "s-deliv"},
        {"ts": _iso(now, 1 * 86400), "id": id_g_miss, "session": "s-miss"},
    ]
    sel_rows = [
        {
            "ts": _iso(now, 3 * 86400),
            "session": "s-deliv",
            "status": "ok",
            "newly_injected": [id_g_read],
        },
        {
            "ts": _iso(now, 1 * 86400),
            "session": "s-other",
            "status": "ok",
            "newly_injected": [],
        },
    ]
    comp_rows = [
        {
            "ts": _iso(now, 1 * 86400),
            "pool": "synced",
            "rediscovery_target_ids": [id_alpha_redisc, id_g_miss],
        }
    ]
    (state / "telemetry.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in tel_rows), encoding="utf-8"
    )
    (state / "selector.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in sel_rows), encoding="utf-8"
    )
    (state / "compactor.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in comp_rows), encoding="utf-8"
    )

    snap = load_pool_snapshot(synced, Pool.SYNCED, synced_root=None, state_dir=state)
    all_epochs = {iid: item_created_epoch(iid, it) for iid, it in snap.items.items()}
    unfiltered = compute_channel_signals(
        state, snap.routing, now=now, item_created_epochs=all_epochs
    )

    assert unfiltered["global"].miss_count_14d == 1
    assert unfiltered["alpha"].telemetry_span_days == 25
    assert set(unfiltered["alpha"].zero_read_ids) == {id_alpha_zero, id_alpha_redisc}
    assert unfiltered["alpha"].rediscovery_ids == (id_alpha_redisc,)
    assert unfiltered["empty"].telemetry_span_days == 25

    for slug in ("global", "alpha", "empty"):
        filtered = compute_channel_signals(
            state,
            snap.routing,
            now=now,
            item_created_epochs=all_epochs,
            channel_slug=slug,
        )
        assert filtered == {slug: unfiltered[slug]}

        sec = channel_sections(
            snap,
            slug,
            state=CompactorState(),
            state_dir=state,
            policy=CompactorConfig(),
            now=now,
        )
        assert any("telemetry_span_days=25" in ln for ln in sec["signals"])

    assert (
        compute_channel_signals(
            state, snap.routing, now=now, channel_slug="does-not-exist"
        )
        == {}
    )


def test_session_prefilter_skips_unrelated_and_handles_json_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """O(1) session prefilter skips unrelated non-empty lines while parsing every edge case."""
    state = tmp_path / "state"
    state.mkdir()
    now = datetime.datetime(2026, 12, 26, tzinfo=datetime.UTC).timestamp()
    ts_old = _iso(now, 25 * 86400)
    ts_mid = _iso(now, 5 * 86400)

    id_uni_key = "s-3fkab1b0001"
    id_uni_val = "s-3fkab1b0002"
    id_esc = "s-3fkab1b0003"
    id_non_ascii = "s-3fkab1b0004"
    id_dup = "s-3fkab1b0005"
    id_nested = "s-3fkab1b0006"
    id_kind = "s-3fkab1b0007"
    id_ws = "s-3fkab1b0008"
    id_early = "s-3fkab1b0009"

    raw_lines = [
        json.dumps(
            {
                "ts": ts_old,
                "session": "s-early",
                "status": "ok",
                "newly_injected": ["s-3fkab1b0099"],
            }
        ),
        *(
            json.dumps(
                {
                    "ts": ts_old,
                    "session": f"s-unrelated-{i}",
                    "status": "ok",
                    "newly_injected": [id_uni_key],
                }
            )
            for i in range(20)
        ),
        f'{{"ts": "{ts_old}", "\\u0073ession": "s-uni-key", "status": "ok", "newly_injected": ["{id_uni_key}"]}}',
        f'{{"ts": "{ts_old}", "session": "\\u0073-uni-val", "status": "ok", "newly_injected": ["{id_uni_val}"]}}',
        f'{{"ts": "{ts_old}", "session": "s-\\"q\\"", "status": "ok", "newly_injected": ["{id_esc}"]}}',
        json.dumps(
            {
                "ts": ts_old,
                "session": "s-café",
                "status": "ok",
                "newly_injected": [id_non_ascii],
            },
            ensure_ascii=False,
        ),
        f'{{"ts": "{ts_old}", "session": "s-other", "session": "s-dup", "status": "ok", "newly_injected": ["{id_dup}"]}}',
        f'{{"ts": "{ts_old}", "meta": {{"session": "s-other"}}, "session": "s-nested", "status": "ok", "newly_injected": ["{id_nested}"]}}',
        f'{{"ts": "{ts_old}", "kind": "session", "session": "s-kind", "status": "ok", "newly_injected": ["{id_kind}"]}}',
        f'{{"ts": "{ts_old}", "session" : "s-ws", "status": "ok", "newly_injected": ["{id_ws}"]}}',
        json.dumps(
            {
                "ts": ts_mid,
                "session": "s-early",
                "status": "ok",
                "newly_injected": [id_early],
            }
        ),
    ]
    (state / "selector.jsonl").write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    wanted = {b"s-target"}
    assert not _may_match_session(
        b'{"ts":"2026-12-01T00:00:00Z","session":"s-other","newly_injected":["s-1"]}',
        wanted,
    )
    assert _may_match_session(
        b'{"ts":"2026-12-01T00:00:00Z","session":"s-target","newly_injected":["s-1"]}',
        wanted,
    )
    assert not _may_match_session(
        b'{"ts":"2026-12-01T00:00:00Z","newly_injected":["s-1"]}',
        wanted,
    )

    import agentkit.memory._locks as locks_mod

    parsed_count = 0

    def _counting_parse(raw: bytes) -> dict[str, object] | None:
        nonlocal parsed_count
        parsed_count += 1
        return _parse_jsonl_line(raw)

    monkeypatch.setattr(locks_mod, "_parse_jsonl_line", _counting_parse)

    expected_pairs = {
        ("s-uni-key", id_uni_key),
        ("s-uni-val", id_uni_val),
        ('s-"q"', id_esc),
        ("s-café", id_non_ascii),
        ("s-dup", id_dup),
        ("s-nested", id_nested),
        ("s-kind", id_kind),
        ("s-ws", id_ws),
        ("s-early", id_early),
    }
    read_rows = [
        *((sid, iid, now) for sid, iid in expected_pairs),
        ("s-never-delivered", id_uni_key, now),
    ]
    delivered_ts = _selector_deliveries(state, read_rows)
    assert set(delivered_ts) == expected_pairs
    assert parsed_count == 9

    parsed_count = 0
    found = find_delivered_session_items(
        state, [*expected_pairs, ("s-never-delivered", id_uni_key)]
    )
    assert found == expected_pairs
    assert parsed_count == 9


def test_compute_channel_signals_single_pass_preserves_window_used_and_old_session_deliveries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single-pass scan captures all 14d deliveries in `used` and skips unrelated pre-window lines."""
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    state.mkdir()
    now = datetime.datetime(2026, 12, 26, tzinfo=datetime.UTC).timestamp()

    def _add(kw: str) -> str:
        iid, res = append_item(
            synced,
            Pool.SYNCED,
            state_dir=state,
            host_tag="cd",
            keywords=kw,
            summary=f"Summary {kw}.",
            sources=(SRC,),
            body=f"Body {kw}.",
            recorded_at=_iso(now, 40 * 86400),
            auto_commit=False,
        )
        assert res.status == "applied"
        return iid

    id_long_lived = _add("long-lived")
    id_used_by_other = _add("used-by-other")
    id_missed = _add("missed")
    id_zero = _add("zero")

    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel(
            "global",
            "Global",
            "always",
            "2026-12-01",
            (id_long_lived, id_used_by_other, id_missed, id_zero),
        ),
        encoding="utf-8",
    )

    tel_rows = [
        {"ts": _iso(now, 30 * 86400), "id": id_long_lived, "session": "s-seed"},
        {"ts": _iso(now, 2 * 86400), "id": id_long_lived, "session": "s-long"},
        {"ts": _iso(now, 1 * 86400), "id": id_missed, "session": "s-miss"},
    ]
    sel_rows = [
        {
            "ts": _iso(now, 25 * 86400),
            "session": "s-long",
            "status": "ok",
            "newly_injected": [id_long_lived],
        },
        *(
            {
                "ts": _iso(now, 20 * 86400),
                "session": f"s-old-other-{i}",
                "status": "ok",
                "newly_injected": [id_zero],
            }
            for i in range(30)
        ),
        {
            "ts": _iso(now, 14 * 86400 + 120),
            "session": "s-boundary",
            "status": "ok",
            "newly_injected": [id_zero],
        },
        {
            "ts": _iso(now, 3 * 86400),
            "session": "s-recent-other",
            "status": "ok",
            "newly_injected": [id_used_by_other],
        },
    ]
    (state / "telemetry.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in tel_rows), encoding="utf-8"
    )
    (state / "selector.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in sel_rows), encoding="utf-8"
    )

    import agentkit.memory._locks as locks_mod

    selector_path = state / "selector.jsonl"
    real_iter_jsonl = locks_mod.iter_jsonl
    reverse_selector_scans = 0
    selector_parsed = 0

    def _counting_iter_jsonl(path: Path, *, reverse: bool = False, raw_filter=None):
        nonlocal reverse_selector_scans, selector_parsed
        if path == selector_path and reverse:
            reverse_selector_scans += 1
            for row in real_iter_jsonl(path, reverse=reverse, raw_filter=raw_filter):
                selector_parsed += 1
                yield row
            return
        yield from real_iter_jsonl(path, reverse=reverse, raw_filter=raw_filter)

    monkeypatch.setattr(
        "agentkit.memory._stats_signals.iter_jsonl", _counting_iter_jsonl
    )

    snap = load_pool_snapshot(synced, Pool.SYNCED, synced_root=None, state_dir=state)
    all_epochs = {iid: item_created_epoch(iid, it) for iid, it in snap.items.items()}
    sig = compute_channel_signals(
        state, snap.routing, now=now, item_created_epochs=all_epochs
    )["global"]

    assert sig.miss_count_14d == 1
    assert sig.zero_read_ids == (id_zero,)
    assert reverse_selector_scans == 1
    assert selector_parsed == 3


def test_compute_channel_signals_enforces_exact_cutoff_for_deliveries_within_reverse_slack(
    tmp_path: Path,
) -> None:
    """Deliveries within the 60s reverse-scan slack before cutoff do not count as recent use."""
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    state.mkdir()
    now = datetime.datetime(2026, 12, 26, tzinfo=datetime.UTC).timestamp()

    def _add(kw: str) -> str:
        iid, res = append_item(
            synced,
            Pool.SYNCED,
            state_dir=state,
            host_tag="ef",
            keywords=kw,
            summary=f"Summary {kw}.",
            sources=(SRC,),
            body=f"Body {kw}.",
            recorded_at=_iso(now, 40 * 86400),
            auto_commit=False,
        )
        assert res.status == "applied"
        return iid

    id_just_before = _add("just-before")
    id_out_of_order = _add("out-of-order")
    id_seed = _add("seed")
    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel(
            "global",
            "Global",
            "always",
            "2026-12-01",
            (id_just_before, id_out_of_order, id_seed),
        ),
        encoding="utf-8",
    )

    # Out-of-order row at cutoff+5s precedes row at cutoff-30s (within 60s slack).
    sel_rows = [
        {
            "ts": _iso(now, 25 * 86400),
            "session": "s-seed",
            "status": "ok",
            "newly_injected": [id_seed],
        },
        {
            "ts": _iso(now, 14 * 86400 - 5),
            "session": "s-ooo",
            "status": "ok",
            "newly_injected": [id_out_of_order],
        },
        {
            "ts": _iso(now, 14 * 86400 + 30),
            "session": "s-slack",
            "status": "ok",
            "newly_injected": [id_just_before],
        },
    ]
    (state / "selector.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in sel_rows), encoding="utf-8"
    )

    snap = load_pool_snapshot(synced, Pool.SYNCED, synced_root=None, state_dir=state)
    all_epochs = {iid: item_created_epoch(iid, it) for iid, it in snap.items.items()}
    sig = compute_channel_signals(
        state, snap.routing, now=now, item_created_epochs=all_epochs
    )["global"]
    assert set(sig.zero_read_ids) == {id_just_before, id_seed}


def test_compaction_replay_direct_bodies_count_as_recent_use(
    tmp_path: Path,
) -> None:
    """Bodies shown directly during compaction replay (such as a conflict partner) count as used."""
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    state.mkdir()
    now = datetime.datetime.now(datetime.UTC).timestamp()

    def _add(kw: str) -> str:
        iid, res = append_item(
            synced,
            Pool.SYNCED,
            state_dir=state,
            host_tag="gh",
            keywords=kw,
            summary=f"Summary {kw}.",
            sources=(SRC,),
            body=f"Body {kw}.",
            recorded_at=_iso(now, 40 * 86400),
            auto_commit=False,
        )
        assert res.status == "applied"
        return iid

    id_read = _add("read-item")
    id_partner = _add("conflict-partner")
    id_unused = _add("unused-item")
    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel(
            "global",
            "Global",
            "always",
            "2026-12-01",
            (id_read, id_partner, id_unused),
        ),
        encoding="utf-8",
    )

    read_item(synced, None, id_read, session="s-replay", state_dir=state)
    snap_before = load_pool_snapshot(
        synced, Pool.SYNCED, synced_root=None, state_dir=state
    )
    id_a, id_b = sorted((id_read, id_partner))
    (synced / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [
                ConflictRecord(
                    id_a=id_a,
                    id_b=id_b,
                    rev_a=snap_before.items[id_a].revision.sha256,
                    rev_b=snap_before.items[id_b].revision.sha256,
                    noted_at=_iso(now, 10),
                )
            ]
        ),
        encoding="utf-8",
    )

    plan = replay_session(synced, None, session="s-replay", state_dir=state)
    assert {m.id for m in plan.replayed_items} == {id_read, id_partner}

    # Seed an older telemetry row so zero_read_ready is True.
    old_row = json.dumps(
        {"ts": _iso(now, 20 * 86400), "id": id_read, "session": "s-old"}
    )
    tel_path = state / "telemetry.jsonl"
    tel_path.write_text(old_row + "\n" + tel_path.read_text("utf-8"), encoding="utf-8")

    snap = load_pool_snapshot(synced, Pool.SYNCED, synced_root=None, state_dir=state)
    all_epochs = {iid: now - 40 * 86400 for iid in snap.items}
    sig = compute_channel_signals(
        state, snap.routing, now=now + 5, item_created_epochs=all_epochs
    )["global"]
    assert sig.zero_read_ids == (id_unused,)
