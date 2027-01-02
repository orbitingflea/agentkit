"""Boundary tests for the `agentkit-compactor-core` subprocess bridge."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentkit.memory import AgentKitMemoryError, CompactorConfig, Pool, SeatProfile
from agentkit.memory._compactor_scheduler import (
    ChannelProgress,
    CompactorState,
    ItemBackoff,
    is_within_min_gap,
    next_unit,
    prune_compactor_state,
    record_buffer_item_failure,
    record_channel_completed,
    record_channel_failure,
    record_channel_page_progress,
    select_flush_unit,
    select_patrol_unit,
)
from agentkit.memory._routing import Channel
from agentkit.memory._spawn import _drainer_env
from tests.memory._support import make_ids, pool_routing


def _policy(
    *,
    drawer_soft_min: int = 5,
    drawer_soft_max: int = 10,
    buffer_high: int = 3,
    buffer_max_age_hours: float = 6.0,
    buffer_batch_size: int = 2,
    patrol_interval_hours: float = 4.0,
    min_gap_minutes: float = 10.0,
) -> CompactorConfig:
    return CompactorConfig(
        enabled=True,
        profile=SeatProfile(name="compactor", runner="claude", model="m"),
        drawer_soft_min=drawer_soft_min,
        drawer_soft_max=drawer_soft_max,
        buffer_high=buffer_high,
        buffer_max_age_hours=buffer_max_age_hours,
        buffer_batch_size=buffer_batch_size,
        patrol_interval_hours=patrol_interval_hours,
        min_gap_minutes=min_gap_minutes,
    )


def test_missing_or_failing_binary_raises_without_mutating_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = _policy()
    ch = Channel("dev", Pool.SYNCED, "Dev", "matched", "2026-12-01", make_ids("s", 2))
    rt = pool_routing(channels={"dev": ch}, buffer_ids=("s-00000000001",))
    state = CompactorState(
        last_run_at=100.0,
        channels={"dev": ChannelProgress(failures=1, retry_after=200.0)},
        buffer_items={
            "s-00000000001": ItemBackoff(failures=1, flush_retry_after=200.0)
        },
    )

    monkeypatch.setenv("AGENTKIT_COMPACTOR_CORE_BIN", "/missing/compactor-core")
    with pytest.raises(AgentKitMemoryError, match="could not run"):
        record_channel_failure(state, "dev", now=500.0)
    with pytest.raises(AgentKitMemoryError, match="could not run"):
        next_unit(rt, state, policy, 500.0, buffer_created_at={"s-00000000001": 10.0})
    assert state.channels["dev"].failures == 1
    assert state.last_run_at == 100.0

    monkeypatch.delenv("AGENTKIT_COMPACTOR_CORE_BIN", raising=False)
    monkeypatch.setattr("shutil.which", lambda _name: None)
    with pytest.raises(AgentKitMemoryError, match="not installed"):
        is_within_min_gap(100.0, policy, 200.0)

    monkeypatch.setenv("AGENTKIT_COMPACTOR_CORE_BIN", "false")
    with pytest.raises(AgentKitMemoryError, match="failed with 1"):
        record_buffer_item_failure(state, "s-00000000001", now=500.0)
    with pytest.raises(AgentKitMemoryError, match="failed with 1"):
        prune_compactor_state(state, rt)
    assert state.buffer_items["s-00000000001"].failures == 1

    bad_bin = tmp_path / "bad-core"
    bad_bin.write_text("#!/bin/sh\nprintf 'garbage\\tline\\n'\n", encoding="utf-8")
    bad_bin.chmod(0o755)
    monkeypatch.setenv("AGENTKIT_COMPACTOR_CORE_BIN", str(bad_bin))
    with pytest.raises(AgentKitMemoryError, match="unknown answer"):
        next_unit(rt, state, policy, 500.0, buffer_created_at={"s-00000000001": 10.0})
    with pytest.raises(AgentKitMemoryError, match="unknown answer"):
        is_within_min_gap(100.0, policy, 200.0)

    monkeypatch.setenv("AGENTKIT_COMPACTOR_CORE_BIN", "true")
    with pytest.raises(AgentKitMemoryError, match="unknown answer"):
        select_flush_unit(rt, {"s-00000000001": 10.0}, policy)


def test_control_chars_and_percent_escapes_round_trip() -> None:
    slug = "dev%09\t\n\r\u00e4\u4e2dname"
    cursor = "cur%25\t\n\u00fc1"
    item_id = "id%0A\t\u00f61"
    state = CompactorState()

    record_channel_failure(state, slug, now=1000.25, cursor_item_id=cursor)
    assert state.channels[slug].cursor_item_id == cursor
    assert state.channels[slug].retry_after == pytest.approx(1600.25)

    next_cursor = "cur%0D\t\n2"
    record_channel_page_progress(state, slug, cursor_item_id=next_cursor, now=1050.5)
    assert state.channels[slug].cursor_item_id == next_cursor
    assert state.channels[slug].failures == 0
    assert state.channels[slug].retry_after == 0.0

    record_buffer_item_failure(state, item_id, now=2000.5)
    assert state.buffer_items[item_id].flush_retry_after == pytest.approx(2600.5)

    ch = Channel(slug, Pool.SYNCED, "Weird", "matched", "2026-12-01\t%09", (item_id,))
    rt = pool_routing(channels={slug: ch}, buffer_ids=(item_id,))
    prune_compactor_state(state, rt)
    assert set(state.channels) == {slug}
    assert set(state.buffer_items) == {item_id}

    flush_unit = select_flush_unit(rt, {item_id: 500.0}, _policy())
    assert flush_unit is not None and flush_unit.buffer_ids == (item_id,)

    patrol_unit = select_patrol_unit(rt, {slug: 4})
    assert patrol_unit is not None and patrol_unit.channel == slug


def test_corrupt_large_timestamps_and_invalid_utf8_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = _policy()
    state = CompactorState(
        channels={
            "dev": ChannelProgress(retry_after=1e308, failures=10**25),
            "stale": ChannelProgress(retry_after=1e308, failures=1),
        }
    )
    ch = Channel("dev", Pool.SYNCED, "Dev", "matched", "2026-12-01", make_ids("s", 2))
    rt = pool_routing(channels={"dev": ch})
    prune_compactor_state(state, rt)
    assert set(state.channels) == {"dev"}
    assert next_unit(rt, state, policy, 1_700_000_000.0, buffer_created_at={}) is None

    bad_utf8 = tmp_path / "bad-utf8"
    bad_utf8.write_text("#!/bin/sh\nprintf '\\377\\376\\n'\n", encoding="utf-8")
    bad_utf8.chmod(0o755)
    monkeypatch.setenv("AGENTKIT_COMPACTOR_CORE_BIN", str(bad_utf8))
    with pytest.raises(AgentKitMemoryError, match="unknown answer"):
        is_within_min_gap(100.0, policy, 200.0)

    bad_pct = tmp_path / "bad-pct"
    bad_pct.write_text(
        "#!/bin/sh\nprintf 'ok\\tpatrol\\t%%ff\\t2026-12-01\\n'\n", encoding="utf-8"
    )
    bad_pct.chmod(0o755)
    monkeypatch.setenv("AGENTKIT_COMPACTOR_CORE_BIN", str(bad_pct))
    with pytest.raises(AgentKitMemoryError, match="unknown answer"):
        select_patrol_unit(rt, {})

    wrong_key = tmp_path / "wrong-key"
    wrong_key.write_text(
        "#!/bin/sh\nprintf 'channel\\tother\\t1\\t1\\t0\\t0\\t\\t0\\n'\n",
        encoding="utf-8",
    )
    wrong_key.chmod(0o755)
    monkeypatch.setenv("AGENTKIT_COMPACTOR_CORE_BIN", str(wrong_key))
    with pytest.raises(AgentKitMemoryError, match="unknown answer"):
        record_channel_failure(state, "dev", now=100.0)

    noisy_err = tmp_path / "noisy-err"
    noisy_err.write_text(
        "#!/bin/sh\npython3 -c 'import sys; sys.stderr.write(\"e\" * 200000)'\nexit 2\n",
        encoding="utf-8",
    )
    noisy_err.chmod(0o755)
    monkeypatch.setenv("AGENTKIT_COMPACTOR_CORE_BIN", str(noisy_err))
    with pytest.raises(AgentKitMemoryError, match="failed with 2"):
        next_unit(rt, state, policy, 1_700_000_000.0, buffer_created_at={})

    wrong_kind = tmp_path / "wrong-kind"
    wrong_kind.write_text(
        "#!/bin/sh\nprintf 'ok\\tpatrol\\tdev\\t2026-12-01\\n'\n", encoding="utf-8"
    )
    wrong_kind.chmod(0o755)
    monkeypatch.setenv("AGENTKIT_COMPACTOR_CORE_BIN", str(wrong_kind))
    with pytest.raises(AgentKitMemoryError, match="unknown answer"):
        select_flush_unit(rt, {}, policy)


def test_lazy_miss_counts_and_deferred_patrol_wire_protocol() -> None:
    now = 1_700_000_000.0
    policy = _policy(
        drawer_soft_max=5,
        buffer_high=3,
        buffer_max_age_hours=6.0,
        patrol_interval_hours=0.1,
        min_gap_minutes=10.0,
    )
    buf = make_ids("s", 2)
    ch_global = Channel("global", Pool.SYNCED, "Global", "always", "2026-12-01", ())
    ch_dev = Channel(
        "dev", Pool.SYNCED, "Dev", "matched", "2026-12-01", make_ids("s", 8)
    )
    rt = pool_routing(channels={"global": ch_global, "dev": ch_dev}, buffer_ids=buf)

    calls = 0

    def load_misses() -> dict[str, int]:
        nonlocal calls
        calls += 1
        return {"dev": 9}

    deferred_state = CompactorState(
        last_run_at=now - 1000.0, last_patrol_at=now - 1000.0
    )
    u_over = next_unit(
        rt,
        deferred_state,
        policy,
        now,
        miss_counts=load_misses,
        buffer_created_at={b: now - 60.0 for b in buf},
    )
    assert u_over is not None and u_over.kind == "oversized" and u_over.channel == "dev"
    assert calls == 0

    record_channel_completed(
        deferred_state,
        "dev",
        member_count=4,
        policy=policy,
        now=now - 700.0,
        was_patrol=True,
        was_oversized=True,
    )
    assert deferred_state.channels["dev"].no_progress_until == 0.0
    assert deferred_state.channels["dev"].small_streak == 1

    small_ch = Channel(
        "dev", Pool.SYNCED, "Dev", "matched", "2026-12-01", make_ids("s", 4)
    )
    rt_small = pool_routing(
        channels={"global": ch_global, "dev": small_ch}, buffer_ids=buf
    )
    u_fallback = next_unit(
        rt_small,
        deferred_state,
        policy,
        now,
        miss_counts=load_misses,
        buffer_created_at={b: now - 60.0 for b in buf},
    )
    assert (
        u_fallback is not None
        and u_fallback.kind == "patrol"
        and u_fallback.channel == "dev"
    )
    assert calls == 1


def test_global_never_accumulates_small_streak_and_min_gap_edges() -> None:
    policy = _policy(drawer_soft_min=5, min_gap_minutes=10.0)
    state = CompactorState()
    record_channel_completed(
        state,
        "global",
        member_count=0,
        policy=policy,
        now=1000.0,
        was_patrol=True,
        was_oversized=False,
    )
    assert state.channels["global"].small_streak == 0
    assert not is_within_min_gap(0.0, policy, 100.0)
    assert is_within_min_gap(1000.0, policy, 1599.9)
    assert not is_within_min_gap(1000.0, policy, 1600.0)
    assert is_within_min_gap(1000.0, _policy(min_gap_minutes=0.0), 999.0)


def test_drainer_env_forwards_compactor_core_bin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGENTKIT_COMPACTOR_CORE_BIN", "/custom/agentkit-compactor-core")
    assert _drainer_env()["AGENTKIT_COMPACTOR_CORE_BIN"] == (
        "/custom/agentkit-compactor-core"
    )
