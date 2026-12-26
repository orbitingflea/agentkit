"""Tests for lazy patrol signal loading and local compactor due checks."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import agentkit.memory._lint as lint_mod
from agentkit.memory import (
    CompactorConfig,
    FileOp,
    Pool,
    PublishRequest,
    SeatProfile,
    ValidationError,
    format_channel,
    init_v3_pool,
    publish,
)
from agentkit.memory._compactor import select_unit
from agentkit.memory._compactor_context import load_pool_snapshot
from agentkit.memory._compactor_due import spawn_due_compactors
from agentkit.memory._compactor_scheduler import (
    CompactorState,
    next_unit,
    save_compactor_state,
)
from agentkit.memory._routing import Channel, PoolRouting
from agentkit.memory._stats_signals import ChannelSignal
from agentkit.memory._store import load_pool_items
from tests.memory._support import SMALL_DRAWERS, append_a1, host_config


def _make_ids(prefix: str, count: int) -> tuple[str, ...]:
    alphabet = "0123456789abcdefghjkmnpqrstvwxyz"
    out: list[str] = []
    for i in range(count):
        seq = alphabet[(i // 1024) % 32] + alphabet[(i // 32) % 32] + alphabet[i % 32]
        out.append(f"{prefix}-03k9ma10{seq}")
    return tuple(out)


def _routing(
    *,
    channels: dict[str, Channel],
    buffer_ids: tuple[str, ...] = (),
) -> PoolRouting:
    item_ids = tuple(
        sorted({*buffer_ids, *(m for ch in channels.values() for m in ch.members)})
    )
    return PoolRouting(
        pool=Pool.SYNCED,
        root=Path("/tmp/fake-synced"),
        item_ids=item_ids,
        channels=channels,
        buffer_ids=buffer_ids,
        conflicts=(),
        redirects=(),
    )


def test_select_unit_computes_miss_counts_only_when_patrol_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1_700_000_000.0
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED, checked_date="2026-12-02")
    cfg = host_config(
        tmp_path / "state",
        synced=synced,
        compactor={
            **SMALL_DRAWERS,
            "patrol_interval_hours": 4.0,
            "min_gap_minutes": 10.0,
        },
    )
    i1, _ = append_a1(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        keywords="alpha",
        summary="Alpha fact",
        sources=("repo:a.md#L1#sha:0123456789ab",),
        body="Alpha body.",
    )
    i2, _ = append_a1(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        keywords="beta",
        summary="Beta fact",
        sources=("repo:b.md#L1#sha:0123456789ac",),
        body="Beta body.",
    )
    publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=cfg.paths.state_dir,
            ops=(
                FileOp(
                    rel_path="v3/channels/alpha.md",
                    content=format_channel(
                        slug="alpha",
                        label="Alpha",
                        scan="matched",
                        checked="2026-12-01",
                        members=(i1,),
                        pool=Pool.SYNCED,
                    ).encode("utf-8"),
                ),
                FileOp(
                    rel_path="v3/channels/beta.md",
                    content=format_channel(
                        slug="beta",
                        label="Beta",
                        scan="matched",
                        checked="2026-12-01",
                        members=(i2,),
                        pool=Pool.SYNCED,
                    ).encode("utf-8"),
                ),
            ),
            auto_commit=False,
        )
    )
    snap = load_pool_snapshot(
        synced, Pool.SYNCED, synced_root=None, state_dir=cfg.paths.state_dir
    )
    signal_calls = 0

    def fake_signals(*_args: object, **_kwargs: object) -> dict[str, ChannelSignal]:
        nonlocal signal_calls
        signal_calls += 1
        return {
            "global": ChannelSignal("global", miss_count_14d=0),
            "alpha": ChannelSignal("alpha", miss_count_14d=1),
            "beta": ChannelSignal("beta", miss_count_14d=5),
        }

    monkeypatch.setattr(
        "agentkit.memory._compactor.compute_channel_signals", fake_signals
    )

    idle_state = CompactorState(last_run_at=now - 1200.0, last_patrol_at=now - 3600.0)
    assert (
        select_unit(
            snap,
            mode="auto",
            channel=None,
            state=idle_state,
            config=cfg,
            state_dir=cfg.paths.state_dir,
            now=now,
        )
        is None
    )
    assert signal_calls == 0

    due_state = CompactorState(
        last_run_at=now - 1200.0, last_patrol_at=now - 5 * 3600.0
    )
    patrol = select_unit(
        snap,
        mode="auto",
        channel=None,
        state=due_state,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        now=now,
    )
    assert patrol is not None and patrol.kind == "patrol" and patrol.channel == "beta"
    assert signal_calls == 1

    explicit = select_unit(
        snap,
        mode="patrol",
        channel=None,
        state=idle_state,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        now=now,
    )
    assert (
        explicit is not None
        and explicit.kind == "patrol"
        and explicit.channel == "beta"
    )
    assert signal_calls == 2

    defer_policy = CompactorConfig(
        enabled=True,
        profile=SeatProfile(name="compactor", runner="claude", model="m"),
        patrol_interval_hours=0.1,
        min_gap_minutes=10.0,
        buffer_max_age_hours=1.0,
    )
    buf_id = _make_ids("s", 1)[0]
    rt_defer = _routing(
        channels={
            "alpha": Channel(
                "alpha", Pool.SYNCED, "Alpha", "matched", "2026-12-01", (i1,)
            )
        },
        buffer_ids=(buf_id,),
    )
    st_defer = CompactorState(last_run_at=now - 700.0, last_patrol_at=now - 700.0)
    preempted = next_unit(
        rt_defer,
        st_defer,
        defer_policy,
        now,
        miss_counts=lambda: pytest.fail("deferred patrol preempted by buffer"),
        buffer_created_at={buf_id: now - 7200.0},
    )
    assert preempted is not None and preempted.kind == "buffer"


def test_spawn_due_compactors_skips_synced_overlay_for_local_and_keeps_local_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1_700_000_000.0
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    cfg = host_config(
        state,
        synced=synced,
        local=local,
        compactor={
            **SMALL_DRAWERS,
            "patrol_interval_hours": 4.0,
            "min_gap_minutes": 10.0,
        },
    )
    for pool in (Pool.SYNCED, Pool.LOCAL):
        save_compactor_state(
            state,
            pool,
            CompactorState(last_run_at=now - 1200.0, last_patrol_at=now - 3600.0),
        )

    calls: list[tuple[Pool, Path | None]] = []
    real_load = load_pool_snapshot

    def spy_load(
        pool_root: Path,
        pool: Pool,
        *,
        synced_root: Path | None,
        state_dir: Path,
    ):
        calls.append((pool, synced_root))
        return real_load(pool_root, pool, synced_root=synced_root, state_dir=state_dir)

    monkeypatch.setattr(
        "agentkit.memory._compactor_due.load_host_config", lambda *_a, **_kw: cfg
    )
    monkeypatch.setattr("agentkit.memory._compactor_due.load_pool_snapshot", spy_load)
    monkeypatch.setattr(
        "agentkit.memory._compactor.compute_channel_signals",
        lambda *_a, **_kw: pytest.fail(
            "compute_channel_signals must not run on idle tick"
        ),
    )

    out = spawn_due_compactors(state, spawn=False, now=now)
    assert out == {"synced": {"status": "noop"}, "local": {"status": "noop"}}
    assert calls == [(Pool.SYNCED, None), (Pool.LOCAL, None)]

    (local / "v3" / "items" / "l-03k9ma10001.md").write_text(
        "not valid frontmatter\n", encoding="utf-8"
    )
    warnings: list[str] = []
    out_err = spawn_due_compactors(state, spawn=False, now=now, warnings=warnings)
    assert out_err["local"]["status"] == "error"
    assert warnings and "compactor spawn local failed" in warnings[0]


def test_load_pool_snapshot_single_pass_parity_and_unreadable_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced = tmp_path / "synced"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED, checked_date="2026-12-02")
    i1, _ = append_a1(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="alpha",
        summary="Alpha fact",
        sources=("repo:a.md#L1#sha:0123456789ab",),
        body="Alpha body.",
    )
    i2, _ = append_a1(
        synced,
        Pool.SYNCED,
        state_dir=state,
        keywords="beta",
        summary="Beta fact",
        sources=("repo:b.md#L1#sha:0123456789ac",),
        body="Beta body.",
    )
    (synced / "v3" / "items" / ".gitkeep").write_bytes(b"")
    expected = {it.id: it for it in load_pool_items(synced, Pool.SYNCED)}

    read_counts: dict[Path, int] = {}
    real_read = lint_mod.read_regular_bytes

    def counting_read(path: os.PathLike[str] | str) -> bytes | None:
        key = Path(path)
        read_counts[key] = read_counts.get(key, 0) + 1
        return real_read(path)

    monkeypatch.setattr(lint_mod, "read_regular_bytes", counting_read)
    monkeypatch.setattr(
        "agentkit.memory._compactor_context.load_pool_items",
        lambda *_a, **_kw: pytest.fail("primary pool must not re-read items"),
    )

    snap = load_pool_snapshot(synced, Pool.SYNCED, synced_root=None, state_dir=state)
    assert snap.items == expected
    assert list(snap.items) == list(expected)
    assert "v3/items/.gitkeep" in snap.before_files
    for iid in (i1, i2):
        assert read_counts[synced / "v3" / "items" / f"{iid}.md"] == 1

    item_path = synced / "v3" / "items" / f"{i1}.md"
    if os.geteuid() != 0:
        os.chmod(item_path, 0o000)
        try:
            with pytest.raises(ValidationError, match="cannot read synced store"):
                load_pool_snapshot(
                    synced, Pool.SYNCED, synced_root=None, state_dir=state
                )
        finally:
            os.chmod(item_path, 0o600)
    else:

        def fail_item(path: os.PathLike[str] | str) -> bytes | None:
            if Path(path) == item_path:
                raise PermissionError(13, "Permission denied", str(path))
            return real_read(path)

        with monkeypatch.context() as mp:
            mp.setattr(lint_mod, "read_regular_bytes", fail_item)
            with pytest.raises(ValidationError, match="cannot read synced store"):
                load_pool_snapshot(
                    synced, Pool.SYNCED, synced_root=None, state_dir=state
                )

    item_path.write_bytes(b"\xff\xfeinvalid")
    with pytest.raises(ValidationError, match="not valid UTF-8"):
        load_pool_snapshot(synced, Pool.SYNCED, synced_root=None, state_dir=state)
