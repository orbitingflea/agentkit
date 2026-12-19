"""Tests for `NameSync` planning, `Limits`, `Pacer`, anti-jitter, and model invariants."""

from __future__ import annotations

import ast
import asyncio
import random
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast

import pytest
from support.names_fakes import FakeClock, FakePlatformPort, FakeSource, settle_names

from agentkit.chat._discord_names import STATUS_PREFIXES, DiscordCodec
from agentkit.chat._names import Limits, NameSync
from agentkit.chat._names_ledger import Ledger, Pacer
from agentkit.chat._names_model import (
    Archived,
    Gone,
    LedgerState,
    Live,
    WriteLimited,
    WriteOk,
)

BELL = STATUS_PREFIXES["blocked"]
RUN = STATUS_PREFIXES["in_progress"]
DONE = STATUS_PREFIXES["done"]
REPO_ROOT = Path(__file__).resolve().parents[2]


@asynccontextmanager
async def _running_sync(
    source: FakeSource,
    port: Any,
    clock: FakeClock,
    *,
    data_dir: Path | None = None,
    codec: DiscordCodec | None = None,
    limits: Limits | None = None,
    sleep: Any = asyncio.sleep,
) -> AsyncGenerator[NameSync]:
    sync = NameSync(
        codec or DiscordCodec(),
        source,
        limits=limits
        or Limits(
            delay=30.0, unblock_delay=60.0, window=600.0, cap=2, pacer_rate=100.0
        ),
        data_dir=data_dir,
        clock=clock,
        sleep=sleep,
    )
    sync.start(port)
    try:
        yield sync
    finally:
        await sync.stop()


def test_limits_validates_reserve_type_and_negative_values() -> None:
    assert Limits(cap=2).reserve == 1
    assert Limits(cap=1).reserve == 0
    with pytest.raises(TypeError, match="reserve"):
        Limits(reserve=cast(Any, "1"))
    with pytest.raises(TypeError, match="reserve"):
        Limits(reserve=True)
    with pytest.raises(ValueError, match="reserve"):
        Limits(cap=2, reserve=-5)
    with pytest.raises(ValueError, match="reserve"):
        Limits(cap=2, reserve=2)


@pytest.mark.parametrize(
    "rel",
    [
        "src/agentkit/chat/_names.py",
        "src/agentkit/chat/_names_ledger.py",
        "src/agentkit/chat/_names_model.py",
        "src/agentkit/chat/_names_thread.py",
    ],
)
def test_names_modules_import_nothing_from_discord(rel: str) -> None:
    tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".", 1)[0] != "discord"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".", 1)[0] != "discord"


def test_pacer_handles_backward_clock_step() -> None:
    async def run() -> None:
        clock = FakeClock(5000.0)
        sleeps: list[float] = []

        async def fake_sleep(dt: float) -> None:
            sleeps.append(dt)

        pacer = Pacer(rate=1.0, burst=2, clock=clock, sleep=fake_sleep)
        await pacer.acquire()
        await pacer.acquire()
        assert sleeps == []
        clock.now -= 3600.0
        await pacer.acquire()
        assert sleeps == [1.0]

    asyncio.run(run())


def test_pacer_charges_both_read_and_write_calls() -> None:
    async def run() -> None:
        clock = FakeClock(1000.0)
        calls: list[tuple[float, str, str]] = []
        wire = {str(i): "old" for i in range(5)}

        class _Port:
            async def read(self, key: str) -> Any:
                calls.append((clock.now, "GET", key))
                return Live(wire[key])

            async def write(
                self,
                key: str,
                name: str,
                *,
                is_stale: Callable[[], bool] | None = None,
            ) -> Any:
                calls.append((clock.now, "PATCH", key))
                wire[key] = name
                return WriteOk()

        async def never_wake(_dt: float) -> None:
            await asyncio.Event().wait()

        source = FakeSource(dict(wire))
        lim = Limits(pacer_rate=1.0, pacer_burst=5)
        async with _running_sync(
            source, _Port(), clock, limits=lim, sleep=never_wake
        ) as sync:
            for key in wire:
                sync.on_active(key)
            await settle_names(sync)
            for key in wire:
                sync.desire(key, BELL)
            await settle_names(sync)
            clock.now += 30.0
            for key in wire:
                sync.wake(key)
            for _ in range(50):
                await asyncio.sleep(0.002)
                if len(calls) >= 5:
                    break
            assert len(calls) == 5

    asyncio.run(run())


def test_completion_time_plus_2s_prevents_early_429(tmp_path: Path) -> None:
    async def run() -> None:
        clock = FakeClock(1000.0)
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = "topic"
        port.rtt = 8.0
        source = FakeSource({"1": "topic"})
        async with _running_sync(source, port, clock, data_dir=tmp_path) as sync:
            sync.desire("1", BELL)
            await settle_names(sync)
            clock.now = 1030.0
            sync.wake("1")
            await settle_names(sync)
            assert port.wire["1"] == f"{BELL}topic"
            view = sync.inspect("1")
            assert view is not None and view.slots == (1040.0,)

            clock.now = 1050.0
            source.set_desired("1", "renamed")
            sync.title_changed("1")
            await settle_names(sync)
            assert port.wire["1"] == f"{BELL}renamed"
            view2 = sync.inspect("1")
            assert view2 is not None and view2.slots == (1040.0, 1060.0)

            clock.now = 1631.0
            source.set_desired("1", "third")
            sync.title_changed("1")
            await settle_names(sync)
            assert port.wire["1"] == f"{BELL}renamed"
            assert port.budget_429s == 0

            clock.now = 1640.0
            sync.wake("1")
            await settle_names(sync)
            assert port.wire["1"] == f"{BELL}third"
            assert port.budget_429s == 0

    asyncio.run(run())


def test_anti_jitter_policy(tmp_path: Path) -> None:
    async def run() -> None:
        clock = FakeClock(1000.0)
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = f"{BELL}topic"
        source = FakeSource({"1": "topic"})
        async with _running_sync(source, port, clock, data_dir=tmp_path) as sync:
            sync.on_active("1")
            sync.desire("1", RUN)
            await settle_names(sync)
            clock.now += 38.0
            sync.desire("1", BELL)
            await settle_names(sync)
            assert len(port.writes) == 0

            port.wire["2"] = "work"
            source.titles["2"] = "work"
            sync.on_active("1")
            sync.on_active("2")
            sync.desire("2", BELL)
            clock.now += 30.0
            sync.wake("2")
            await settle_names(sync)
            assert port.wire["2"] == f"{BELL}work"
            assert len([w for w in port.writes if w[1] == "2"]) == 1
            clock.now += 120.0
            sync.desire("2", RUN)
            clock.now += 65.0
            sync.wake("2")
            await settle_names(sync)
            assert port.wire["2"] == f"{BELL}work"
            clock.now += 300.0
            sync.desire("2", BELL)
            await settle_names(sync)
            assert len([w for w in port.writes if w[1] == "2"]) == 1

            clock.now += 1200.0
            sync.desire("2", RUN)
            await settle_names(sync)
            clock.now += 59.0
            sync.wake("2")
            await settle_names(sync)
            assert port.wire["2"] == f"{BELL}work"
            clock.now += 1.0
            sync.wake("2")
            await settle_names(sync)
            assert port.wire["2"] == f"{RUN}work"

    asyncio.run(run())


def test_j1_replay_title_uses_reserved_slot_with_zero_refusals(tmp_path: Path) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = "starter"
        source = FakeSource({"1": "starter"})
        lim = Limits(
            delay=30.0, unblock_delay=10.0, window=600.0, cap=2, pacer_rate=1000.0
        )
        async with _running_sync(
            source, port, clock, data_dir=tmp_path, limits=lim
        ) as sync:
            sync.created("1", "starter")
            sync.desire("1", BELL)
            clock.now += 30.0
            sync.wake("1")
            await settle_names(sync)
            assert port.wire["1"] == f"{BELL}starter"
            clock.now += 305.0
            sync.desire("1", RUN)
            clock.now += 15.0
            sync.wake("1")
            await settle_names(sync)
            assert port.wire["1"] == f"{BELL}starter"
            clock.now += 4.0
            source.set_desired("1", "t3code refactor")
            sync.title_changed("1")
            await settle_names(sync)
            assert port.wire["1"] == f"{RUN}t3code refactor"
            assert [name for _, _, name in port.writes] == [
                f"{BELL}starter",
                f"{RUN}t3code refactor",
            ]
            assert port.budget_429s == 0

    asyncio.run(run())


def test_randomized_model_preserves_invariants(tmp_path: Path) -> None:
    async def run() -> None:
        rng = random.Random(42)
        clock = FakeClock(10_000.0)
        lim = Limits(
            delay=30.0,
            unblock_delay=60.0,
            hold=300.0,
            window=600.0,
            cap=2,
            pacer_rate=1000.0,
        )
        codec = DiscordCodec()
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = "init"
        source = FakeSource(
            titles={"1": "init"}, autos={"1": 0}, created_at={"1": clock.now}
        )
        sync = NameSync(codec, source, limits=lim, data_dir=tmp_path, clock=clock)
        sync.start(port)
        sync.created("1", "init")
        hold_until = clock.now + 300.0
        hold_broken = False
        badges = ["", BELL, RUN, DONE]

        for step in range(80):
            clock.now += rng.choice([5.0, 15.0, 35.0, 70.0, 200.0])
            action = rng.choice(
                [
                    "badge",
                    "badge",
                    "title",
                    "human",
                    "unclear",
                    "limited",
                    "restart",
                    "noop",
                ]
            )
            if action == "badge":
                sync.desire("1", rng.choice(badges))
            elif action == "title":
                source.set_desired("1", f"auto-{step}", auto=step + 1)
                sync.title_changed("1")
                hold_broken = True
            elif action == "human":
                new_h = f"human-{step}"
                port.wire["1"] = new_h
                sync.thread_update("1")
                hold_broken = True
            elif action == "unclear":
                port.next_write_result.append(
                    rng.choice(["unclear_landed", "unclear_lost"])
                )
            elif action == "limited":
                port.next_write_result.append(WriteLimited(retry_after=15.0))
            elif action == "restart":
                view = sync.inspect("1")
                cur_badge = None if view is None else view.badge
                await sync.stop()
                sync = NameSync(
                    codec, source, limits=lim, data_dir=tmp_path, clock=clock
                )
                sync.start(port)
                if cur_badge is not None:
                    sync.desire("1", cur_badge)
            sync.wake("1")
            await settle_names(sync, 20)
            if not hold_broken and clock.now < hold_until:
                assert len(port.writes) == 0

        final_view = sync.inspect("1")
        final_badge = None if final_view is None else final_view.badge
        for _ in range(15):
            clock.now += 100.0
            sync.wake("1")
            await settle_names(sync, 20)
        assert port.wire["1"] == codec.compose(source.titles["1"], final_badge or "")
        assert port.budget_429s == 0
        await sync.stop()

    asyncio.run(run())


def test_restart_parked_zero_calls_pacer_and_budget_carried_over(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        clock = FakeClock(5000.0)
        lim = Limits(
            delay=30.0,
            unblock_delay=60.0,
            window=600.0,
            cap=2,
            pacer_rate=1.0,
            pacer_burst=5,
        )
        Ledger(tmp_path).save(
            LedgerState(slots={"50": [clock.now - 20.0, clock.now - 10.0]})
        )
        sleep_calls: list[float] = []

        async def fake_sleep(dt: float) -> None:
            sleep_calls.append(dt)
            clock.now += dt

        port = FakePlatformPort(clock, cap=2, window=600.0)
        source = FakeSource({"50": "busy"})
        active: dict[str, str] = {"50": "busy"}
        port.wire["50"] = "busy"
        for i in range(51, 60):
            k = str(i)
            port.wire[k] = active[k] = f"live-{i}"
            source.titles[k] = f"old-{i}"

        async with _running_sync(
            source, port, clock, data_dir=tmp_path, limits=lim, sleep=fake_sleep
        ) as sync:
            for i in range(50):
                sync.park(str(i), "archived")
            sync.desire("50", BELL)
            for k in active:
                sync.on_active(k)
            for k in (str(i) for i in range(60)):
                if k not in active:
                    sync.park(k, "archived", if_exists=True)
            await settle_names(sync, 60)
            read_keys = {k for _, k in port.reads}
            assert read_keys.isdisjoint({str(i) for i in range(50)})
            assert port.wire["50"] == "busy"
            assert not [w for w in port.writes if w[1] == "50"]
            assert len(port.reads) == 10
            assert len(sleep_calls) >= 5

    asyncio.run(run())


def test_desire_keeps_archived_and_gone_threads_parked(tmp_path: Path) -> None:
    async def run() -> None:
        clock = FakeClock(10_000.0)
        reads: list[str] = []

        class _Port:
            async def read(self, key: str) -> Any:
                reads.append(key)
                return Gone() if key == "gone" else Archived()

            async def write(
                self,
                key: str,
                name: str,
                *,
                is_stale: Callable[[], bool] | None = None,
            ) -> Any:
                raise AssertionError("parked thread must not write")

        source = FakeSource({"arch": "task", "gone": "deleted"})
        async with _running_sync(source, _Port(), clock, data_dir=tmp_path) as sync:
            sync.park("arch", "archived")
            sync.desire("arch", "")
            sync.desire("gone", BELL)
            await settle_names(sync)
            gone_view = sync.inspect("gone")
            assert gone_view is not None and gone_view.park == "gone"
            assert reads == ["gone"]
            sync.desire("gone", DONE)
            sync.desire("gone", RUN)
            await settle_names(sync)
            assert reads == ["gone"]
            arch_view = sync.inspect("arch")
            assert arch_view is not None and arch_view.park == "archived"

    asyncio.run(run())
