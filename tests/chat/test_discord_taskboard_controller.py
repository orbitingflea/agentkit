"""Tests for Discord `TaskboardController` public API, auth, autocomplete, and wiring."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import discord
import pytest
from support.chat import chat
from support.discord_harness import make_task, walk_buttons, walk_texts

import agentkit.chat._discord_taskboard as tb_mod
from agentkit.chat import Core, MockRuntime
from agentkit.chat._discord_taskboard import (
    AUTOCOMPLETE_CACHE_TTL,
    AUTOCOMPLETE_TIMEOUT,
    BoardState,
    TaskboardConfig,
    TaskboardController,
    TaskboardError,
    TaskItem,
    encode_action,
)
from agentkit.chat.discord import DiscordAdapter


class _FakeInteraction:
    def __init__(
        self,
        *,
        guild_id: int | None = 1,
        user_id: int = 7,
        kind: Any = discord.InteractionType.application_command,
        data: dict[str, Any] | None = None,
    ) -> None:
        self.guild_id = guild_id
        self.user = SimpleNamespace(id=user_id)
        self.type = kind
        self.data = data or {}
        self.deferred: list[dict[str, Any]] = []
        self.messages: list[tuple[str, dict[str, Any]]] = []
        self.sent: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.edits: list[dict[str, Any]] = []

        async def defer(*, ephemeral: bool = False) -> None:
            self.deferred.append({"ephemeral": ephemeral})

        async def send_message(content: str, **kw: Any) -> None:
            self.messages.append((content, kw))

        async def send(*args: Any, **kw: Any) -> None:
            self.sent.append((args, kw))

        self.response = SimpleNamespace(defer=defer, send_message=send_message)
        self.followup = SimpleNamespace(send=send)

    async def edit_original_response(self, **kw: Any) -> None:
        self.edits.append(kw)


def _btn_ix(cid: str | None, *, user_id: int = 7) -> _FakeInteraction:
    return _FakeInteraction(
        guild_id=1,
        user_id=user_id,
        kind=discord.InteractionType.component,
        data={"custom_id": cid},
    )


class _StubProvider:
    def __init__(self, tasks: list[TaskItem] | Exception) -> None:
        self.result = tasks

    async def fetch_tasks(self) -> list[TaskItem]:
        if isinstance(self.result, Exception):
            raise self.result
        return list(self.result)


class _SpyDiscordClient(discord.Client):
    """Real `discord.Client` with in-memory lifecycle for CommandTree wiring tests."""

    def __init__(self) -> None:
        super().__init__(intents=discord.Intents.default())
        self.started = threading.Event()
        self.run_loop: asyncio.AbstractEventLoop | None = None
        self._stop_ev: asyncio.Event | None = None

    async def __aenter__(self) -> Self:
        self._stop_ev = asyncio.Event()
        return self

    async def __aexit__(
        self, exc_type: object, exc_value: object, traceback: object
    ) -> None:
        _ = (exc_type, exc_value, traceback)
        await self.close()

    async def start(self, token: str, **kw: Any) -> None:
        _ = (token, kw)
        assert self._stop_ev is not None
        self.run_loop = asyncio.get_running_loop()
        self.started.set()
        await self._stop_ev.wait()

    async def close(self) -> None:
        if self._stop_ev is not None:
            self._stop_ev.set()

    async def wait_until_ready(self) -> None:
        pass


def test_controller_command_button_autocomplete_auth_and_thread_links(
    tmp_path: Path,
) -> None:
    provider = _StubProvider([])
    adapter = DiscordAdapter(token="t", guild_ids=(1, 2))
    with Core(data_dir=tmp_path, adapter=adapter) as core:
        allowed, _ = core.ensure_thread("discord-1-20", "555666777", title="Allowed")
        disallowed, _ = core.ensure_thread("discord-999-20", "888999000", title="Other")
        other_pfx, _ = core.ensure_thread("web-1-20", "111222333", title="Other Prefix")
        non_sf, _ = core.ensure_thread("discord-1-20", "room-alpha", title="Non SF")
        provider.result = [
            make_task(
                "t-1",
                state="blocked",
                projects=("agentkit-chat",),
                thread_key=allowed.id,
                ask="Need approval?",
            ),
            make_task(
                "t-2",
                state="in_progress",
                projects=("agentkit-chat", "ops"),
                thread_key=disallowed.id,
                overview="Disallowed guild",
            ),
            make_task(
                "t-3", state="todo", projects=("other",), thread_key=other_pfx.id
            ),
            make_task("t-4", state="todo", projects=("other",), thread_key=non_sf.id),
            make_task(
                "t-5", state="done", projects=("other",), thread_key="../not-an-id"
            ),
            make_task(
                "t-6", state="done", projects=("other",), thread_key="unknown-id"
            ),
        ]
        controller = TaskboardController(
            TaskboardConfig(command=("true",), page_size=4),
            guild_ids=frozenset({1, 2}),
            allowed_user_ids=frozenset({7}),
            get_core=lambda: core,
            provider=provider,
        )

        # Direct public resolution check.
        assert controller.resolve_thread_mention(core, allowed.id) == "<#555666777>"
        assert controller.resolve_thread_mention(core, disallowed.id) is None
        assert controller.resolve_thread_mention(core, other_pfx.id) is None
        assert controller.resolve_thread_mention(core, non_sf.id) is None
        assert controller.resolve_thread_mention(core, "../not-an-id") is None
        assert controller.resolve_thread_mention(core, "unknown-id") is None

        # Register on a real CommandTree for both guilds.
        client = _SpyDiscordClient()
        tree = discord.app_commands.CommandTree(client)
        controller.register(tree)
        for gid in (1, 2):
            assert [
                c.name for c in tree.get_commands(guild=discord.Object(id=gid))
            ] == ["taskboard"]

        async def scenario() -> None:
            # 1. Unauthorized slash commands (wrong guild, DM, wrong user).
            for bad in (
                _FakeInteraction(guild_id=999, user_id=7),
                _FakeInteraction(guild_id=None, user_id=7),
                _FakeInteraction(guild_id=1, user_id=88),
            ):
                await controller.on_command(bad, "active", None)
                assert bad.messages and bad.messages[0][1]["ephemeral"] is True
                assert not bad.deferred

            # 2. Authorized slash command renders ephemeral Components V2 card.
            cmd_ix = _FakeInteraction(guild_id=1, user_id=7)
            await controller.on_command(cmd_ix, "active", None)
            assert cmd_ix.deferred == [{"ephemeral": True}]
            assert len(cmd_ix.sent) == 1 and cmd_ix.sent[0][1]["ephemeral"] is True
            view = cmd_ix.sent[0][1]["view"]
            assert isinstance(view, discord.ui.LayoutView)

            # 3. Row-1 expand updates in place with resolved <#555666777>.
            row_btns = walk_buttons(view)
            expand_cid = row_btns[0].custom_id
            btn_ix = _btn_ix(expand_cid)
            await controller.on_interaction(btn_ix)
            assert btn_ix.deferred == [{"ephemeral": False}] and len(btn_ix.edits) == 1
            assert any(
                "<#555666777>" in txt for txt in walk_texts(btn_ix.edits[0]["view"])
            )

            # 4. Disallowed guild, non-snowflake (t-4 before t-3), other prefix, bad & unknown keys never link.
            for cid, expected_id, forbidden in (
                (row_btns[1].custom_id, "`t-2`", "888999000"),
                (row_btns[2].custom_id, "`t-4`", "room-alpha"),
                (row_btns[3].custom_id, "`t-3`", "111222333"),
                (
                    encode_action(
                        "t", BoardState(filter="done", expanded="t-5"), task_id="t-5"
                    ),
                    "`t-5`",
                    "<#",
                ),
                (
                    encode_action(
                        "t", BoardState(filter="done", expanded="t-6"), task_id="t-6"
                    ),
                    "`t-6`",
                    "<#",
                ),
            ):
                ix = _btn_ix(cid)
                await controller.on_interaction(ix)
                txts = walk_texts(ix.edits[0]["view"])
                assert any(expected_id in t for t in txts)
                assert not any(forbidden in t or "<#" in t for t in txts)

            # 5. Unauthorized button, malformed tb: id, and non-tb: interactions.
            unauth = _btn_ix(expand_cid, user_id=99)
            await controller.on_interaction(unauth)
            assert unauth.messages and unauth.messages[0][1]["ephemeral"] is True

            bad_tb = _btn_ix("tb:bogus")
            await controller.on_interaction(bad_tb)
            assert bad_tb.messages

            other = _btn_ix("other:button")
            await controller.on_interaction(other)
            assert not other.deferred and not other.messages

            # 6. Autocomplete auth and results.
            assert (
                await controller.on_autocomplete(
                    _FakeInteraction(guild_id=999, user_id=7), "agent"
                )
                == []
            )
            assert (
                await controller.on_autocomplete(
                    _FakeInteraction(guild_id=1, user_id=99), "agent"
                )
                == []
            )
            assert await controller.on_autocomplete(
                _FakeInteraction(guild_id=1, user_id=7), "agent"
            ) == ["agentkit-chat"]

            # 7. Provider failure returns ephemeral error notice & autocomplete returns [].
            provider.result = TaskboardError("backend unavailable")
            err_cmd = _FakeInteraction(guild_id=1, user_id=7)
            await controller.on_command(err_cmd, "active", None)
            assert "backend unavailable" in err_cmd.sent[0][0][0]
            assert err_cmd.sent[0][1]["ephemeral"] is True

            err_btn = _btn_ix(expand_cid)
            await controller.on_interaction(err_btn)
            assert not err_btn.edits and "backend unavailable" in err_btn.sent[0][0][0]
            assert err_btn.sent[0][1]["ephemeral"] is True
            assert (
                await controller.on_autocomplete(
                    _FakeInteraction(guild_id=1, user_id=7), ""
                )
                == []
            )
            await controller.aclose()

        asyncio.run(scenario())


def test_autocomplete_caches_and_coalesces_concurrent_keystrokes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tb_mod, "AUTOCOMPLETE_CACHE_TTL", 0.08)
    assert AUTOCOMPLETE_CACHE_TTL > 0
    calls = 0
    batches = [
        [
            make_task("t-1", projects=("agentkit-chat", "alpha")),
            make_task("t-2", projects=("ops",)),
        ],
        [make_task("t-1", projects=("agentkit-chat", "beta"))],
    ]

    class _CountingProvider:
        def __init__(self) -> None:
            self.entered: asyncio.Event | None = None
            self.release: asyncio.Event | None = None

        async def fetch_tasks(self) -> list[TaskItem]:
            nonlocal calls
            idx = calls
            calls += 1
            if idx == 0:
                assert self.entered is not None and self.release is not None
                self.entered.set()
                await self.release.wait()
            return batches[min(idx, len(batches) - 1)]

    provider = _CountingProvider()
    controller = TaskboardController(
        TaskboardConfig(command=("true",), page_size=4),
        guild_ids=frozenset({1}),
        allowed_user_ids=frozenset({7}),
        provider=provider,
    )
    ix = _FakeInteraction(guild_id=1, user_id=7)

    async def scenario() -> None:
        provider.entered, provider.release = asyncio.Event(), asyncio.Event()
        tasks = [
            asyncio.create_task(controller.on_autocomplete(ix, q))
            for q in ("a", "ag", "op")
        ]
        await provider.entered.wait()
        await asyncio.sleep(0)
        assert calls == 1
        provider.release.set()
        assert await asyncio.gather(*tasks) == [
            ["agentkit-chat", "alpha"],
            ["agentkit-chat"],
            ["ops"],
        ]
        assert calls == 1

        assert await controller.on_autocomplete(ix, "agent") == ["agentkit-chat"]
        assert await controller.on_autocomplete(ix, "") == [
            "agentkit-chat",
            "alpha",
            "ops",
        ]
        assert calls == 1

        await asyncio.sleep(0.1)
        assert await controller.on_autocomplete(ix, "") == ["agentkit-chat", "beta"]
        assert calls == 2
        await controller.aclose()

    asyncio.run(scenario())


def test_autocomplete_bounds_slow_provider_and_serves_stale_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert 0 < AUTOCOMPLETE_TIMEOUT < 3.0
    monkeypatch.setattr(tb_mod, "AUTOCOMPLETE_CACHE_TTL", 0.08)
    monkeypatch.setattr(tb_mod, "AUTOCOMPLETE_TIMEOUT", 0.05)
    calls = 0
    batches = [
        [make_task("t-1", projects=("agentkit-chat", "ops"))],
        [make_task("t-2", projects=("agentkit-chat", "newproj"))],
    ]

    class _SwitchableProvider:
        def __init__(self) -> None:
            self.gates: list[asyncio.Event] = []
            self.mode = "slow"

        async def fetch_tasks(self) -> list[TaskItem]:
            nonlocal calls
            if self.mode == "fail":
                raise TaskboardError("boom")
            if self.mode == "hang":
                await asyncio.Event().wait()
            idx = calls
            calls += 1
            await self.gates[idx].wait()
            return batches[idx]

    provider = _SwitchableProvider()
    controller = TaskboardController(
        TaskboardConfig(command=("true",), page_size=4),
        guild_ids=frozenset({1}),
        allowed_user_ids=frozenset({7}),
        provider=provider,
    )
    ix = _FakeInteraction(guild_id=1, user_id=7)

    async def scenario() -> None:
        provider.gates = [asyncio.Event(), asyncio.Event()]
        t0 = time.monotonic()
        assert await controller.on_autocomplete(ix, "agent") == []
        assert time.monotonic() - t0 < 0.5 and calls == 1

        provider.gates[0].set()
        await asyncio.sleep(0.02)
        assert (
            await controller.on_autocomplete(ix, "agent") == ["agentkit-chat"]
            and calls == 1
        )

        await asyncio.sleep(0.1)
        t1 = time.monotonic()
        assert await controller.on_autocomplete(ix, "op") == ["ops"]
        assert time.monotonic() - t1 < 0.5 and calls == 2

        provider.gates[1].set()
        await asyncio.sleep(0.02)
        assert await controller.on_autocomplete(ix, "new") == ["newproj"] and calls == 2

        provider.mode = "fail"
        await asyncio.sleep(0.1)
        assert await controller.on_autocomplete(ix, "") == []
        provider.mode = "hang"
        assert await controller.on_autocomplete(ix, "new") == []
        await controller.aclose()

    asyncio.run(scenario())


def test_adapter_shutdown_cancels_inflight_autocomplete_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tb_mod, "AUTOCOMPLETE_TIMEOUT", 0.05)
    cancelled, started = threading.Event(), threading.Event()
    captured: list[TaskboardController] = []
    real_cls = tb_mod.TaskboardController

    class _HangingProvider:
        async def fetch_tasks(self) -> list[TaskItem]:
            started.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return []

    def spy_controller(*args: Any, **kwargs: Any) -> TaskboardController:
        kwargs["provider"] = _HangingProvider()
        ctrl = real_cls(*args, **kwargs)
        captured.append(ctrl)
        return ctrl

    monkeypatch.setattr(tb_mod, "TaskboardController", spy_controller)
    active = _SpyDiscordClient()
    adapter = DiscordAdapter(
        token="t",
        guild_ids=(1,),
        allowed_user_ids=(7,),
        taskboard=TaskboardConfig(command=("true",), page_size=4),
        client_factory=lambda: active,
    )
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        adapter.bind(router)
        worker = threading.Thread(target=adapter.run, daemon=True)
        worker.start()
        assert active.started.wait(timeout=5)
        assert active.run_loop is not None
        try:
            (ctrl,) = captured
            res = asyncio.run_coroutine_threadsafe(
                ctrl.on_autocomplete(_FakeInteraction(guild_id=1, user_id=7), "agent"),
                active.run_loop,
            ).result(timeout=5)
            assert res == []
            assert started.wait(timeout=2)
        finally:
            adapter.stop()
            worker.join(timeout=5)
            assert not worker.is_alive()

    assert cancelled.wait(timeout=2)
