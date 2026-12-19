"""Boundary tests for Discord rename sync, timeouts, races, and adoption."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import discord
import pytest
from support.chat import chat
from support.discord_title_harness import (
    BELL,
    GUILD_ID,
    PARENT_ID,
    TITLE_PROJECT,
    Clock,
    FakeThread,
    TitleClient,
    TitleHarness,
    make_event,
    running_title,
    set_event,
    wait_until,
)

import agentkit.chat.discord as discord_mod
from agentkit.chat import MockRuntime
from agentkit.chat._names_ledger import Ledger
from agentkit.chat._store import ThreadStore
from agentkit.chat.discord import DiscordAdapter


def _auto(tmp_path: Path, thread: FakeThread) -> int | None:
    found = ThreadStore(tmp_path).find_by_key(TITLE_PROJECT, str(thread.id))
    assert found is not None
    return found.title_auto


def _rename(h: TitleHarness, thread: FakeThread, title: str | None, **kw: Any) -> bool:
    found = h.core.find_thread_by_key(TITLE_PROJECT, str(thread.id))
    assert found is not None
    return h.core.set_title(found.id, title, **kw)


def _view(h: TitleHarness, thread: FakeThread) -> Any:
    return h.adapter.inspect_name(str(thread.id))


def _spy_renames(h: TitleHarness, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    calls: list[Any] = []
    real = h.core.on_rename
    monkeypatch.setattr(
        h.core, "on_rename", lambda *args: (calls.append(args), real(*args))[1]
    )
    return calls


def _short_port_timeout(monkeypatch: pytest.MonkeyPatch, timeout: float = 0.05) -> None:
    real = discord_mod.DiscordPort
    monkeypatch.setattr(
        discord_mod,
        "DiscordPort",
        lambda client, place_of, *, io_timeout=timeout: real(
            client, place_of, io_timeout=timeout
        ),
    )


def _landing_hang(thread: FakeThread, monkeypatch: pytest.MonkeyPatch) -> None:
    async def edit(*, name: str) -> None:
        thread.edit_started.set()
        thread.edits.append(name)
        thread.name = name
        await asyncio.Event().wait()

    monkeypatch.setattr(thread, "edit", edit)


def _update(h: TitleHarness, thread: FakeThread, name: str) -> Future[None]:
    payload = SimpleNamespace(
        thread_id=thread.id,
        thread_type=discord.ChannelType.public_thread,
        guild_id=GUILD_ID,
        parent_id=PARENT_ID,
        data={"name": name, "thread_metadata": {"archived": False}},
    )
    assert h.client.loop is not None
    return asyncio.run_coroutine_threadsafe(
        h.client.on_raw_thread_update(payload), h.client.loop
    )


def test_landed_ambiguous_title_is_confirmed_on_next_read_without_resending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _short_port_timeout(monkeypatch, 0.05)
    with running_title(tmp_path) as h:
        thread = h.thread("Starter")
        calls = _spy_renames(h, monkeypatch)
        _landing_hang(thread, monkeypatch)
        assert _rename(h, thread, "Landed", auto_stage=1)
        assert h.title(thread) == "Landed" and _auto(tmp_path, thread) == 1
        assert thread.edit_started.wait(5)
        wait_until(
            lambda: (v := _view(h, thread)) is not None
            and v.unclear_retry_at > h.clock.now
            and v.need_read
        )
        view = _view(h, thread)
        assert view.need_read and view.need_write
        h.clock.now += 61
        h.wake(thread)
        wait_until(
            lambda: (v := _view(h, thread)) is not None
            and not v.need_read
            and not v.need_write
        )
        assert thread.name == "Landed"
        assert len(_view(h, thread).slots) == 1 and thread.edits == ["Landed"]
        h.poke(thread)
        h.wait_idle(thread)
        assert calls == [] and _auto(tmp_path, thread) == 1


def test_unconfirmed_ambiguous_title_rereads_and_retries_unmanaged_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _short_port_timeout(monkeypatch, 0.05)
    with running_title(tmp_path) as h:
        thread = h.thread("Starter")
        thread.gate = h.call(make_event())
        assert _rename(h, thread, "Slow", auto_stage=1)
        assert h.title(thread) == "Slow" and _auto(tmp_path, thread) == 1
        assert thread.edit_started.wait(5)
        wait_until(
            lambda: (v := _view(h, thread)) is not None
            and v.unclear_retry_at > h.clock.now
            and v.need_read
        )
        view = _view(h, thread)
        assert view.badge is None and view.need_read
        thread.gate = None
        h.clock.now += 61
        h.wake(thread)
        wait_until(lambda: thread.edits == ["Slow"])
        view2 = _view(h, thread)
        assert thread.name == "Slow" and not view2.need_read and not view2.need_write
        assert h.title(thread) == "Slow" and _auto(tmp_path, thread) == 1


def test_stale_read_failure_does_not_block_new_title_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread("Starter")
        h.status(thread, "done")
        gate = h.call(make_event())
        real = h.client.fetch_channel
        errors = [RuntimeError("network down")]

        async def fetch(channel_id: int) -> Any:
            await gate.wait()
            if errors:
                h.client.fetches += 1
                raise errors.pop()
            return await real(channel_id)

        monkeypatch.setattr(h.client, "fetch_channel", fetch)
        h.poke(thread, after=30)
        assert _rename(h, thread, "Better", expected_title="Starter")
        h.call(set_event(gate))
        wait_until(lambda: thread.edits == ["✅ Better"])
        assert _view(h, thread).patch_retry_at < h.clock.now


def test_adoption_serialized_with_set_title_keeps_new_title(tmp_path: Path) -> None:
    with running_title(tmp_path) as h:
        thread = h.thread("Starter")
        thread.name = "Human"
        _update(h, thread, "Human").result(5)
        wait_until(lambda: h.title(thread) == "Human")
        assert _rename(h, thread, "Bot")
        wait_until(lambda: thread.name == "Bot")
        assert h.title(thread) == "Bot" and thread.name == "Bot"


def test_human_revert_and_badge_only_edit(tmp_path: Path) -> None:
    dir_rev = tmp_path / "revert"
    dir_rev.mkdir()
    with running_title(dir_rev, status_max_renames=5) as h:
        thread = h.mention("Fix login")
        assert _rename(
            h, thread, "Login error", expected_title="Fix login", auto_stage=1
        )
        wait_until(lambda: thread.edits == ["Login error"])
        assert _rename(
            h, thread, "OAuth bug", expected_title="Login error", auto_stage=5
        )
        wait_until(lambda: thread.edits == ["Login error", "OAuth bug"])
        thread.name = "Fix login"
        h.poke(thread, name="Fix login")
        wait_until(lambda: h.title(thread) == "Fix login")
        assert _auto(dir_rev, thread) is None
        assert thread.edits == ["Login error", "OAuth bug"]

    dir_badge = tmp_path / "badge"
    dir_badge.mkdir()
    with running_title(dir_badge, status_max_renames=5) as h:
        thread = h.mention("please fix login")
        h.status(thread, "blocked")
        h.poke(thread, after=30)
        wait_until(lambda: thread.name == f"{BELL}please fix login")
        h.poke(thread, name="✅ please fix login")
        assert _rename(
            h, thread, "Fix login", expected_title="please fix login", auto_stage=1
        )
        wait_until(lambda: thread.name == f"{BELL}Fix login")
        h.wait_idle(thread)
        assert h.title(thread) == "Fix login" and _auto(dir_badge, thread) == 1


def test_core_adoption_notifies_adapter_and_aborts_prepared_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, release = threading.Event(), threading.Event()
    orig_save = Ledger.save

    def block_first_save(ledger: Ledger, state: Any) -> None:
        if not started.is_set():
            started.set()
            assert release.wait(5.0)
        orig_save(ledger, state)

    with running_title(tmp_path) as h:
        thread = h.mention("Starter")
        key = str(thread.id)
        monkeypatch.setattr(Ledger, "save", block_first_save)
        try:
            assert _rename(h, thread, "Bot") is True
            assert started.wait(2.0)
            thread.name = "Human"
            assert h.core.on_rename(TITLE_PROJECT, key, key, "Human", adopt_title=True)
            release.set()
            h.wait_idle(thread)
            stored = h.core.find_thread_by_key(TITLE_PROJECT, key)
            assert stored is not None and stored.title == "Human"
            assert thread.edits == []
            assert thread.name == "Human"
        finally:
            release.set()


def test_adopt_rename_propagates_core_errors_and_worker_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_rename(*_args: Any, **_kwargs: Any) -> bool:
        raise OSError("disk full")

    # 1. Core adoption OSError backs off without overwriting Discord.
    dir_b = tmp_path / "case_b"
    dir_b.mkdir()
    with running_title(dir_b, start=False, status_delay=0.05, title_hold=0.0) as hb:
        tb = FakeThread("HumanTitle", created_at=hb.clock.now)
        hb.client.threads[tb.id] = tb
        hb.core.ensure_thread(TITLE_PROJECT, str(tb.id), title="Initial", title_auto=1)
        monkeypatch.setattr(hb.core, "adopt_title", fail_rename)
        hb.start()
        hb.poke(tb, name="HumanTitle")
        wait_until(
            lambda: (v := hb.adapter.inspect_name(str(tb.id))) is not None
            and v.patch_backoff >= 1
            and not hb.adapter.is_name_busy(str(tb.id))
        )
        assert tb.edits == [] and tb.name == "HumanTitle"
        assert hb.title(tb) == "Initial"

    # 2. Off-queue adoption completes even while thread worker is blocked in history(),
    # and shutdown cancels the blocked worker cleanly.
    dir_c = tmp_path / "cancel"
    dir_c.mkdir()
    tc = FakeThread("HumanTitle")
    key_c = str(tc.id)
    entered, cancelled = threading.Event(), threading.Event()
    blocked_msg: Future[None] | None = None
    with running_title(dir_c, start=False, status_delay=0.05, title_hold=0.0) as hc:
        hc.client.threads[tc.id] = tc
        hc.core.ensure_thread(TITLE_PROJECT, key_c, title="BotTitle", title_auto=1)

        async def blocking_history(**_: Any) -> AsyncIterator[Any]:
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            if False:
                yield None

        monkeypatch.setattr(tc, "history", blocking_history)
        hc.start()
        msg = SimpleNamespace(
            id=999_001,
            guild=hc.client.guild,
            author=SimpleNamespace(id=7, bot=False, display_name="alice"),
            content="block worker",
            mentions=[],
            attachments=[],
            type=discord.MessageType.default,
            channel=tc,
            reference=None,
        )
        assert hc.client.loop is not None
        blocked_msg = asyncio.run_coroutine_threadsafe(
            hc.client.on_message(msg), hc.client.loop
        )
        assert entered.wait(2.0)
        _update(hc, tc, "HumanTitle")
        wait_until(lambda: hc.title(tc) == "HumanTitle")
        assert not blocked_msg.done()
    assert cancelled.is_set()
    assert blocked_msg is not None and blocked_msg.result(timeout=2.0) is None
    stored_c = ThreadStore(dir_c).find_by_key(TITLE_PROJECT, key_c)
    assert stored_c is not None and stored_c.title == "HumanTitle"


def test_shutdown_holds_names_lock_until_in_flight_core_adoption_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock()
    client = TitleClient()
    adapter = DiscordAdapter(
        token="fake",
        guild_ids=[GUILD_ID],
        data_dir=tmp_path,
        client_factory=lambda: client,
        _clock=clock,
    )
    in_core_write, allow_core_write = threading.Event(), threading.Event()
    thread = FakeThread("Human", created_at=clock.now)
    key = str(thread.id)
    client.threads[thread.id] = thread
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        adapter.bind(router)
        core.ensure_thread(TITLE_PROJECT, key, title="Starter")
        original = core.adopt_title

        def blocked_rename(*args: Any, **kwargs: Any) -> bool:
            in_core_write.set()
            assert allow_core_write.wait(5.0)
            return original(*args, **kwargs)

        monkeypatch.setattr(core, "adopt_title", blocked_rename)
        worker = threading.Thread(target=adapter.run, daemon=True)
        worker.start()
        contender = Ledger(tmp_path)
        try:
            assert client.started.wait(2.0)
            assert client.loop is not None
            payload = SimpleNamespace(
                thread_id=thread.id,
                thread_type=thread.type,
                guild_id=thread.guild.id,
                parent_id=thread.parent_id,
                data={"name": "Human"},
            )
            asyncio.run_coroutine_threadsafe(
                client.on_raw_thread_update(payload), client.loop
            )
            assert in_core_write.wait(2.0)
            asyncio.run_coroutine_threadsafe(client.close(), client.loop).result(2.0)
            worker.join(timeout=0.05)
            assert worker.is_alive()
            with pytest.raises(RuntimeError):
                contender.acquire()
            allow_core_write.set()
            worker.join(timeout=2.0)
            assert not worker.is_alive()
            contender.acquire()
            contender.release()
            stored = core.find_thread_by_key(TITLE_PROJECT, key)
            assert stored is not None and stored.title == "Human"
        finally:
            allow_core_write.set()
            contender.release()
            adapter.stop()
            worker.join(timeout=2.0)
