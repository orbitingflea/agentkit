"""Tests for Discord `/taskboard` Components V2 view builder and dependency guards."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import threading
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import discord
import pytest
from discord.http import handle_message_parameters
from support.chat import wait_until
from support.discord_harness import (
    FakeGuild,
    make_task,
    running,
    walk_buttons,
    walk_texts,
)

from agentkit.chat._discord_taskboard import (
    CUSTOM_ID_MAX_LEN,
    BoardState,
    TaskboardConfig,
    build_board_view,
    decode_action,
    prepare_board,
)
from agentkit.chat.discord import DiscordAdapter


def test_prepare_board_and_view_preserve_long_and_cjk_project_scope() -> None:
    cjk_project = "中文项目名称超过十个字符"
    long_project = "proj-" + "x" * 120
    tasks = [
        make_task("t-cjk", title="CJK task", state="todo", projects=(cjk_project,)),
        make_task("t-long", title="Long task", state="todo", projects=(long_project,)),
        make_task("t-other", title="Other task", state="blocked", projects=("other",)),
    ]

    # Clicking any button on a long CJK project board must never leak other projects.
    cjk_view = build_board_view(tasks, BoardState(project=cjk_project))
    for btn in walk_buttons(cjk_view):
        nxt = decode_action(btn.custom_id or "")
        assert nxt is not None
        nxt_page = prepare_board(tasks, nxt)
        assert nxt_page.state.project == cjk_project
        assert [t.id for t in nxt_page.items] == (
            ["t-cjk"] if nxt.filter in ("active", "todo") else []
        )

    # Clicking any button on a 120-char project board resolves the hash back to the project.
    long_view = build_board_view(tasks, BoardState(project=long_project))
    for btn in walk_buttons(long_view):
        nxt = decode_action(btn.custom_id or "")
        assert nxt is not None
        assert nxt.project is None
        assert nxt.project_hash is not None
        nxt_page = prepare_board(tasks, nxt)
        assert nxt_page.state.project == long_project
        assert nxt_page.state.project_hash is None
        assert [t.id for t in nxt_page.items] == (
            ["t-long"] if nxt.filter in ("active", "todo") else []
        )

    # If all tasks for the hashed project vanish, scope stays empty and never leaks others.
    hashed_state = decode_action(walk_buttons(long_view)[0].custom_id or "")
    assert hashed_state is not None
    other_only = [
        make_task("t-other", title="Other task", state="todo", projects=("other",))
    ]
    empty_page = prepare_board(other_only, hashed_state)
    assert empty_page.items == ()
    assert empty_page.state.project is None
    assert empty_page.state.project_hash == hashed_state.project_hash
    empty_view = build_board_view(other_only, hashed_state)
    assert any("项目筛选" in txt for txt in walk_texts(empty_view))
    for btn in walk_buttons(empty_view):
        nxt = decode_action(btn.custom_id or "")
        assert nxt is not None
        assert nxt.project_hash == hashed_state.project_hash


def test_build_board_view_collapsed_and_expanded_and_unique_ids() -> None:
    now = datetime(2026, 12, 3, 14, 0, 0, tzinfo=UTC)
    tasks = [
        make_task(
            "t-1",
            title="Deploy *prod* fix",
            state="blocked",
            projects=("agentkit-chat", "infra"),
            thread_key="th-abc",
            overview="Need approval before rollover.",
            status="Waiting on human decision",
            ask="Can we restart the bot now?",
            updated_at="2026-12-03T13:55:00Z",
        ),
        make_task(
            "t-2",
            title="Write docs",
            state="in_progress",
            projects=("agentkit-chat",),
            ask="Should not appear for non-blocked",
            body="Fallback body text when overview/status absent.",
            updated_at="2026-12-03T12:00:00Z",
        ),
        make_task(
            "t-3",
            title="Cleanup",
            state="done",
            projects=("agentkit-chat",),
            updated_at="2026-12-01T14:00:00Z",
        ),
    ]

    collapsed = build_board_view(tasks, BoardState(project="agentkit-chat"), now=now)
    assert isinstance(collapsed, discord.ui.LayoutView)
    assert collapsed.has_components_v2() is True
    assert collapsed.is_dispatchable() is False
    texts = walk_texts(collapsed)
    assert texts[0] == "**任务看板** · [agentkit-chat]\n🔔 1  ⏩ 1  📋 0  ✅ 1"
    assert texts[1:] == ["🔔 **Deploy \\*prod\\* fix**", "⏩ **Write docs**"]

    buttons = walk_buttons(collapsed)
    cids = [b.custom_id for b in buttons]
    assert len(cids) == len(set(cids))
    assert all(isinstance(c, str) and len(c) <= CUSTOM_ID_MAX_LEN for c in cids)
    assert [b.label for b in buttons[:2]] == ["展开", "展开"]
    filter_buttons = buttons[2:7]
    assert [b.label for b in filter_buttons] == [
        "未完成",
        "卡住",
        "进行中",
        "待办",
        "已完成",
    ]
    assert filter_buttons[0].style == discord.ButtonStyle.primary
    assert all(b.style == discord.ButtonStyle.secondary for b in filter_buttons[1:])
    prev_btn, refresh_btn, next_btn = buttons[7:10]
    assert prev_btn.disabled is True
    assert refresh_btn.disabled is False
    assert next_btn.disabled is True

    # Expanded blocked task shows meta, relative age, resolved <#thread>, ask, overview, status.
    expanded = build_board_view(
        tasks,
        BoardState(expanded="t-1", project="agentkit-chat"),
        resolve_thread_mention=lambda key: "<#999888777>" if key == "th-abc" else None,
        now=now,
    )
    exp_texts = walk_texts(expanded)
    assert exp_texts[1] == "🔔 **Deploy \\*prod\\* fix**"
    detail = exp_texts[2]
    assert "`t-1` · [agentkit-chat, infra] · 5m · <#999888777>" in detail
    assert "> 🔔 Can we restart the bot now?" in detail
    assert "Need approval before rollover." in detail
    assert "> Waiting on human decision" in detail
    exp_buttons = walk_buttons(expanded)
    assert exp_buttons[0].label == "收起"
    assert exp_buttons[0].style == discord.ButtonStyle.primary
    assert decode_action(exp_buttons[0].custom_id or "") == BoardState(
        filter="active", page=0, expanded=None, project="agentkit-chat"
    )

    # Expanded non-blocked task omits `ask` and falls back to `body`.
    expanded_body = build_board_view(
        tasks, BoardState(expanded="t-2", project="agentkit-chat"), now=now
    )
    body_detail = walk_texts(expanded_body)[3]
    assert "`t-2` · [agentkit-chat] · 2h" in body_detail
    assert "Should not appear" not in body_detail
    assert "Fallback body text" in body_detail

    # Expanded task with no ask/overview/status/body shows fallback placeholder.
    expanded_empty = build_board_view(
        tasks,
        BoardState(filter="done", expanded="t-3", project="agentkit-chat"),
        now=now,
    )
    empty_detail = walk_texts(expanded_empty)[2]
    assert "`t-3` · [agentkit-chat] · 2d" in empty_detail
    assert "暂无补充说明" in empty_detail

    # Verify discord.py automatically attaches IS_COMPONENTS_V2 flag for followup & edit.
    with handle_message_parameters(
        view=expanded, flags=discord.MessageFlags(ephemeral=True)
    ) as followup_params:
        assert followup_params.payload is not None
        assert followup_params.payload["flags"] == (64 | (1 << 15))
    with handle_message_parameters(view=expanded) as edit_params:
        assert edit_params.payload is not None
        assert edit_params.payload["flags"] == (1 << 15)


def test_build_board_view_empty_and_pagination_flags() -> None:
    empty_view = build_board_view([], BoardState())
    texts = walk_texts(empty_view)
    assert texts == ["**任务看板**\n🔔 0  ⏩ 0  📋 0", "当前筛选下没有任务。"]
    buttons = walk_buttons(empty_view)
    cids = [b.custom_id for b in buttons]
    assert len(cids) == len(set(cids))
    assert buttons[-3].disabled is True
    assert buttons[-2].disabled is False
    assert buttons[-1].disabled is True


def test_build_board_view_respects_v2_limits_under_adversarial_payload() -> None:
    huge_tasks = [
        make_task(
            f"t-{i}",
            title=("极长标题*" * 400) + str(i),
            state="blocked" if i == 0 else "todo",
            projects=("p" * 200,),
            overview="概览内容" * 1000,
            status="状态更新" * 1000,
            ask="卡住提问" * 1000,
            body="正文" * 1000,
            updated_at="2026-12-03T13:59:50Z",
        )
        for i in range(12)
    ]
    view = build_board_view(
        huge_tasks,
        BoardState(page=0, expanded="t-0", project="p" * 200),
        page_size=8,
    )
    container = view.children[0]
    assert len(view.children) <= 10
    assert len(container.children) <= 10
    assert view.total_children_count <= 40
    assert view.content_length() <= 4000
    cids = [b.custom_id for b in walk_buttons(view)]
    assert len(cids) == len(set(cids))
    assert all(isinstance(c, str) and len(c) <= CUSTOM_ID_MAX_LEN for c in cids)


def test_build_board_view_raises_without_layout_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(discord.ui, "LayoutView", raising=True)
    with pytest.raises(RuntimeError, match="LayoutView"):
        build_board_view([], BoardState())


def test_setup_taskboard_fails_fast_without_components_v2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(discord.ui, "LayoutView", raising=True)
    adapter = DiscordAdapter(
        token="t",
        guild_ids=[1],
        taskboard=TaskboardConfig(command=("true",)),
    )
    with pytest.raises(RuntimeError, match="LayoutView"):
        adapter.run()


def test_each_extra_requires_the_discord_py_its_code_needs() -> None:
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    extras = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]
    reqs = {
        extra: [r for r in extras[extra] if r.startswith("discord.py")]
        for extra in ("discord", "discord-voice", "dev")
    }
    assert reqs["discord"] == ["discord.py>=2.6"]
    assert reqs["dev"] == reqs["discord-voice"] == ["discord.py>=2.7,<2.8"]


def test_discord_import_stays_free_of_taskboard() -> None:
    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    code = (
        "import sys, agentkit.chat, agentkit.chat.discord\n"
        "print(sorted(m for m in sys.modules if m in {'agentkit.chat._discord_taskboard', 'discord'}))\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        text=True,
        capture_output=True,
        env={**os.environ, "PYTHONPATH": src_dir},
        check=True,
    )
    assert res.stdout == "[]\n"


class _SyncTree:
    def __init__(self, on_sync: Any) -> None:
        self.on_sync = on_sync

    def command(self, **_: Any) -> Any:
        def deco(fn: Any) -> Any:
            fn.autocomplete = lambda _name: (lambda afn: afn)
            return fn

        return deco

    async def sync(self, *, guild: Any = None) -> list[Any]:
        return await self.on_sync(guild)


def test_on_ready_syncs_all_guilds_and_survives_sync_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[int] = []
    reconciled: list[int] = []

    async def on_sync(guild: Any) -> list[Any]:
        assert guild is not None
        synced.append(guild.id)
        if guild.id == 1:
            raise RuntimeError("transient discord sync error")
        return []

    class _TrackingGuild(FakeGuild):
        async def active_threads(self) -> list[Any]:
            reconciled.append(self.id)
            return []

    monkeypatch.setattr(
        discord.app_commands, "CommandTree", lambda _c: _SyncTree(on_sync)
    )
    with running(
        tmp_path,
        guild_ids=[1, 2],
        guilds=[_TrackingGuild(1), _TrackingGuild(2)],
        taskboard=TaskboardConfig(command=("true",)),
    ) as h:
        h.fire("ready").result(timeout=5)
        wait_until(lambda: synced == [1, 2])
        assert reconciled == [1, 2] and hasattr(h.client, "on_interaction")


def test_slow_command_sync_does_not_block_backfill_and_skips_synced_guilds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync_calls: list[int] = []
    sync_entered, sync_done = threading.Event(), threading.Event()
    sync_gate = asyncio.Event()

    async def slow_sync(guild: Any) -> list[Any]:
        assert guild is not None
        sync_calls.append(guild.id)
        sync_entered.set()
        await sync_gate.wait()
        sync_done.set()
        return []

    monkeypatch.setattr(
        discord.app_commands, "CommandTree", lambda _c: _SyncTree(slow_sync)
    )
    with running(
        tmp_path,
        guild_ids=[1],
        taskboard=TaskboardConfig(command=("true",)),
    ) as h:
        h.deliver(h.message("start", mention=True))
        (thread,) = h.client.created
        thread.messages = [h.message("missed while sync blocked", channel=thread)]
        h.guild.active = [thread]

        h.fire("ready").result(timeout=5)
        tag = f"[alice <@{h.alice.id}>]"
        assert h.user_texts(thread) == [
            f"{tag} start",
            f"{tag} missed while sync blocked",
        ]
        assert sync_entered.wait(timeout=5) and not sync_done.is_set()

        h.loop.call_soon_threadsafe(sync_gate.set)
        assert sync_done.wait(timeout=5) and sync_calls == [1]

        h.fire("ready").result(timeout=5)
        assert sync_calls == [1]
