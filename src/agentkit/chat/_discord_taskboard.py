"""Optional Discord `/taskboard` Components V2 view builder and interaction controller."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any

import discord
from discord import app_commands

from agentkit._markdown import render
from agentkit.chat._discord_names import type_value
from agentkit.chat._discord_wire import is_snowflake
from agentkit.chat._taskboard import (
    CUSTOM_ID_MAX_LEN,
    CUSTOM_ID_PREFIX,
    FILTER_CODE,
    FILTERS,
    ICONS,
    MAX_CONTENT_LEN,
    BoardAction,
    BoardCounts,
    BoardFilter,
    BoardPage,
    BoardState,
    CommandTaskProvider,
    TaskboardConfig,
    TaskboardError,
    TaskItem,
    TaskState,
    clip_text,
    collect_projects,
    decode_action,
    encode_action,
    filter_projects,
    format_details,
    format_header,
    opt_str,
    parse_tasks,
    prepare_board,
    safe_title,
)

if TYPE_CHECKING:
    from agentkit.chat._core import Core

__all__ = [
    "AUTOCOMPLETE_CACHE_TTL",
    "AUTOCOMPLETE_TIMEOUT",
    "CUSTOM_ID_MAX_LEN",
    "CUSTOM_ID_PREFIX",
    "BoardAction",
    "BoardCounts",
    "BoardFilter",
    "BoardPage",
    "BoardState",
    "CommandTaskProvider",
    "TaskItem",
    "TaskState",
    "TaskboardConfig",
    "TaskboardController",
    "TaskboardError",
    "build_board_view",
    "clip_text",
    "collect_projects",
    "decode_action",
    "encode_action",
    "filter_projects",
    "parse_tasks",
    "prepare_board",
    "register_taskboard_command",
]

AUTOCOMPLETE_CACHE_TTL = 15.0
AUTOCOMPLETE_TIMEOUT = 2.0

_COMPONENTS_V2_ATTRS = (
    "LayoutView",
    "Section",
    "Container",
    "TextDisplay",
    "Separator",
)

logger = logging.getLogger("agentkit.chat.discord")


def _require_components_v2() -> None:
    missing = [name for name in _COMPONENTS_V2_ATTRS if not hasattr(discord.ui, name)]
    if missing:
        raise RuntimeError(
            "discord.py >= 2.6 with Components V2 "
            f"({', '.join(missing)}) is required for /taskboard"
        )


def build_board_view(
    tasks: Sequence[TaskItem],
    state: BoardState,
    *,
    page_size: int = 8,
    resolve_thread_mention: Callable[[str | None], str | None] | None = None,
    now: datetime | None = None,
) -> Any:
    """Build a stateless Components V2 `LayoutView` for the given tasks and state."""
    _require_components_v2()

    class _BoardView(discord.ui.LayoutView):
        def is_dispatchable(self) -> bool:
            return False

    ui, bs = discord.ui, discord.ButtonStyle
    page = prepare_board(tasks, state, page_size=page_size)
    eff, header = page.state, format_header(page)
    titles = [
        render("chat/board#task", icon=ICONS[t.state], title=safe_title(t.title))
        for t in page.items
    ]
    exp_i = next((i for i, t in enumerate(page.items) if t.id == eff.expanded), None)
    detail = (
        format_details(page.items[exp_i], resolve_thread_mention, now)
        if exp_i is not None
        else None
    )
    empty = "当前筛选下没有任务。" if not page.items else ""
    total = len(header) + len(empty) + sum(map(len, titles)) + len(detail or "")
    if total > MAX_CONTENT_LEN and detail is not None:
        detail = clip_text(detail, max(60, len(detail) - (total - MAX_CONTENT_LEN)))
        total = len(header) + sum(map(len, titles)) + len(detail)
    if total > MAX_CONTENT_LEN and titles:
        cap = max(
            12, (MAX_CONTENT_LEN - len(header) - len(detail or "")) // len(titles) - 8
        )
        titles = [
            render(
                "chat/board#task", icon=ICONS[t.state], title=safe_title(t.title, cap)
            )
            for t in page.items
        ]

    def _btn(
        label: str, cid: str, *, active: bool = False, disabled: bool = False
    ) -> Any:
        return ui.Button(
            label=label,
            style=bs.primary if active else bs.secondary,
            disabled=disabled,
            custom_id=cid,
        )

    rows: list[Any] = [ui.TextDisplay(header), ui.Separator()]
    if not page.items:
        rows.append(ui.TextDisplay(empty))
    else:
        for i, task in enumerate(page.items):
            exp = i == exp_i
            nxt = BoardState(
                eff.filter,
                eff.page,
                None if exp else task.id,
                eff.project,
                eff.project_hash,
            )
            btn = _btn(
                "收起" if exp else "展开",
                encode_action("t", nxt, task_id=task.id),
                active=exp,
            )
            displays = [ui.TextDisplay(titles[i])]
            if exp and detail is not None:
                displays.append(ui.TextDisplay(detail))
            rows.append(ui.Section(*displays, accessory=btn))

    view = _BoardView(timeout=None)
    view.add_item(ui.Container(*rows))
    view.add_item(
        ui.ActionRow(
            *(
                _btn(
                    lbl,
                    encode_action(
                        "f", BoardState(k, 0, None, eff.project, eff.project_hash)
                    ),
                    active=k == eff.filter,
                )
                for k, _, lbl in FILTERS
            )
        )
    )
    max_p = max(page.total_pages - 1, 0)
    prev_s = BoardState(
        eff.filter, max(eff.page - 1, 0), None, eff.project, eff.project_hash
    )
    next_s = BoardState(
        eff.filter, min(eff.page + 1, max_p), None, eff.project, eff.project_hash
    )
    view.add_item(
        ui.ActionRow(
            _btn("上一页", encode_action("p", prev_s), disabled=eff.page <= 0),
            _btn("刷新", encode_action("r", eff)),
            _btn("下一页", encode_action("n", next_s), disabled=eff.page >= max_p),
        )
    )
    return view


def register_taskboard_command(
    tree: Any,
    command_name: str,
    guild_ids: Sequence[int],
    *,
    on_command: Callable[[Any, BoardFilter, str | None], Awaitable[None]],
    on_autocomplete: Callable[[Any, str], Awaitable[list[str]]],
) -> Any:
    """Register `/<command_name>` with state choices and project autocomplete on `tree`."""
    _require_components_v2()
    guilds = [discord.Object(id=gid) for gid in sorted(guild_ids)]
    choices = [app_commands.Choice(name=lbl, value=k) for k, _, lbl in FILTERS]

    @tree.command(name=command_name, description="查看任务看板", guilds=guilds)
    @app_commands.describe(state="按状态筛选", project="按项目筛选")
    @app_commands.choices(state=choices)
    async def _slash_taskboard(
        interaction: discord.Interaction,
        state: app_commands.Choice[str] | None = None,
        project: str | None = None,
    ) -> None:
        raw = state.value if state is not None else "active"
        board_filter: BoardFilter = raw if raw in FILTER_CODE else "active"
        await on_command(interaction, board_filter, opt_str(project))

    @_slash_taskboard.autocomplete("project")
    async def _project_autocomplete(
        interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        names = await on_autocomplete(interaction, current)
        return [
            app_commands.Choice(name=clip_text(n, 100), value=n[:100])
            for n in names[:25]
        ]

    return _slash_taskboard


class TaskboardController:
    """Own Discord `/taskboard` auth, rendering, autocomplete cache, and interactions."""

    __slots__ = (
        "_ac_cache",
        "_ac_fetch",
        "_allowed_user_ids",
        "_autocomplete_timeout",
        "_cache_ttl",
        "_cfg",
        "_get_core",
        "_guild_ids",
        "_is_stopping",
        "_provider",
    )

    def __init__(
        self,
        cfg: TaskboardConfig,
        *,
        guild_ids: frozenset[int],
        allowed_user_ids: frozenset[int] | None = None,
        get_core: Callable[[], Core | None] = lambda: None,
        provider: Any | None = None,
        is_stopping: Callable[[], bool] = lambda: False,
        cache_ttl: float | None = None,
        autocomplete_timeout: float | None = None,
    ) -> None:
        self._cfg = cfg
        self._guild_ids = guild_ids
        self._allowed_user_ids = allowed_user_ids
        self._get_core = get_core
        self._provider = (
            provider
            if provider is not None
            else CommandTaskProvider(cfg.command, timeout=cfg.timeout)
        )
        self._is_stopping = is_stopping
        self._cache_ttl = cache_ttl
        self._autocomplete_timeout = autocomplete_timeout
        self._ac_cache: tuple[float, tuple[str, ...]] | None = None
        self._ac_fetch: asyncio.Task[tuple[str, ...] | None] | None = None

    @property
    def config(self) -> TaskboardConfig:
        return self._cfg

    def register(self, tree: Any) -> Any:
        """Register the configured slash command on `tree`."""
        return register_taskboard_command(
            tree,
            self._cfg.command_name,
            sorted(self._guild_ids),
            on_command=self.on_command,
            on_autocomplete=self.on_autocomplete,
        )

    def is_authorized(self, interaction: Any) -> bool:
        """Return whether `interaction` came from an allowed guild and user."""
        if getattr(interaction, "guild_id", None) not in self._guild_ids:
            return False
        if self._allowed_user_ids is not None:
            user_id = getattr(getattr(interaction, "user", None), "id", None)
            if user_id not in self._allowed_user_ids:
                return False
        return True

    def resolve_thread_mention(self, core: Core, thread_key: str | None) -> str | None:
        """Resolve an internal thread ID to a `<#snowflake>` link if owned and valid."""
        if not isinstance(thread_key, str) or not thread_key:
            return None
        try:
            found = core.find_thread_by_id(thread_key, check_allowed=True)
        except ValueError:
            return None
        if found is None or not is_snowflake(found[1].key):
            return None
        return f"<#{found[1].key}>"

    async def _render_safe(
        self, interaction: Any, state: BoardState, verb: str
    ) -> Any | None:
        provider = self._provider
        try:
            tasks = await provider.fetch_tasks()
            if self._provider is provider:
                self._ac_cache = (
                    time.monotonic(),
                    tuple(sorted({p for t in tasks for p in t.projects if p})),
                )
            page = prepare_board(tasks, state, page_size=self._cfg.page_size)
            exp_key, mention = None, None
            core = self._get_core()
            if page.state.expanded is not None and core is not None:
                for task in page.items:
                    if task.id == page.state.expanded and task.thread_key:
                        exp_key = task.thread_key
                        mention = await asyncio.to_thread(
                            self.resolve_thread_mention, core, task.thread_key
                        )
                        break
            return build_board_view(
                tasks,
                page.state,
                page_size=self._cfg.page_size,
                resolve_thread_mention=(
                    lambda key: mention if exp_key and key == exp_key else None
                ),
            )
        except TaskboardError as exc:
            if self._provider is provider:
                self._ac_cache = None
            await interaction.followup.send(
                f"任务看板{verb}失败：{clip_text(str(exc), 200)}", ephemeral=True
            )
            return None
        except Exception:
            if self._provider is provider:
                self._ac_cache = None
            logger.exception("Failed to render Discord taskboard")
            await interaction.followup.send(
                f"任务看板{verb}失败，请稍后重试。", ephemeral=True
            )
            return None

    async def on_command(
        self, interaction: Any, state_filter: BoardFilter, project: str | None
    ) -> None:
        """Handle `/<command_name>` slash invocations."""
        if not self.is_authorized(interaction):
            await interaction.response.send_message("无权使用此命令。", ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True)
        view = await self._render_safe(
            interaction, BoardState(filter=state_filter, project=project), "加载"
        )
        if view is not None:
            await interaction.followup.send(view=view, ephemeral=True)

    async def _fetch_projects(self, provider: Any) -> tuple[str, ...] | None:
        try:
            try:
                tasks = await provider.fetch_tasks()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Taskboard autocomplete failed", exc_info=True)
                if self._provider is provider:
                    self._ac_cache = None
                return None
            projects = tuple(sorted({p for t in tasks for p in t.projects if p}))
            if self._provider is provider:
                self._ac_cache = (time.monotonic(), projects)
            return projects
        finally:
            if self._ac_fetch is asyncio.current_task():
                self._ac_fetch = None

    async def on_autocomplete(self, interaction: Any, current: str) -> list[str]:
        """Handle project-name autocomplete with bounded wait and coalesced fetches."""
        if self._is_stopping() or not self.is_authorized(interaction):
            return []
        provider = self._provider
        ttl = AUTOCOMPLETE_CACHE_TTL if self._cache_ttl is None else self._cache_ttl
        cached = self._ac_cache
        if cached is not None and (time.monotonic() - cached[0]) < ttl:
            return filter_projects(cached[1], current)

        loop = asyncio.get_running_loop()
        task = self._ac_fetch
        if task is None or task.done() or task.get_loop() is not loop:
            task = loop.create_task(self._fetch_projects(provider))
            self._ac_fetch = task

        ac_timeout = (
            AUTOCOMPLETE_TIMEOUT
            if self._autocomplete_timeout is None
            else self._autocomplete_timeout
        )
        deadline = min(float(self._cfg.timeout), ac_timeout)
        try:
            projects = await asyncio.wait_for(asyncio.shield(task), timeout=deadline)
        except TimeoutError:
            return filter_projects(cached[1], current) if cached is not None else []
        if projects is None:
            return []
        return filter_projects(projects, current)

    async def on_interaction(self, interaction: Any) -> None:
        """Handle `tb:` component button interactions."""
        if type_value(getattr(interaction, "type", None)) != 3:
            return
        data = getattr(interaction, "data", None)
        custom_id = data.get("custom_id") if isinstance(data, dict) else None
        if not isinstance(custom_id, str) or not custom_id.startswith(CUSTOM_ID_PREFIX):
            return
        if not self.is_authorized(interaction):
            await interaction.response.send_message(
                "无权操作此任务看板。", ephemeral=True
            )
            return
        board_state = decode_action(custom_id)
        if board_state is None:
            await interaction.response.send_message(
                "该按钮已失效，请重新运行命令。", ephemeral=True
            )
            return
        await interaction.response.defer()
        view = await self._render_safe(interaction, board_state, "刷新")
        if view is not None:
            await interaction.edit_original_response(view=view)

    async def aclose(self) -> None:
        """Cancel any in-flight autocomplete fetch and clear cached project names."""
        self._ac_cache = None
        task, self._ac_fetch = self._ac_fetch, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
