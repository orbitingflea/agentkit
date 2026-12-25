"""`agentkit chat discord` config loading and CLI runner on `_app_config` and `_app`."""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import agentkit.chat.discord as discord_mod
from agentkit.chat._app import (
    CliError,
    chat_command,
    cli_errors,
    open_runtime,
    run_bridge,
    start_autotitle,
)
from agentkit.chat._app_config import (
    load_object,
    parse_autotitle,
    parse_status_feed,
    parse_t3code,
    reject_unknown_keys,
    require_path,
)
from agentkit.chat._core import Core
from agentkit.chat._discord_settings import (
    DEFAULT_TITLE_HOLD,
    ENV_DISCORD_CONFIG,
    ENV_DISCORD_TOKEN,
    RespondMode,
    check_respond_mode,
    check_snowflake,
    check_snowflakes,
)
from agentkit.chat._prompts import discord_system_prompt
from agentkit.chat._taskboard import TaskboardConfig
from agentkit.chat._validate import check_seconds
from agentkit.chat._validate import command as validate_command

_CONFIG_KEYS = frozenset(
    {
        "data_dir",
        "socket_path",
        "project",
        "guild_ids",
        "allowed_user_ids",
        "respond",
        "default_channel_id",
        "t3code",
        "status_feed",
        "status_unblock_delay",
        "autotitle",
        "taskboard",
    }
)


@dataclass(frozen=True, slots=True)
class DiscordConfig:
    data_dir: str
    socket_path: str
    project: str
    guild_ids: frozenset[int]
    allowed_user_ids: frozenset[int] | None
    t3code: dict[str, Any]
    respond: RespondMode = "all"
    default_channel_id: int | None = None
    status_feed: dict[str, Any] | None = None
    status_unblock_delay: float = 60.0
    autotitle: dict[str, Any] | None = None
    taskboard: TaskboardConfig | None = None


def parse_taskboard(value: object) -> TaskboardConfig | None:
    """Read the optional `taskboard` config section; `None` or `False` disables it."""
    where = "config.taskboard"
    if value is None or value is False:
        return None
    if not isinstance(value, dict):
        raise TypeError(f"{where} must be an object")
    reject_unknown_keys(value, TaskboardConfig.__dataclass_fields__, where)
    options: dict[str, Any] = dict(value)
    options["command"] = validate_command(value.get("command"), f"{where}.command")
    try:
        return TaskboardConfig(**options)
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"{where}.{exc}") from None


def load_config(path: str | Path) -> DiscordConfig:
    """Load and validate an `agentkit chat discord` JSON config file."""
    data = load_object(path)
    reject_unknown_keys(data, _CONFIG_KEYS, "config")
    t3code = parse_t3code(data.get("t3code"), attach_only=False)
    allowed_user_ids = data.get("allowed_user_ids")
    respond = check_respond_mode(data.get("respond", "all"), "config.respond")
    default_channel_id = data.get("default_channel_id")
    status_unblock_delay = check_seconds(
        data.get("status_unblock_delay", 60.0),
        "config.status_unblock_delay",
        allow_zero=True,
    )
    return DiscordConfig(
        data_dir=require_path(data, "data_dir"),
        socket_path=require_path(data, "socket_path"),
        project=data.get("project", "discord"),
        guild_ids=check_snowflakes(data.get("guild_ids"), "config.guild_ids"),
        allowed_user_ids=(
            None
            if allowed_user_ids is None
            else check_snowflakes(allowed_user_ids, "config.allowed_user_ids")
        ),
        t3code=t3code,
        respond=respond,
        default_channel_id=(
            None
            if default_channel_id is None
            else check_snowflake(default_channel_id, "config.default_channel_id")
        ),
        status_feed=parse_status_feed(data.get("status_feed")),
        status_unblock_delay=status_unblock_delay,
        autotitle=parse_autotitle(data.get("autotitle"), allow_title_hold=True),
        taskboard=parse_taskboard(data.get("taskboard")),
    )


@chat_command(
    "agentkit chat discord",
    "Run the agentkit chat Discord-to-T3-Code bridge.",
    ENV_DISCORD_CONFIG,
)
def run(config_path: str) -> None:
    """Run the `agentkit chat discord` bridge connecting Discord threads to T3 Code."""
    token = os.environ.get(ENV_DISCORD_TOKEN, "").strip()
    if not token:
        raise CliError(f"{ENV_DISCORD_TOKEN} must be set")
    with cli_errors():
        config = load_config(config_path)
        prompt = discord_system_prompt(config.socket_path)
        runtime = open_runtime(config, prompt)
        adapter = discord_mod.DiscordAdapter(
            token=token,
            guild_ids=config.guild_ids,
            allowed_user_ids=config.allowed_user_ids,
            respond=config.respond,
            project=config.project,
            default_channel_id=config.default_channel_id,
            reconcile_status=config.status_feed is not None,
            status_unblock_delay=config.status_unblock_delay,
            title_hold=(
                0.0
                if config.autotitle is None
                else config.autotitle.get("title_hold", DEFAULT_TITLE_HOLD)
            ),
            data_dir=config.data_dir,
            taskboard=config.taskboard,
        )

    def start(stack: contextlib.ExitStack, core: Core) -> None:
        if config.status_feed is not None:
            from agentkit.chat._status_feed import StatusFeedWatcher

            feed = stack.enter_context(StatusFeedWatcher(core, **config.status_feed))
            feed.start()
        if config.autotitle is not None:
            start_autotitle(
                stack, core, config.autotitle, project_filter=adapter.owns_project
            )

    run_bridge(
        config,
        adapter,
        runtime,
        prompt,
        start=start,
        resolve_open_project=adapter.resolve_channel_project,
    )
