"""`agentkit chat discord` config loading and CLI runner on `_app_config` and `_app`."""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import agentkit.chat.discord as discord_mod
from agentkit.chat._app import open_t3_stack, start_autotitle
from agentkit.chat._app_config import (
    load_object,
    parse_autotitle,
    parse_status_feed,
    parse_t3code,
    parse_taskboard,
    reject_unknown_keys,
    require_path,
)
from agentkit.chat._core import Core
from agentkit.chat._discord_settings import (
    DEFAULT_TITLE_HOLD,
    ENV_DISCORD_CONFIG,
    ENV_DISCORD_TOKEN,
    ENV_T3_TOKEN,
    RespondMode,
    check_respond_mode,
    check_snowflake,
    check_snowflakes,
)
from agentkit.chat._external import ExternalBackend
from agentkit.chat._prompts import discord_system_prompt, t3_reply_hint
from agentkit.chat._router import Router
from agentkit.chat._t3_backend import T3ChatBackend
from agentkit.chat._validate import check_seconds
from agentkit.chat.t3code import T3Bridge, T3Runtime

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
    taskboard: dict[str, Any] | None = None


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


def run(argv: Sequence[str] | None = None) -> int:
    """Run the `agentkit chat discord` bridge connecting Discord threads to T3 Code."""
    parser = argparse.ArgumentParser(
        prog="agentkit chat discord",
        description="Run the agentkit chat Discord-to-T3-Code bridge.",
    )
    parser.add_argument(
        "--config",
        help=f"Path to the JSON config file (defaults to {ENV_DISCORD_CONFIG}).",
    )
    args = parser.parse_args(argv)
    config_path = args.config or os.environ.get(ENV_DISCORD_CONFIG, "")
    token = os.environ.get(ENV_DISCORD_TOKEN, "")
    if not config_path:
        print(
            f"agentkit chat discord: pass --config or set {ENV_DISCORD_CONFIG}",
            file=sys.stderr,
        )
        return 2
    if not token:
        print(
            f"agentkit chat discord: {ENV_DISCORD_TOKEN} must be set", file=sys.stderr
        )
        return 2
    try:
        config = load_config(config_path)
        prompt = discord_system_prompt(config.socket_path)
        # Chat users drive this agent, so tool approval stays on unless configured off.
        t3_kwargs: dict[str, Any] = {
            "runtime_mode": "approval-required",
            **config.t3code,
        }
        t3_token = os.environ.get(ENV_T3_TOKEN, "")
        runtime = T3Runtime(
            **t3_kwargs,
            token=t3_token,
            system_prompt=prompt,
            reply_hint=t3_reply_hint(config.socket_path),
        )
        externals: tuple[ExternalBackend, ...] = ()
        if t3_token.strip():
            externals = (
                T3ChatBackend(
                    base_url=config.t3code["base_url"],
                    token=t3_token,
                    timeout=config.t3code.get("timeout", 30.0),
                ),
            )
        taskboard_cfg: Any = None
        if config.taskboard is not None:
            # Imported only when enabled so plain bridges never load it.
            from agentkit.chat._taskboard import TaskboardConfig

            taskboard_cfg = TaskboardConfig.from_mapping(config.taskboard)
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
            taskboard=taskboard_cfg,
        )
    except (OSError, TypeError, ValueError) as exc:
        print(f"agentkit chat discord: {exc}", file=sys.stderr)
        return 2
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    with contextlib.ExitStack() as stack:
        t3 = stack.enter_context(
            open_t3_stack(
                data_dir=config.data_dir,
                adapter=adapter,
                runtime=runtime,
                socket_path=config.socket_path,
                system_prompt=prompt,
                externals=externals,
                resolve_open_project=adapter.resolve_channel_project,
                validate_bind_session=runtime.validate_session,
                core_factory=Core,
                router_factory=Router,
                bridge_factory=T3Bridge,
                watcher_factory=discord_mod.T3FailureWatcher,
            )
        )
        adapter.bind(t3.router)
        if config.status_feed is not None:
            try:
                # Imported only when enabled so plain bridges never load it.
                from agentkit.chat._status_feed import StatusFeedWatcher

                feed = stack.enter_context(
                    StatusFeedWatcher(t3.core, **config.status_feed)
                )
                # Load the first valid snapshot before `on_ready` reconciles prefixes.
                feed.start()
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                print(f"agentkit chat discord: {exc}", file=sys.stderr)
                return 2
        if config.autotitle is not None:
            try:
                start_autotitle(
                    stack,
                    t3.core,
                    config.data_dir,
                    config.autotitle,
                    project_filter=adapter.owns_project,
                )
            except (OSError, TypeError, ValueError) as exc:
                print(f"agentkit chat discord: {exc}", file=sys.stderr)
                return 2
        # asyncio.run turns Ctrl-C into a clean client close, then re-raises.
        try:
            with contextlib.suppress(KeyboardInterrupt):
                adapter.run()
        except RuntimeError as exc:
            print(f"agentkit chat discord: {exc}", file=sys.stderr)
            return 2
    return 0
