"""Validated immutable settings and project/guild helpers for `DiscordAdapter`."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from agentkit.chat._discord_names import Place
from agentkit.chat._validate import check_seconds, positive_int, require_str, segment

ENV_DISCORD_TOKEN = "AGENTKIT_CHAT_DISCORD_TOKEN"
ENV_DISCORD_CONFIG = "AGENTKIT_CHAT_DISCORD_CONFIG"
ENV_T3_TOKEN = "AGENTKIT_CHAT_T3_TOKEN"
DEFAULT_TITLE_HOLD = 600.0
RespondMode = Literal["all", "mention"]


def check_respond_mode(value: object, field: str = "respond") -> RespondMode:
    if value == "all":
        return "all"
    if value == "mention":
        return "mention"
    raise ValueError(f"{field} must be 'all' or 'mention'")


def check_snowflake(value: object, field: str) -> int:
    try:
        return positive_int(value, field)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be a positive integer") from None


def check_snowflakes(values: object, field: str) -> frozenset[int]:
    ids = (
        frozenset(values)
        if isinstance(values, Collection) and not isinstance(values, str)
        else frozenset()
    )
    if not ids or any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in ids
    ):
        raise ValueError(f"{field} must be a non-empty collection of positive integers")
    return ids


def channel_project(project_prefix: str, guild_id: int, parent_channel_id: int) -> str:
    return f"{project_prefix}-{guild_id}-{parent_channel_id}"


def project_place(
    project_prefix: str, guild_ids: frozenset[int], project: str
) -> Place:
    """Return `(guild_id, parent_id)` of `project` in an allowed guild."""
    match = re.fullmatch(rf"{re.escape(project_prefix)}-([0-9]+)-([0-9]+)", project)
    if match is None or int(match.group(1)) not in guild_ids:
        raise ValueError(f"Discord project is not in an allowed guild: {project!r}")
    return int(match.group(1)), int(match.group(2))


@dataclass(frozen=True, slots=True)
class DiscordSettings:
    """Validated immutable configuration for `DiscordAdapter`."""

    token: str
    guild_ids: frozenset[int]
    allowed_user_ids: frozenset[int] | None
    respond: RespondMode
    project: str
    default_channel_id: int | None
    send_timeout: float
    reconcile_status: bool
    status_delay: float
    status_unblock_delay: float
    status_cooldown_window: float
    status_max_renames: int
    title_hold: float
    data_dir: str | Path | None
    taskboard: Any
    client_factory: Callable[[], Any] | None
    clock: Callable[[], float]

    @classmethod
    def from_kwargs(
        cls,
        *,
        token: str,
        guild_ids: Collection[int],
        allowed_user_ids: Collection[int] | None = None,
        respond: RespondMode = "all",
        project: str = "discord",
        default_channel_id: int | None = None,
        send_timeout: float = 30.0,
        reconcile_status: bool = False,
        status_delay: float = 30.0,
        status_unblock_delay: float = 60.0,
        status_cooldown_window: float = 600.0,
        status_max_renames: int = 2,
        title_hold: float = 0.0,
        data_dir: str | Path | None = None,
        taskboard: Any = None,
        client_factory: Callable[[], Any] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> DiscordSettings:
        if client_factory is not None and not callable(client_factory):
            raise TypeError("client_factory must be callable")
        checked_token = require_str(token, "token", non_empty=True)
        checked_project = segment(
            require_str(project, "project", non_empty=True), "project"
        )
        checked_timeout = check_seconds(send_timeout, "send_timeout", allow_zero=False)
        if not isinstance(reconcile_status, bool):
            raise TypeError("reconcile_status must be a bool")
        checked_title_hold = check_seconds(title_hold, "title_hold", allow_zero=True)
        checked_guilds = check_snowflakes(guild_ids, "guild_ids")
        checked_default = (
            None
            if default_channel_id is None
            else check_snowflake(default_channel_id, "default_channel_id")
        )
        checked_users = (
            None
            if allowed_user_ids is None
            else check_snowflakes(allowed_user_ids, "allowed_user_ids")
        )
        checked_respond = check_respond_mode(respond, "respond")
        parsed_taskboard: Any = None
        if taskboard is not None:
            from agentkit.chat._taskboard import TaskboardConfig

            if isinstance(taskboard, TaskboardConfig):
                parsed_taskboard = taskboard
            elif isinstance(taskboard, dict):
                parsed_taskboard = TaskboardConfig.from_mapping(taskboard)
            else:
                raise TypeError("taskboard must be a TaskboardConfig or config dict")
        return cls(
            token=checked_token,
            guild_ids=checked_guilds,
            allowed_user_ids=checked_users,
            respond=checked_respond,
            project=checked_project,
            default_channel_id=checked_default,
            send_timeout=checked_timeout,
            reconcile_status=reconcile_status,
            status_delay=status_delay,
            status_unblock_delay=status_unblock_delay,
            status_cooldown_window=status_cooldown_window,
            status_max_renames=status_max_renames,
            title_hold=checked_title_hold,
            data_dir=data_dir,
            taskboard=parsed_taskboard,
            client_factory=client_factory,
            clock=clock,
        )
