"""CLI entry point and config loader for `agentkit chat wecom`."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentkit.chat._app import (
    ENV_T3_TOKEN,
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
    parse_t3code,
    reject_unknown_keys,
    require_path,
)
from agentkit.chat._core import Core
from agentkit.chat._prompts import wecom_system_prompt
from agentkit.chat._validate import check_seconds, segment
from agentkit.chat._wecom_wire import (
    DEFAULT_HEARTBEAT_INTERVAL,
    DEFAULT_HISTORY_LOOKBACK_DAYS,
    DEFAULT_SEND_TIMEOUT,
    DEFAULT_WS_URL,
    ENV_WECOM_BOT_ID,
    ENV_WECOM_CONFIG,
    ENV_WECOM_MSG_MCP_URL,
    ENV_WECOM_SECRET,
    WeComHistoryPollConfig,
)
from agentkit.chat.wecom import WeComAdapter

__all__ = ["WeComConfig", "cli_entrypoint", "load_config"]

_SECRET_HINT = (
    f"put credentials in {ENV_WECOM_BOT_ID}, {ENV_WECOM_SECRET}, "
    f"{ENV_WECOM_MSG_MCP_URL}, or {ENV_T3_TOKEN}"
)
_CONFIG_KEYS = frozenset(
    {
        "data_dir",
        "socket_path",
        "project",
        "allowed_user_ids",
        "send_timeout",
        "heartbeat_interval",
        "ws_url",
        "t3code",
        "autotitle",
        "history_poll",
    }
)
_HISTORY_POLL_KEYS = frozenset(
    {
        "fast_interval",
        "fast_window",
        "slow_interval",
        "slow_window",
        "lookback_days",
        "timeout",
    }
)


@dataclass(frozen=True, slots=True)
class WeComConfig:
    """Validated JSON configuration for `agentkit chat wecom`."""

    data_dir: str
    socket_path: str
    project: str
    allowed_user_ids: frozenset[str] | None
    send_timeout: float
    heartbeat_interval: float
    ws_url: str
    t3code: dict[str, Any]
    autotitle: dict[str, Any] | None = None
    history_poll: WeComHistoryPollConfig = field(default_factory=WeComHistoryPollConfig)


def _parse_user_ids(value: object) -> frozenset[str] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError("config.allowed_user_ids must be a list of non-empty strings")
    return frozenset(item.strip() for item in value)


def _parse_history_poll(value: object) -> WeComHistoryPollConfig:
    if value is None:
        return WeComHistoryPollConfig()
    if not isinstance(value, Mapping):
        raise TypeError("config.history_poll must be a JSON object")
    reject_unknown_keys(
        value, _HISTORY_POLL_KEYS, "config.history_poll", secret_hint=_SECRET_HINT
    )
    days = value.get("lookback_days", DEFAULT_HISTORY_LOOKBACK_DAYS)
    if isinstance(days, bool) or not isinstance(days, int) or not (1 <= days <= 7):
        raise ValueError("config.history_poll.lookback_days must be an integer 1..7")
    defaults = WeComHistoryPollConfig()
    durations = {
        name: check_seconds(
            value.get(name, getattr(defaults, name)),
            f"config.history_poll.{name}",
            allow_zero=name.endswith("_window"),
        )
        for name in sorted(_HISTORY_POLL_KEYS - {"lookback_days"})
    }
    return WeComHistoryPollConfig(lookback_days=days, **durations)


def load_config(path: str | Path) -> WeComConfig:
    """Load and validate an `agentkit chat wecom` JSON config file."""
    data = load_object(path)
    reject_unknown_keys(data, _CONFIG_KEYS, "config", secret_hint=_SECRET_HINT)
    t3code = parse_t3code(
        data.get("t3code"), attach_only=False, secret_hint=_SECRET_HINT
    )
    project = data.get("project", "wecom")
    segment(project, "config.project")
    ws_url = data.get("ws_url", DEFAULT_WS_URL)
    if not isinstance(ws_url, str) or not ws_url.startswith(("ws://", "wss://")):
        raise ValueError("config.ws_url must be a ws:// or wss:// URL")
    send_timeout = check_seconds(
        data.get("send_timeout", DEFAULT_SEND_TIMEOUT),
        "config.send_timeout",
        allow_zero=False,
    )
    heartbeat_interval = check_seconds(
        data.get("heartbeat_interval", DEFAULT_HEARTBEAT_INTERVAL),
        "config.heartbeat_interval",
        allow_zero=False,
    )
    autotitle = parse_autotitle(
        data.get("autotitle"),
        allow_title_hold=False,
        secret_hint=_SECRET_HINT,
    )
    history_poll = _parse_history_poll(data.get("history_poll"))
    return WeComConfig(
        data_dir=require_path(data, "data_dir"),
        socket_path=require_path(data, "socket_path"),
        project=project,
        allowed_user_ids=_parse_user_ids(data.get("allowed_user_ids")),
        send_timeout=send_timeout,
        heartbeat_interval=heartbeat_interval,
        ws_url=ws_url,
        t3code=t3code,
        autotitle=autotitle,
        history_poll=history_poll,
    )


@chat_command(
    "agentkit chat wecom",
    "Run the agentkit chat WeCom AI Bot bridge for T3 Code.",
    ENV_WECOM_CONFIG,
)
def cli_entrypoint(config_path: str) -> None:
    """Run the `agentkit chat wecom` bridge connecting WeCom chats to T3 Code."""
    bot_id = os.environ.get(ENV_WECOM_BOT_ID, "").strip()
    secret = os.environ.get(ENV_WECOM_SECRET, "").strip()
    if not bot_id or not secret:
        raise CliError(f"{ENV_WECOM_BOT_ID} and {ENV_WECOM_SECRET} must be set")
    with cli_errors():
        config = load_config(config_path)
        prompt = wecom_system_prompt(config.socket_path)
        runtime = open_runtime(config, prompt, supports_edit=False)
        adapter = WeComAdapter(
            bot_id=bot_id,
            secret=secret,
            data_dir=config.data_dir,
            project=config.project,
            allowed_user_ids=config.allowed_user_ids,
            ws_url=config.ws_url,
            send_timeout=config.send_timeout,
            heartbeat_interval=config.heartbeat_interval,
            msg_mcp_url=os.environ.get(ENV_WECOM_MSG_MCP_URL, "").strip(),
            history_poll=config.history_poll,
        )

    def start(stack: contextlib.ExitStack, core: Core) -> None:
        if config.autotitle is not None:
            start_autotitle(stack, core, config.autotitle)

    run_bridge(config, adapter, runtime, prompt, start=start, handle_signals=True)
