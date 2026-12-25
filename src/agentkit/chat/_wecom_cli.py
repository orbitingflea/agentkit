"""CLI entrypoint and JSON config loading for `agentkit chat wecom`."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import logging
import os
import signal
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import Any

from agentkit.chat._app import open_t3_stack, start_autotitle
from agentkit.chat._app_config import (
    load_object,
    parse_autotitle,
    parse_t3code,
    reject_unknown_keys,
    require_path,
)
from agentkit.chat._prompts import t3_reply_hint, wecom_system_prompt
from agentkit.chat._validate import check_seconds, segment
from agentkit.chat._wecom_wire import (
    DEFAULT_HEARTBEAT_INTERVAL,
    DEFAULT_HISTORY_FAST_INTERVAL,
    DEFAULT_HISTORY_FAST_WINDOW,
    DEFAULT_HISTORY_LOOKBACK_DAYS,
    DEFAULT_HISTORY_SLOW_INTERVAL,
    DEFAULT_HISTORY_SLOW_WINDOW,
    DEFAULT_HISTORY_TIMEOUT,
    DEFAULT_SEND_TIMEOUT,
    DEFAULT_WS_URL,
    WeComHistoryPollConfig,
)
from agentkit.chat.wecom import WeComAdapter

ENV_WECOM_CONFIG = "AGENTKIT_CHAT_WECOM_CONFIG"
ENV_WECOM_BOT_ID = "AGENTKIT_CHAT_WECOM_BOT_ID"
ENV_WECOM_SECRET = "AGENTKIT_CHAT_WECOM_SECRET"
ENV_WECOM_MSG_MCP_URL = "AGENTKIT_CHAT_WECOM_MSG_MCP_URL"
ENV_T3_TOKEN = "AGENTKIT_CHAT_T3_TOKEN"

_SECRET_HINT = (
    f"put credentials in {ENV_WECOM_BOT_ID}, {ENV_WECOM_SECRET}, "
    f"{ENV_WECOM_MSG_MCP_URL}, or {ENV_T3_TOKEN}"
)
_SECRET_KEY_PARTS = ("token", "key", "secret", "password", "bot_id", "mcp_url")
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


def _check_keys(data: Mapping[str, Any], allowed: frozenset[str], where: str) -> None:
    unknown = sorted(set(data) - allowed)
    if any(any(part in key.lower() for part in _SECRET_KEY_PARTS) for key in unknown):
        raise ValueError(f"{where} must not hold secrets; {_SECRET_HINT}")
    reject_unknown_keys(data, allowed, where, secret_hint=_SECRET_HINT)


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
    _check_keys(value, _HISTORY_POLL_KEYS, "config.history_poll")
    days = value.get("lookback_days", DEFAULT_HISTORY_LOOKBACK_DAYS)
    if isinstance(days, bool) or not isinstance(days, int) or not (1 <= days <= 7):
        raise ValueError("config.history_poll.lookback_days must be an integer 1..7")
    return WeComHistoryPollConfig(
        fast_interval=check_seconds(
            value.get("fast_interval", DEFAULT_HISTORY_FAST_INTERVAL),
            "config.history_poll.fast_interval",
            allow_zero=False,
        ),
        fast_window=check_seconds(
            value.get("fast_window", DEFAULT_HISTORY_FAST_WINDOW),
            "config.history_poll.fast_window",
            allow_zero=True,
        ),
        slow_interval=check_seconds(
            value.get("slow_interval", DEFAULT_HISTORY_SLOW_INTERVAL),
            "config.history_poll.slow_interval",
            allow_zero=False,
        ),
        slow_window=check_seconds(
            value.get("slow_window", DEFAULT_HISTORY_SLOW_WINDOW),
            "config.history_poll.slow_window",
            allow_zero=True,
        ),
        lookback_days=days,
        timeout=check_seconds(
            value.get("timeout", DEFAULT_HISTORY_TIMEOUT),
            "config.history_poll.timeout",
            allow_zero=False,
        ),
    )


def load_config(path: str | Path) -> WeComConfig:
    """Load and validate an `agentkit chat wecom` JSON config file."""
    data = load_object(path)
    _check_keys(data, _CONFIG_KEYS, "config")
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


def _install_stop_signals(stack: contextlib.ExitStack, stop_fn: Any) -> None:
    def handle(_signum: int, _frame: FrameType | None) -> None:
        stop_fn()

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous = signal.signal(signum, handle)
        stack.callback(signal.signal, signum, previous)


def run(argv: Sequence[str] | None = None) -> int:
    """Run the `agentkit chat wecom` bridge connecting WeCom chats to T3 Code."""
    parser = argparse.ArgumentParser(
        prog="agentkit chat wecom",
        description="Run the agentkit chat WeCom AI Bot bridge for T3 Code.",
    )
    parser.add_argument(
        "--config",
        help=f"Path to the JSON config file (defaults to {ENV_WECOM_CONFIG}).",
    )
    args = parser.parse_args(argv)
    config_path = args.config or os.environ.get(ENV_WECOM_CONFIG, "")
    bot_id = os.environ.get(ENV_WECOM_BOT_ID, "").strip()
    secret = os.environ.get(ENV_WECOM_SECRET, "").strip()
    if not config_path:
        print(
            f"agentkit chat wecom: pass --config or set {ENV_WECOM_CONFIG}",
            file=sys.stderr,
        )
        return 2
    if not bot_id or not secret:
        print(
            f"agentkit chat wecom: {ENV_WECOM_BOT_ID} and {ENV_WECOM_SECRET} must be set",
            file=sys.stderr,
        )
        return 2
    if importlib.util.find_spec("websockets") is None:
        print(
            "agentkit chat wecom requires agentkit[t3code] (websockets>=15)",
            file=sys.stderr,
        )
        return 2
    try:
        config = load_config(config_path)
        from agentkit.chat.t3code import T3Runtime

        prompt = wecom_system_prompt(config.socket_path)
        t3_kwargs: dict[str, Any] = {
            "runtime_mode": "approval-required",
            **config.t3code,
        }
        runtime = T3Runtime(
            **t3_kwargs,
            token=os.environ.get(ENV_T3_TOKEN, ""),
            system_prompt=prompt,
            reply_hint=t3_reply_hint(config.socket_path, supports_edit=False),
        )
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
    except (OSError, TypeError, ValueError) as exc:
        print(f"agentkit chat wecom: {exc}", file=sys.stderr)
        return 2

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    with contextlib.ExitStack() as stack:
        _install_stop_signals(stack, adapter.stop)
        t3 = stack.enter_context(
            open_t3_stack(
                data_dir=config.data_dir,
                adapter=adapter,
                runtime=runtime,
                socket_path=config.socket_path,
                system_prompt=prompt,
                validate_bind_session=runtime.validate_session,
            )
        )
        if config.autotitle is not None:
            start_autotitle(stack, t3.core, config.data_dir, config.autotitle)
        adapter.bind(t3.router)
        try:
            with contextlib.suppress(KeyboardInterrupt):
                adapter.run()
        except RuntimeError as exc:
            print(f"agentkit chat wecom: {exc}", file=sys.stderr)
            return 2
    return 0
