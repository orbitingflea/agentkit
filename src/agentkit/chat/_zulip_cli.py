"""`agentkit chat zulip` config loading and CLI runner on `_app_config` and `_app`."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import agentkit.chat.zulip as zulip_mod
from agentkit.chat._app import (
    ENV_T3_TOKEN,
    CliError,
    chat_command,
    cli_errors,
    open_runtime,
    run_bridge,
)
from agentkit.chat._app_config import (
    load_object,
    parse_t3code,
    reject_unknown_keys,
    require_path,
)
from agentkit.chat._prompts import zulip_system_prompt
from agentkit.chat._validate import check_seconds
from agentkit.chat._zulip_settings import (
    DEFAULT_ADOPT_HISTORY,
    DEFAULT_SEND_TIMEOUT,
    ENV_ZULIP_CONFIG,
    ENV_ZULIP_RC,
    MAX_ADOPT_HISTORY,
    StreamConfig,
    check_positive_int,
    check_positive_ints,
    load_zuliprc,
    validate_read_stream_policy_config,
    validate_stream_policy_config,
)

_SECRET_HINT = f"put credentials in {ENV_ZULIP_RC} or {ENV_T3_TOKEN}"
_CONFIG_KEYS = frozenset(
    {
        "data_dir",
        "socket_path",
        "project",
        "streams",
        "listen_public_streams",
        "listen_private_streams",
        "blocked_stream_ids",
        "read_public_streams",
        "read_private_streams",
        "read_streams",
        "blocked_read_stream_ids",
        "allowed_user_ids",
        "allow_guests",
        "adopt_history",
        "send_timeout",
        "operator_user_id",
        "t3code",
    }
)


@dataclass(frozen=True, slots=True)
class ZulipConfig:
    data_dir: str
    socket_path: str
    project: str
    streams: tuple[StreamConfig, ...]
    allowed_user_ids: frozenset[int] | None
    allow_guests: bool
    adopt_history: int
    send_timeout: float
    t3code: dict[str, Any]
    operator_user_id: int | None = None
    listen_public_streams: bool = False
    listen_private_streams: bool = False
    blocked_stream_ids: frozenset[int] = frozenset()
    read_public_streams: bool = False
    read_private_streams: bool = False
    read_streams: frozenset[int] = frozenset()
    blocked_read_stream_ids: frozenset[int] = frozenset()


def load_config(path: str | Path) -> ZulipConfig:
    """Load and validate an `agentkit chat zulip` JSON config file."""
    data = load_object(path)
    reject_unknown_keys(data, _CONFIG_KEYS, "config", secret_hint=_SECRET_HINT)
    t3code = parse_t3code(
        data.get("t3code"), attach_only=False, secret_hint=_SECRET_HINT
    )
    allowed_user_ids = data.get("allowed_user_ids")
    allow_guests = data.get("allow_guests", False)
    if not isinstance(allow_guests, bool):
        raise TypeError("config.allow_guests must be a bool")
    adopt_history = data.get("adopt_history", DEFAULT_ADOPT_HISTORY)
    if (
        isinstance(adopt_history, bool)
        or not isinstance(adopt_history, int)
        or not 0 <= adopt_history <= MAX_ADOPT_HISTORY
    ):
        raise ValueError(
            f"config.adopt_history must be an integer between 0 and {MAX_ADOPT_HISTORY}"
        )
    send_timeout = check_seconds(
        data.get("send_timeout", DEFAULT_SEND_TIMEOUT),
        "config.send_timeout",
        allow_zero=False,
    )
    operator_user_id = data.get("operator_user_id")
    streams, listen_public, listen_private, blocked_stream_ids = (
        validate_stream_policy_config(
            streams=data.get("streams", ()),
            listen_public_streams=data.get("listen_public_streams", False),
            listen_private_streams=data.get("listen_private_streams", False),
            blocked_stream_ids=data.get("blocked_stream_ids"),
            prefix="config",
        )
    )
    read_streams, read_public, read_private, blocked_read_stream_ids = (
        validate_read_stream_policy_config(
            read_streams=data.get("read_streams", ()),
            read_public_streams=data.get("read_public_streams", False),
            read_private_streams=data.get("read_private_streams", False),
            blocked_read_stream_ids=data.get("blocked_read_stream_ids"),
            prefix="config",
        )
    )
    return ZulipConfig(
        data_dir=require_path(data, "data_dir"),
        socket_path=require_path(data, "socket_path"),
        project=data.get("project", "zulip"),
        streams=streams,
        allowed_user_ids=(
            None
            if allowed_user_ids is None
            else check_positive_ints(allowed_user_ids, "config.allowed_user_ids")
        ),
        allow_guests=allow_guests,
        adopt_history=adopt_history,
        send_timeout=send_timeout,
        t3code=t3code,
        operator_user_id=(
            None
            if operator_user_id is None
            else check_positive_int(operator_user_id, "config.operator_user_id")
        ),
        listen_public_streams=listen_public,
        listen_private_streams=listen_private,
        blocked_stream_ids=blocked_stream_ids,
        read_public_streams=read_public,
        read_private_streams=read_private,
        read_streams=read_streams,
        blocked_read_stream_ids=blocked_read_stream_ids,
    )


@chat_command(
    "agentkit chat zulip",
    "Run the agentkit chat Zulip-to-T3-Code bridge.",
    ENV_ZULIP_CONFIG,
)
def run(config_path: str) -> None:
    """Run the `agentkit chat zulip` bridge connecting Zulip topics to T3 Code."""
    zuliprc_path = os.environ.get(ENV_ZULIP_RC, "")
    if not zuliprc_path:
        raise CliError(f"{ENV_ZULIP_RC} must be set")
    with cli_errors():
        config = load_config(config_path)
        credentials = load_zuliprc(zuliprc_path)
        prompt = zulip_system_prompt(config.socket_path)
        runtime = open_runtime(config, prompt)
        adapter = zulip_mod.ZulipAdapter(
            credentials=credentials,
            streams=config.streams,
            listen_public_streams=config.listen_public_streams,
            listen_private_streams=config.listen_private_streams,
            blocked_stream_ids=config.blocked_stream_ids,
            read_public_streams=config.read_public_streams,
            read_private_streams=config.read_private_streams,
            read_streams=config.read_streams,
            blocked_read_stream_ids=config.blocked_read_stream_ids,
            allowed_user_ids=config.allowed_user_ids,
            allow_guests=config.allow_guests,
            project=config.project,
            adopt_history=config.adopt_history,
            send_timeout=config.send_timeout,
            operator_user_id=config.operator_user_id,
        )
    backend = adapter.read_backend
    run_bridge(
        config,
        adapter,
        runtime,
        prompt,
        handle_signals=True,
        externals=() if backend is None else (backend,),
        resolve_open_project=adapter.resolve_channel_project,
    )
