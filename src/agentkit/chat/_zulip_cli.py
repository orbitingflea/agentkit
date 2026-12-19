"""`agentkit-chat-zulip` config loading and CLI runner on `_app_config` and `_app`."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import logging
import os
import signal
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any

import agentkit.chat.zulip as zulip_mod
from agentkit.chat._app import open_t3_stack
from agentkit.chat._app_config import (
    load_object,
    parse_t3code,
    reject_unknown_keys,
    require_path,
)
from agentkit.chat._core import Core
from agentkit.chat._external import ExternalBackend
from agentkit.chat._prompts import t3_reply_hint, zulip_system_prompt
from agentkit.chat._router import Router
from agentkit.chat._t3_backend import T3ChatBackend
from agentkit.chat._validate import check_seconds
from agentkit.chat._zulip_settings import (
    DEFAULT_ADOPT_HISTORY,
    DEFAULT_SEND_TIMEOUT,
    ENV_T3_TOKEN,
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
_SECRET_KEY_PARTS = ("token", "key", "secret", "password")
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


def _check_config_keys(data: dict[str, Any]) -> None:
    unknown = sorted(set(data) - _CONFIG_KEYS)
    if any(any(part in key.lower() for part in _SECRET_KEY_PARTS) for key in unknown):
        raise ValueError(f"config must not hold secrets; {_SECRET_HINT}")
    reject_unknown_keys(data, _CONFIG_KEYS, "config", secret_hint=_SECRET_HINT)


def load_config(path: str | Path) -> ZulipConfig:
    """Load and validate an `agentkit-chat-zulip` JSON config file."""
    data = load_object(path)
    _check_config_keys(data)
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


def _install_stop_signals(stack: contextlib.ExitStack, stop_fn: Any) -> None:
    def handle(_signum: int, _frame: FrameType | None) -> None:
        stop_fn()

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous = signal.signal(signum, handle)
        stack.callback(signal.signal, signum, previous)


def run(argv: Sequence[str] | None = None) -> int:
    """Run the `agentkit-chat-zulip` bridge connecting Zulip topics to T3 Code."""
    parser = argparse.ArgumentParser(
        prog="agentkit-chat-zulip",
        description="Run the agentkit-chat Zulip-to-T3-Code bridge.",
    )
    parser.add_argument(
        "--config",
        help=f"Path to the JSON config file (defaults to {ENV_ZULIP_CONFIG}).",
    )
    args = parser.parse_args(argv)
    config_path = args.config or os.environ.get(ENV_ZULIP_CONFIG, "")
    zuliprc_path = os.environ.get(ENV_ZULIP_RC, "")
    if not config_path:
        print(
            f"agentkit-chat-zulip: pass --config or set {ENV_ZULIP_CONFIG}",
            file=sys.stderr,
        )
        return 2
    if not zuliprc_path:
        print(f"agentkit-chat-zulip: {ENV_ZULIP_RC} must be set", file=sys.stderr)
        return 2
    if importlib.util.find_spec("websockets") is None:
        print(
            "agentkit-chat-zulip requires agentkit-chat[t3code] (websockets>=15)",
            file=sys.stderr,
        )
        return 2
    try:
        config = load_config(config_path)
        credentials = load_zuliprc(zuliprc_path)
        # Imported lazily so `agentkit.chat.zulip` stays free of `websockets`.
        from agentkit.chat.t3code import T3Bridge, T3FailureWatcher, T3Runtime

        prompt = zulip_system_prompt(config.socket_path)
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
        externals_list: list[ExternalBackend] = []
        if t3_token.strip():
            externals_list.append(
                T3ChatBackend(
                    base_url=config.t3code["base_url"],
                    token=t3_token,
                    timeout=config.t3code.get("timeout", 30.0),
                )
            )
        if adapter.read_backend is not None:
            externals_list.append(adapter.read_backend)
        externals: tuple[ExternalBackend, ...] = tuple(externals_list)
    except (OSError, TypeError, ValueError) as exc:
        print(f"agentkit-chat-zulip: {exc}", file=sys.stderr)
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
                externals=externals,
                resolve_open_project=adapter.resolve_channel_project,
                validate_bind_session=runtime.validate_session,
                core_factory=Core,
                router_factory=Router,
                bridge_factory=T3Bridge,
                watcher_factory=T3FailureWatcher,
            )
        )
        adapter.bind(t3.router)
        try:
            with contextlib.suppress(KeyboardInterrupt):
                adapter.run()
        except RuntimeError as exc:
            print(f"agentkit-chat-zulip: {exc}", file=sys.stderr)
            return 2
    return 0
