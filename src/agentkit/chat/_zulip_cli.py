"""`agentkit chat zulip` config loading and CLI runner on `_app_config` and `_app`."""

from __future__ import annotations

import contextlib
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import agentkit.chat.zulip as zulip_mod
from agentkit.chat._app import (
    ENV_T3_TOKEN,
    CliError,
    chat_command,
    cli_errors,
    install_signals,
    open_runtime,
    run_bridge,
)
from agentkit.chat._app_config import (
    load_object,
    parse_t3code,
    reject_unknown_keys,
    require_path,
)
from agentkit.chat._core import Core
from agentkit.chat._prompts import zulip_system_prompt
from agentkit.chat._zulip_settings import (
    ENV_ZULIP_CONFIG,
    ENV_ZULIP_RC,
    load_zuliprc,
)

_SECRET_HINT = f"put credentials in {ENV_ZULIP_RC} or {ENV_T3_TOKEN}"
_ADAPTER_KEYS = frozenset(
    {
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
    }
)


@dataclass(frozen=True, slots=True)
class ZulipConfig:
    data_dir: str
    socket_path: str
    t3code: dict[str, Any]
    adapter_options: dict[str, Any]


def load_config(path: str | Path) -> ZulipConfig:
    """Load a config file; `ZulipAdapter` checks the values of its own options."""
    data = load_object(path)
    known = _ADAPTER_KEYS | {"data_dir", "socket_path", "t3code"}
    reject_unknown_keys(data, known, "config", secret_hint=_SECRET_HINT)
    return ZulipConfig(
        data_dir=require_path(data, "data_dir"),
        socket_path=require_path(data, "socket_path"),
        t3code=parse_t3code(
            data.get("t3code"), attach_only=False, secret_hint=_SECRET_HINT
        ),
        adapter_options={k: v for k, v in data.items() if k in _ADAPTER_KEYS},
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
        adapter = zulip_mod.ZulipAdapter(
            credentials=load_zuliprc(zuliprc_path), **config.adapter_options
        )
        prompt = zulip_system_prompt(config.socket_path)
        runtime = open_runtime(config, prompt)

    def start(stack: contextlib.ExitStack, _core: Core) -> None:
        r_fd, w_fd = os.pipe()
        os.set_blocking(w_fd, False)
        stack.callback(os.close, r_fd)
        stack.callback(os.close, w_fd)
        done = False

        def wake() -> None:
            with contextlib.suppress(OSError):
                os.write(w_fd, b"\x01")

        def watch() -> None:
            with contextlib.suppress(OSError):
                os.read(r_fd, 1)
            if not done:
                adapter.stop()

        def finish() -> None:
            nonlocal done
            done = True
            wake()

        thread = threading.Thread(
            target=watch, name="agentkit-chat-zulip-signal", daemon=True
        )
        thread.start()
        stack.callback(thread.join, 2.0)
        stack.callback(finish)
        install_signals(stack, wake)

    backend = adapter.read_backend
    run_bridge(
        config,
        adapter,
        runtime,
        prompt,
        start=start,
        handle_signals=False,
        externals=() if backend is None else (backend,),
        resolve_open_project=adapter.resolve_channel_project,
    )
