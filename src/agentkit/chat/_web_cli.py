"""`agentkit chat web` runner wiring `WebServer` to attach-only T3 Code sessions."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import os
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit.chat._app import (
    install_signals as _install_signals,
)
from agentkit.chat._app import (
    open_t3_stack,
    start_autotitle,
)
from agentkit.chat._app_config import (
    load_object,
    parse_autotitle,
    parse_t3code,
    reject_unknown_keys,
    require_path,
)
from agentkit.chat._web_adapter import WebAdapter
from agentkit.chat.web import WebServer

ENV_WEB_CONFIG = "AGENTKIT_CHAT_WEB_CONFIG"
ENV_WEB_TOKEN = "AGENTKIT_CHAT_WEB_TOKEN"
ENV_T3_TOKEN = "AGENTKIT_CHAT_T3_TOKEN"
DEFAULT_PORT = 17920
DEFAULT_MAX_OPEN_THREADS = 15

_SECRET_HINT = f"set {ENV_WEB_TOKEN} or {ENV_T3_TOKEN}"
_CONFIG_KEYS = frozenset(
    {
        "data_dir",
        "socket_path",
        "host",
        "port",
        "max_open_threads",
        "t3code",
        "autotitle",
    }
)


@dataclass(frozen=True, slots=True)
class WebConfig:
    data_dir: str
    socket_path: str
    host: str
    port: int
    max_open_threads: int
    t3code: dict[str, Any]
    autotitle: dict[str, Any] | None = None


def load_config(path: str | Path) -> WebConfig:
    """Parse and validate an `agentkit chat web` JSON config file."""
    data = load_object(path)
    reject_unknown_keys(data, _CONFIG_KEYS, "config", secret_hint=_SECRET_HINT)
    t3code = parse_t3code(
        data.get("t3code"), attach_only=True, secret_hint=_SECRET_HINT
    )
    host = data.get("host", "127.0.0.1")
    if not isinstance(host, str) or not host:
        raise ValueError("config.host must be a non-empty string")
    port = data.get("port", DEFAULT_PORT)
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise ValueError("config.port must be an integer from 0 to 65535")
    cap = data.get("max_open_threads", DEFAULT_MAX_OPEN_THREADS)
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise ValueError("config.max_open_threads must be a positive integer")
    autotitle = parse_autotitle(
        data.get("autotitle"),
        allow_title_hold=False,
        secret_hint=_SECRET_HINT,
    )
    return WebConfig(
        data_dir=require_path(data, "data_dir"),
        socket_path=require_path(data, "socket_path"),
        host=host,
        port=port,
        max_open_threads=cap,
        t3code=t3code,
        autotitle=autotitle,
    )


def run(argv: Sequence[str] | None = None) -> int:
    """Run the `agentkit chat web` server until SIGINT or SIGTERM."""
    parser = argparse.ArgumentParser(
        prog="agentkit chat web",
        description="Serve agentkit chat threads over local HTTP/SSE for T3 Code sessions.",
    )
    parser.add_argument(
        "--config",
        help=f"Path to the JSON config file (defaults to {ENV_WEB_CONFIG}).",
    )
    args = parser.parse_args(argv)
    config_path = args.config or os.environ.get(ENV_WEB_CONFIG, "")
    if not config_path:
        print(
            f"agentkit chat web: pass --config or set {ENV_WEB_CONFIG}", file=sys.stderr
        )
        return 2
    if importlib.util.find_spec("websockets") is None:
        print(
            "agentkit chat web requires agentkit[t3code] (websockets>=15)",
            file=sys.stderr,
        )
        return 2
    try:
        config = load_config(config_path)
        # Imported here so `agentkit.chat.web` stays importable without T3 wiring.
        from agentkit.chat.t3code import T3Runtime, t3_reply_hint, t3_system_prompt

        prompt = t3_system_prompt(config.socket_path, supports_files=True)
        runtime = T3Runtime(
            **config.t3code,
            project_id=None,
            token=os.environ.get(ENV_T3_TOKEN, ""),
            system_prompt=prompt,
            reply_hint=t3_reply_hint(config.socket_path),
        )
        adapter = WebAdapter(config.data_dir)
    except (OSError, TypeError, ValueError) as exc:
        print(f"agentkit chat web: {exc}", file=sys.stderr)
        return 2
    stop = threading.Event()
    with contextlib.ExitStack() as stack:
        stack.callback(adapter.close)
        _install_signals(stack, stop)
        try:
            t3 = stack.enter_context(
                open_t3_stack(
                    data_dir=config.data_dir,
                    adapter=adapter,
                    runtime=runtime,
                    socket_path=config.socket_path,
                    system_prompt=prompt,
                    max_open_threads=config.max_open_threads,
                )
            )
            if config.autotitle is not None:
                start_autotitle(stack, t3.core, config.data_dir, config.autotitle)
            server = stack.enter_context(
                WebServer(
                    t3.router,
                    adapter,
                    host=config.host,
                    port=config.port,
                    token=os.environ.get(ENV_WEB_TOKEN, ""),
                )
            )
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            print(f"agentkit chat web: {exc}", file=sys.stderr)
            return 2
        print(
            f"agentkit chat web: listening on {server.url}", file=sys.stderr, flush=True
        )
        while not stop.wait(0.5):
            pass
    return 0
