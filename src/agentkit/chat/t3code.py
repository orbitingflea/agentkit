"""Optional T3 Code runtime adapter (`T3Runtime`), local thread bridge (`T3Bridge`), and `agentkit chat t3` CLI."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence

from agentkit.chat import _t3_client
from agentkit.chat._cli import build_parser, run_cli
from agentkit.chat._prompts import t3_reply_hint, t3_system_prompt
from agentkit.chat._t3_bridge import T3Bridge
from agentkit.chat._t3_runtime import T3Runtime
from agentkit.chat._t3_watcher import T3FailureWatcher

__all__ = [
    "ENV_T3_SOCKET",
    "ENV_T3_THREAD_ID",
    "T3Bridge",
    "T3FailureWatcher",
    "T3Runtime",
    "cli_entrypoint",
    "t3_reply_hint",
    "t3_system_prompt",
]

ENV_T3_THREAD_ID = "T3CODE_THREAD_ID"
ENV_T3_SOCKET = "AGENTKIT_CHAT_T3_SOCKET"
# Commands a caller may run without setting `T3CODE_THREAD_ID`.
_ANONYMOUS_COMMANDS = frozenset({"list", "read", "open-thread"})
# Preserved for cross-module and test compatibility.
_require_str = _t3_client._require_str
_SENT_PROMPTS_CAP = 4096


def cli_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Run `agentkit chat t3`, routing by `T3CODE_THREAD_ID` over a `T3Bridge` socket."""
    parser = build_parser("agentkit chat t3")
    parser.add_argument(
        "--socket",
        help=f"Path to the T3Bridge Unix socket (defaults to {ENV_T3_SOCKET}).",
    )
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    sub.choices["open-thread"].add_argument(
        "--bind", dest="subscribe", action="store_true", help="Same as --subscribe."
    )
    args = parser.parse_args(argv)
    socket_path = args.socket or os.environ.get(ENV_T3_SOCKET, "")
    t3_thread_id = os.environ.get(ENV_T3_THREAD_ID, "")
    subscribe = args.cmd == "open-thread" and args.subscribe
    explicit_target = (
        args.cmd == "post" and args.channel is not None and args.thread is not None
    )
    if not t3_thread_id and (
        (args.cmd not in _ANONYMOUS_COMMANDS and not explicit_target) or subscribe
    ):
        print(f"agentkit chat t3: {ENV_T3_THREAD_ID} must be set", file=sys.stderr)
        return 2
    if not socket_path:
        print(
            f"agentkit chat t3: pass --socket or set {ENV_T3_SOCKET}",
            file=sys.stderr,
        )
        return 2
    return run_cli(
        args, socket_path=socket_path, token=t3_thread_id, prog="agentkit chat t3"
    )
