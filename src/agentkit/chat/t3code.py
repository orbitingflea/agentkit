"""Optional T3 Code runtime adapter (`T3Runtime`), local thread bridge (`T3Bridge`), and `agentkit chat t3` CLI."""

from __future__ import annotations

import argparse
import os
import sys
import typing as _typing
from collections.abc import Sequence
from importlib import import_module as _import_module

from agentkit.chat._cli import build_parser, run_cli

if _typing.TYPE_CHECKING:
    from agentkit.chat._prompts import t3_reply_hint, t3_system_prompt
    from agentkit.chat._t3_bridge import T3Bridge
    from agentkit.chat._t3_runtime import T3Runtime
    from agentkit.chat._t3_voice import T3Voice
    from agentkit.chat._t3_watcher import T3FailureWatcher

_EXPORTS: dict[str, str] = {
    name: module
    for module, names in (
        ("._prompts", ("t3_reply_hint", "t3_system_prompt")),
        ("._t3_bridge", ("T3Bridge",)),
        ("._t3_runtime", ("T3Runtime",)),
        ("._t3_voice", ("T3Voice",)),
        ("._t3_watcher", ("T3FailureWatcher",)),
    )
    for name in names
}

__all__ = [
    "ENV_T3_SOCKET",
    "ENV_T3_THREAD_ID",
    "T3Bridge",
    "T3FailureWatcher",
    "T3Runtime",
    "T3Voice",
    "cli_entrypoint",
    "t3_reply_hint",
    "t3_system_prompt",
]

ENV_T3_THREAD_ID = "T3CODE_THREAD_ID"
ENV_T3_SOCKET = "AGENTKIT_CHAT_T3_SOCKET"
# Commands a caller may run without setting `T3CODE_THREAD_ID`.
_ANONYMOUS_COMMANDS = frozenset({"list", "read", "feed", "open-thread"})


def cli_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Run `agentkit chat t3`, routing by `T3CODE_THREAD_ID` over a `T3Bridge` socket."""
    parser = build_parser("agentkit chat t3")
    parser.add_argument(
        "--socket",
        help=f"Path to the T3Bridge Unix socket (defaults to {ENV_T3_SOCKET}).",
    )
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    feed = sub.add_parser(
        "feed",
        parents=[sub.choices["read"]],
        add_help=False,
        help="Print live chat messages and thread activity as JSON.",
    )
    feed.add_argument(
        "--role",
        choices=("all", "agent"),
        help="Filter messages before applying --limit (default: all).",
    )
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


if not _typing.TYPE_CHECKING:

    def __getattr__(name: str) -> _typing.Any:
        module_name = _EXPORTS.get(name)
        if module_name is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        value = getattr(_import_module(module_name, __package__), name)
        globals()[name] = value
        return value

    def __dir__() -> list[str]:
        return sorted({*globals(), *__all__})
