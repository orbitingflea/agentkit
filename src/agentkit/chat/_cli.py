"""Platform-neutral agent CLI for reading and writing agentkit chat threads."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from collections.abc import Sequence
from typing import Any

from agentkit.chat._constants import (
    DEFAULT_LIST_LIMIT,
    ENV_SOCKET,
    ENV_TOKEN,
    MAX_LIST_LIMIT,
)

_FRONTENDS = {
    "t3": "t3code",
    "discord": "discord",
    "discord-voice": "discord_voice",
    "web": "web",
    "zulip": "zulip",
    "wecom": "wecom",
    "meeting": "meeting",
    "zoom-web": "zoom_web",
}
_QUOTE_TAG = "__AGENTKIT_CHAT_QUOTE__"
_STDIN_TAG = "__AGENTKIT_CHAT_STDIN__"
_CH_TH = "Channel ID that holds the thread, when the ID or key is in several channels."
_CH_OPT = "Channel ID that holds --thread, when the ID or key is in several channels."
_LIST_F = ("channel", "all", "status", "limit", "search", "since", "until")
_TGT_ARGS = frozenset({"post", "edit", "delete", "thread-id", "update-thread"})
_POS: dict[str, Any] = {"nargs": "?", "default": None}
_FLAG: dict[str, Any] = {"action": "store_true"}
_FKW: dict[str, Any] = {
    "dest": "files",
    "action": "append",
    "default": [],
    "metavar": "PATH",
}
_EPILOGS = {
    "post": "post --after <msg_id|none> - <<'MSG'",
    "edit": "edit <msg_id|--last> - <<'MSG'",
    "open-thread": "open-thread --title <title> - <<'MSG'",
}
_CMD_HELP = {
    "post": "Send a message to the current thread.",
    "edit": "Edit a previously sent message (or your latest message with --last).",
    "delete": "Delete a previously sent message.",
    "list": "List threads in this channel or in all channels.",
    "read": "Read messages from a thread in any channel.",
    "thread-id": "Print this thread's agentkit chat thread ID.",
    "update-thread": "Update thread status or follow mode.",
    "subscribe": "Wake this session on new messages in a thread.",
    "unsubscribe": "Stop waking this session for a thread.",
    "open-thread": "Open a new thread in this channel or another channel.",
}
_KW: dict[str, dict[str, Any]] = {
    "text": _POS,
    "--force-no-edit": _FLAG,
    "--last": _FLAG,
    "--all": _FLAG,
    "--subscribe": _FLAG,
    "--after": {"metavar": "MSG_ID"},
    "--search": {"metavar": "WORDS"},
    "--since": {"metavar": "WHEN"},
    "--until": {"metavar": "WHEN"},
    "--limit": {"type": int},
    "--title": {"required": True},
    "--follow": {"choices": ("on", "off")},
}
_ARGS: dict[str, dict[str, str]] = {
    "post": {
        "text": f"Message text, or '-' to read stdin {_STDIN_TAG}",
        "--after": "Latest message ID read in this thread (e.g. m-1-a1b2c3), or 'none' if no other messages exist.",
        "--reply-to": "Reply to an existing message ID (e.g. m-1-a1b2c3).",
        "--force-no-edit": "Bypass the duplicate-repost guard when a separate message is needed.",
    },
    "edit": {
        "--last": "Edit your latest message in this thread without passing a message ID.",
        "msg_id": "Thread message ID (e.g. m-1-a1b2c3), omitted when using --last.",
        "text": f"Replacement text, or '-' to read stdin {_STDIN_TAG}",
    },
    "delete": {"msg_id": "Thread message ID (e.g. m-1-a1b2c3)."},
    "list": {
        "--channel": "List only this channel ID (defaults to current channel when bound, or all channels).",
        "--all": "List threads in all channels.",
        "--status": "Thread status to list (default: open).",
        "--search": "Match threads containing all words (case-insensitive) in title, ID, or key.",
        "--since": "Only threads active since WHEN (e.g. 30m, 6h, 2d, 1w, 2026-12-06, 2026-12-06T14:00Z).",
        "--until": "Only threads active up to WHEN (same formats as --since).",
        "--limit": f"List at most N most recently active threads (default: {DEFAULT_LIST_LIMIT}, max: {MAX_LIST_LIMIT}).",
    },
    "read": {
        "--thread": "Thread ID or key (defaults to the current thread).",
        "--channel": _CH_OPT,
        "--limit": "Return only the last N messages (>= 1).",
    },
    "thread-id": {},
    "update-thread": {
        "--status": "Thread status.",
        "--follow": "Follow non-mention updates in this thread (on or off).",
    },
    "subscribe": {"thread": "Thread ID or key.", "--channel": _CH_TH},
    "unsubscribe": {
        "thread": "Thread ID or key (defaults to the only subscribed thread).",
        "--channel": _CH_TH,
    },
    "open-thread": {
        "text": f"Opening message text, or '-' to read stdin {_STDIN_TAG}",
        "--title": "Title for the new thread.",
        "--prompt": "Initial instruction to start the new session immediately, or '-' to read stdin.",
        "--channel": "Channel ID for the new thread (defaults to the current channel).",
        "--subscribe": "Wake this session on new messages in the new thread.",
    },
}


class _HelpParser(argparse.ArgumentParser):
    """Defer Markdown help rendering until help text is actually formatted."""

    def format_help(self) -> str:
        need_quote = bool(self.epilog and _QUOTE_TAG in self.epilog)
        need_stdin = any(
            isinstance(a.help, str) and _STDIN_TAG in a.help for a in self._actions
        )
        if need_quote or need_stdin:
            from agentkit._markdown import render

            if need_quote and self.epilog is not None:
                self.epilog = self.epilog.replace(_QUOTE_TAG, render("chat/cli#quote"))
            if need_stdin:
                stdin_note = render("chat/cli#stdin")
                for action in self._actions:
                    if isinstance(action.help, str) and _STDIN_TAG in action.help:
                        action.help = action.help.replace(_STDIN_TAG, stdin_note)
        return super().format_help()


class _SubParser(_HelpParser):
    """Allow options between `msg_id` and `text` on `edit` across Python versions."""

    def parse_known_args(
        self, args: Any = None, namespace: Any = None
    ) -> tuple[Any, list[str]]:
        ns, ex = super().parse_known_args(args, namespace)
        if (
            getattr(ns, "msg_id", None) is not None
            and getattr(ns, "text", False) is None
            and ex
        ):
            if ex[0] == "--" and len(ex) > 1:
                ns.text, ex = ex[1], ex[2:]
            elif ex[0] == "-" or not ex[0].startswith("-"):
                ns.text, ex = ex[0], ex[1:]
        return ns, ex


def build_parser(prog: str = "agentkit chat") -> argparse.ArgumentParser:
    def ep(u: str) -> str:
        return f"Default example: {prog} {u}. {_QUOTE_TAG}"

    description = "Platform-neutral agent CLI for agentkit chat threads."
    if prog == "agentkit chat":
        description += f" Bridges: {', '.join(_FRONTENDS)}. Run {prog} <bridge> --help."
    parser = _HelpParser(
        prog=prog,
        description=description,
        epilog=ep(_EPILOGS["post"]),
    )
    sub = parser.add_subparsers(dest="cmd", required=True, parser_class=_SubParser)
    for name, h in _CMD_HELP.items():
        ex = _EPILOGS.get(name)
        p = sub.add_parser(name, help=h, epilog=ep(ex) if ex else None)
        for flag, ah in _ARGS[name].items():
            kw: dict[str, Any]
            if flag == "--status":
                kw = (
                    {"choices": ("open", "done", "all"), "default": "open"}
                    if name == "list"
                    else {"choices": ("open", "done")}
                )
            elif (name, flag) in (("edit", "msg_id"), ("unsubscribe", "thread")):
                kw = _POS
            else:
                kw = _KW.get(flag, {})
            p.add_argument(flag, help=ah, **kw)
        if name in ("post", "open-thread"):
            p.add_argument("--file", help="Attach a local file (repeatable).", **_FKW)
        if name in _TGT_ARGS:
            p.add_argument(
                "--thread",
                help="Thread ID or key (defaults to the only subscribed thread).",
            )
            p.add_argument("--channel", help=_CH_OPT)
    return parser


def _check_args(a: argparse.Namespace) -> str:
    if getattr(a, "limit", None) is not None and a.limit < 1:
        return "--limit must be >= 1"
    if a.cmd == "list":
        from agentkit.chat._listing import parse_list_query

        try:
            parse_list_query(_fields(a, *_LIST_F))
        except ValueError as exc:
            return str(exc)
    elif getattr(a, "channel", None) is not None and getattr(a, "thread", "") is None:
        return "--channel needs --thread"
    if a.cmd == "post" and a.text is None and not a.files:
        return "pass message text or --file"
    if a.cmd == "update-thread" and a.status is None and a.follow is None:
        return "pass --status or --follow"
    if a.cmd == "open-thread":
        if a.subscribe and a.prompt is not None:
            return "--subscribe cannot be combined with --prompt"
        if a.text == "-" and a.prompt == "-":
            return "text and --prompt cannot both read stdin"
        if a.text is None and not a.files and a.prompt is None:
            return "pass message text, --file, or --prompt"
    if a.cmd == "edit":
        if a.last:
            return (
                "--last cannot be combined with msg_id"
                if a.text is not None
                else ("pass replacement text or '-'" if a.msg_id is None else "")
            )
        if a.msg_id is None or a.text is None:
            return "pass <msg_id> <text> or --last <text>"
    return ""


def entrypoint(argv: Sequence[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and (module := _FRONTENDS.get(argv[0])):
        frontend = importlib.import_module(f"agentkit.chat.{module}")
        return frontend.cli_entrypoint(argv[1:])
    args = build_parser().parse_args(argv)
    sock, tok = os.environ.get(ENV_SOCKET, ""), os.environ.get(ENV_TOKEN, "")
    if not sock or not tok:
        print(
            f"agentkit chat: {ENV_SOCKET} and {ENV_TOKEN} must be set", file=sys.stderr
        )
        return 2
    return run_cli(args, socket_path=sock, token=tok)


def _txt(raw: str) -> str:
    return sys.stdin.read() if raw == "-" else raw


def _build_payload(a: argparse.Namespace) -> dict[str, Any]:
    c = a.cmd
    pay: dict[str, Any] = (
        _fields(a, "thread", "channel")
        if c in _TGT_ARGS or c in ("subscribe", "unsubscribe")
        else {}
    )
    if c == "post":
        pay.update(
            _fields(a, "after", "reply_to", "force_no_edit"),
            text="" if a.text is None else _txt(a.text),
        )
    elif c == "open-thread":
        pay.update(
            _fields(a, "channel", "subscribe"),
            title=a.title,
            text="" if a.text is None else _txt(a.text),
        )
        if a.prompt is not None:
            pay["prompt"] = _txt(a.prompt)
    elif c == "edit":
        pay.update(
            {"last": True, "text": _txt(a.msg_id)}
            if a.last
            else {"msg_id": a.msg_id, "text": _txt(a.text)}
        )
    elif c == "list":
        pay.update(_fields(a, *_LIST_F))
    elif c in ("read", "feed"):
        pay.update(_fields(a, "thread", "channel", "limit"))
        if c == "feed" and a.role is not None:
            pay["role"] = a.role
    elif c == "delete":
        pay["msg_id"] = a.msg_id
    elif c == "update-thread":
        if a.status is not None:
            pay["status"] = a.status
        if a.follow is not None:
            pay["follow"] = a.follow == "on"
    return pay


def run_cli(
    args: argparse.Namespace,
    *,
    socket_path: str,
    token: str,
    prog: str = "agentkit chat",
) -> int:
    if err := _check_args(args):
        print(f"{prog} {args.cmd}: {err}", file=sys.stderr)
        return 2
    from agentkit.chat._rpc import IPCError, send_command

    fds: list[int] = []
    try:
        pay = _build_payload(args)
        if getattr(args, "files", None):
            from agentkit.chat._attachments import open_regular_file_fd

            names: list[str] = []
            for path in args.files:
                name, fd = open_regular_file_fd(path)
                names.append(name)
                fds.append(fd)
            pay["files"] = names
        res = send_command(socket_path, token, args.cmd, pay, fds=fds)
    except (TypeError, ValueError, IPCError) as exc:
        print(f"{prog}: {exc}", file=sys.stderr)
        return 1
    finally:
        if fds:
            from agentkit.chat._attachments import close_fds

            close_fds(fds)
    c = args.cmd
    if c == "feed":
        import json

        print(json.dumps(res, ensure_ascii=False))
    elif c in ("list", "read"):
        if res["text"]:
            print(res["text"])
        for note in res.get("notes", ()) if c == "list" else ():
            print(note, file=sys.stderr)
    elif c == "open-thread":
        print(res["key"])
    elif c in ("thread-id", "subscribe"):
        print(res["thread_id"])
    elif c in ("post", "edit") and "msg_id" in res:
        print(res["msg_id"])
    return 0


def _fields(args: argparse.Namespace, *names: str) -> dict[str, Any]:
    return {n: v for n in names if (v := getattr(args, n)) not in (None, False)}
