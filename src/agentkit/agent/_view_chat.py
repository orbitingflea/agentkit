"""Project direct messages and confirmed chat traffic from transcript events."""

from __future__ import annotations

import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import replace

from agentkit._markdown import literal_prefix
from agentkit.agent._view_types import SessionEvent

CHAT_COMMAND = "agentkit chat"
_ID = r"m-[0-9]+(?:-[0-9a-f]{6})?"
_INCOMING = re.compile(
    rf'^(?:\[thread [^\]\n]+\] )?\[({_ID})( -> {_ID}(?: ".*?")?| reply .*?)?\] ',
    re.MULTILINE,
)
# Saved transcripts may predate the current chat templates.
_OLD_THREADS = "Other open threads in this project:"
_THREAD_LISTS = (
    literal_prefix("chat/prompts#threads") + literal_prefix("chat/prompts#thread"),
    _OLD_THREADS + "\n- [",
)
_CURRENT_HEADERS = (
    literal_prefix(f"chat/prompts#{key}")
    for key in ("threads", "history", "reset", "system", "reply")
)
_PREAMBLES = (
    *filter(None, _CURRENT_HEADERS),
    _OLD_THREADS,
    f"You are communicating through {CHAT_COMMAND}.",
    f"This message came from a chat thread via {CHAT_COMMAND}.",
    "Messages already in this thread:",
    "[Session rebuilt after reset.",
)
READER_TEMPLATES = {"thread_lists": _THREAD_LISTS, "preambles": _PREAMBLES}
_COMMANDS = {
    "run_command": "CommandLine",
    "exec_command": "cmd",
    "bash": "command",
    "command_execution": "command",
    "shell_command": "command",
    "shell": "command",
    "local_shell_call": "command",
}
_LITERAL = re.compile(r"""(?:'[^']*'|"[^"$`\\]*"|[\w./,=@:+%-]+|[ \t])++""")
_DOCUMENT = re.compile(r"""<<[ \t]*(['"]?)(\w+)\1[ \t]*$""")
_RECEIPT = re.compile(
    r"(?:(?:Created At|Completed At|Duration|Chunk ID|Wall time|Original token count):[^\n]*\n)*"
    r"(?:(?:Command exited with code 0\.|Process exited with code 0|Exit code: 0)\s*)?"
    r"(?:Original token count:[^\n]*\n)?(?:(?:Command output|Output):\s*)?"
    rf"({_ID})"
)


def _message_key(mid: str, thread: str) -> str:
    return f"{thread}/{mid}" if thread and mid.count("-") == 1 else mid


def _incoming(event: SessionEvent) -> list[tuple[str, SessionEvent]] | None:
    prefix = re.match(r"^\[thread ([^\]\n]+)\] ", event.text)
    thread = prefix[1] if prefix else ""
    content = event.text[prefix.end() :] if prefix else event.text
    preamble = content.startswith(_PREAMBLES)
    if not preamble and not _INCOMING.match(event.text):
        return None
    messages: list[tuple[str, SessionEvent]] = []
    headers = list(_INCOMING.finditer(event.text))
    if not headers and not (prefix and content.startswith(_THREAD_LISTS)):
        return None
    for i, match in enumerate(headers):
        mid, reply = match.groups()
        stop = headers[i + 1].start() if i + 1 < len(headers) else len(event.text)
        body = event.text[match.end() : stop].rstrip("\n")
        if not preamble and re.search(r"\n(?!  |\n)", body):
            return None
        kind = "agent_message" if body.startswith("agent: ") else "user"
        body = body.removeprefix("agent: " if kind == "agent_message" else "user: ")
        text = f"[{CHAT_COMMAND} {mid}{reply or ''}] " + body.replace("\n  ", "\n")
        messages.append(
            (_message_key(mid, thread), replace(event, kind=kind, text=text))
        )
    return messages


def _literal_args(command: str) -> list[str]:
    command = command.strip()
    head, _, tail = command.partition("\n")
    doc = _DOCUMENT.search(head)
    literal = head[: doc.start()] if doc else command
    if not _LITERAL.fullmatch(literal):
        return []
    args = shlex.split(literal)
    if doc:
        body, delimiter, extra = tail.rpartition("\n" + doc[2])
        if not delimiter or extra or doc[2] in body.split("\n"):
            return []
        if not doc[1] and any(c in body for c in "$`\\"):
            return []
        if args and args[-1] == "-":
            args.pop()
        elif any(word.partition("=")[0] == "--file" for word in args):
            return []
        args.extend(["--", body])
    return args


def _command_args(command: object) -> list[str]:
    if isinstance(command, str):
        if CHAT_COMMAND not in command:
            return []
        args = _literal_args(command)
    elif isinstance(command, (list, tuple)) and all(
        isinstance(x, str) for x in command
    ):
        args = list(command)
    else:
        return []
    if (
        len(args) == 3
        and args[0].rsplit("/", 1)[-1] in ("bash", "sh", "zsh")
        and args[1] in ("-c", "-lc")
    ):
        return _literal_args(args[2])
    return args


def _sent(call: SessionEvent, result: SessionEvent) -> tuple[str, str] | None:
    tool = (call.tool_name or "").lower()
    key = (
        "command"
        if tool.endswith(("_bash", ".bash", "/bash", ":bash"))
        else _COMMANDS.get(tool)
    )
    if not key or not isinstance(call.args, Mapping):
        return None
    command = call.args.get(key)
    args = _command_args(command)
    if len(args) < 3 or [args[0].rsplit("/", 1)[-1], args[1]] != CHAT_COMMAND.split():
        return None
    if any(
        e.is_error
        or e.exit_code not in (None, 0)
        or (e.status or "").lower() not in ("", "completed", "done", "success")
        for e in (call, result)
    ):
        return None
    receipt = _RECEIPT.fullmatch((result.output or "").strip())
    if not receipt:
        return None
    words = iter(args[3:] if args[2] == "t3" else args[2:])
    action = next(words, "")
    if action == "--socket":
        next(words, None)
        action = next(words, "")
    elif action.startswith("--socket="):
        action = next(words, "")
    if action not in ("post", "edit"):
        return None
    positional = []
    thread = ""
    last = False
    for word in words:
        flag, sep, value = word.partition("=")
        if flag in ("--thread", "--channel", "--after", "--reply-to", "--file"):
            if not sep:
                value = next(words, "")
            if flag == "--thread":
                thread = value
            if flag == "--after" and value == receipt[1]:
                return None
        elif word == "--":
            positional.extend(words)
        elif word == "--last":
            last = True
        elif word != "--force-no-edit":
            if word.startswith("--"):
                return None
            positional.append(word)
    mid = receipt[1]
    if action == "edit" and not last and (not positional or positional.pop(0) != mid):
        return None
    if len(positional) != 1 or positional[0] == "-" or not positional[0].strip():
        return None
    return _message_key(mid, thread), f"[{CHAT_COMMAND} {mid}] {positional[0]}"


def project_messages(events: Sequence[SessionEvent]) -> tuple[SessionEvent, ...]:
    """Keep direct dialogue and fold chat edits into the first delivery."""
    out: list[SessionEvent] = []
    positions: dict[str, int] = {}
    pending: dict[str, SessionEvent] = {}
    for event in events:
        if event.kind == "user":
            incoming = None if event.from_voice else _incoming(event)
            if incoming is None:
                out.append(event)
                continue
            for mid, message in incoming:
                if mid not in positions:
                    positions[mid] = len(out)
                    out.append(message)
        elif event.kind in ("assistant", "agent_message"):
            out.append(event)
        elif event.kind in ("tool_call", "tool_result"):
            if event.kind == "tool_call":
                if event.output is None and event.call_id:
                    pending[event.call_id] = event
                    continue
                call = event
            else:
                call = pending.pop(event.call_id or "", None)
            if call is None or not (sent := _sent(call, event)):
                continue
            mid, text = sent
            if mid in positions:
                index = positions[mid]
                out[index] = replace(out[index], kind="assistant", text=text)
            else:
                positions[mid] = len(out)
                out.append(
                    SessionEvent(
                        "assistant",
                        text,
                        call.line,
                        event.ts or call.ts,
                        run_id=call.run_id,
                    )
                )
    return tuple(out)
