"""Prompt text the router and bridges send to agent sessions."""

from __future__ import annotations

import shlex
from collections.abc import Callable, Sequence
from pathlib import Path

from agentkit.chat._listing import format_messages, indent_lines
from agentkit.chat._types import Message, Thread, ThreadLog

_SNIPPET_CHARS = 100
_REBUILD_HDR = "[Session rebuilt after reset. Use `agentkit chat read` to inspect earlier messages if needed.]"
_CONFLICT_MAX_MSGS = 20
_CONFLICT_MAX_BYTES = 16 * 1024
_INPLACE_EDIT_RULE = " After the user's latest message, keep one consistent, current view: put corrections, additions, and status updates into a message you already posted with `edit --last` or `edit <msg_id>`, not into a new post. Fix older messages in place too."


def _sys_prompt(
    cli: str, intro: str, post: str, reset: str = "", tail: str = ""
) -> str:
    return f"You are communicating through agentkit-chat. Your raw output stays private; {intro} `{post}` (pass the latest `[msg_id]` you read in this thread, or `none` if no other messages exist), `{cli} edit <msg_id|--last> - <<'MSG'`, and `{cli} delete <msg_id>` to talk to humans (avoid double-quoted shell arguments containing backticks or `$()`).{_INPLACE_EDIT_RULE} Use `{cli} list [--all] [--channel <id>]` to list threads in this channel (or in all channels), `{cli} read [--thread <id_or_key>] [--limit <N>]` to read this thread{reset} or any listed thread, `{cli} thread-id` to print this thread's agentkit chat thread ID, and `{cli} update-thread --status open|done` to update this thread's status.{tail}"


DEFAULT_SYSTEM_PROMPT = _sys_prompt(
    "agentkit-chat", "use", "agentkit chat post --after <msg_id|none> - <<'MSG'"
)


def _t3_cli(socket_path: str | Path) -> str:
    return f"agentkit-chat-t3 --socket {shlex.quote(str(Path(socket_path).absolute()))}"


def t3_system_prompt(
    socket_path: str | Path,
    *,
    supports_reply: bool = False,
    supports_files: bool = False,
    supports_open_thread: bool = False,
) -> str:
    cli = _t3_cli(socket_path)
    post = [f"{cli} post --after <msg_id|none>"]
    if supports_reply:
        post.append("[--reply-to <msg_id>]")
    if supports_files:
        post.append("[--file <path>]")
    post.append("[- <<'MSG']" if supports_files else "- <<'MSG'")
    farg = " [--file <path>]" if supports_files else ""
    tail = (
        f" Use `{cli} open-thread --title <title> [--prompt <instruction>]{farg} [- <<'MSG']` to open a sibling thread in this project (prints the new thread key; starts a new session on the first human reply, or immediately with `--prompt`)."
        if supports_open_thread
        else ""
    )
    intro = f"always use `{cli} ...` (never plain `agentkit-chat`). Use"
    return _sys_prompt(
        cli, intro, " ".join(post), " (including after a session reset)", tail
    )


def t3_reply_hint(socket_path: str | Path) -> str:
    cli = _t3_cli(socket_path)
    return f"This message came from a chat thread via agentkit-chat. Your raw output stays private; reply with `{cli} post --after <msg_id|none> - <<'MSG'` using the latest `[msg_id]` you read, or update an existing message in place with `{cli} edit <msg_id|--last> - <<'MSG'`.{_INPLACE_EDIT_RULE} (Avoid double-quoted shell arguments containing backticks or `$()`; run `{cli} --help` for options.)"


def discord_system_prompt(socket_path: str | Path) -> str:
    base = t3_system_prompt(
        socket_path, supports_reply=True, supports_files=True, supports_open_thread=True
    )
    return f"{base}\n\nIn Discord, mention a user with `<@user_id>` from their message header (for example `<@123>`) and link a thread with `<#thread_key>`. `open-thread` works in text and announcement channels only."


def zulip_system_prompt(socket_path: str | Path) -> str:
    cli = _t3_cli(socket_path)
    base = t3_system_prompt(
        socket_path,
        supports_reply=True,
        supports_files=True,
        supports_open_thread=True,
    )
    return (
        f"{base}\n\n"
        "In Zulip, topics are shared with multiple people. "
        "Each message starts with the speaker's mention token, such as `[@**Full Name|123**]`; "
        "copy `@**Full Name|123**` to notify them, or `@_**Full Name|123**` for a silent mention. "
        "Wildcard and group mentions are silenced. "
        "If people are talking to each other or only referring to you in the third person, "
        "stay silent and do not call `post`. "
        f"To mute non-mention wakes in a named topic while still logging context, run `{cli} update-thread --follow off` "
        f"(or `{cli} update-thread --follow on` to resume; a direct `@mention` or quote-reply automatically re-enables follow). "
        "Do not use `unsubscribe` or `update-thread --status done` to mute a topic. "
        f"Read-only Zulip channels appear with `(read-only)` in `{cli} list --all`; "
        f"inspect them with `{cli} list --channel <id>` and `{cli} read --channel <id> --thread <topic>`, and never post or open threads there."
    )


def snippet(text: str) -> str:
    flat = " ".join(text.split())
    if len(flat) <= _SNIPPET_CHARS:
        return flat
    return flat[: _SNIPPET_CHARS - 3].rstrip() + "..."


_snippet = snippet


def format_reply_tag(msg: Message, ref: Message | None, *, fallback: str = "") -> str:
    if ref is not None:
        parts = ([ref.text] if ref.text.strip() else []) + [
            f"[attachment] {n}" for n in ref.files
        ]
        return f'{msg.id} -> {ref.id} "{snippet(" ".join(parts))}"'
    if msg.reply_to:
        return f"{msg.id} -> {msg.reply_to}"
    hint = msg.reply_hint if msg.reply_hint is not None else fallback
    return f"{msg.id} reply {c}" if (c := " ".join(hint.split())) else msg.id


def format_other_open(other_open: Sequence[Thread]) -> str:
    if not other_open:
        return ""
    rows = [
        f"- [{t.key}]" if t.title == t.key else f"- [{t.key}] {t.title}"
        for t in other_open
    ]
    return "\n".join(["Other open threads in this project:", *rows])


def format_user_message(tag: str, text: str) -> str:
    return f"[{tag}] {indent_lines(text)}"


def format_delta(
    other_open: Sequence[Thread], unread: Sequence[Message], log: ThreadLog
) -> str:
    live = {e.message.id: e.message for e in log.entries if not e.deleted}
    parts, plain = [format_other_open(other_open)], []
    for item in unread:
        if item.role == "user":
            if plain:
                parts.append(format_messages(plain))
                plain.clear()
            ref = live.get(item.reply_to) if item.reply_to else None
            parts.append(format_user_message(format_reply_tag(item, ref), item.text))
        else:
            plain.append(item)
    if plain:
        parts.append(format_messages(plain))
    return "\n\n".join(p for p in parts if p)


def format_turn_prompt(
    tid: str,
    log: ThreadLog,
    batch: Sequence[Message],
    earlier: Sequence[Message],
    load_other_open: Callable[[], Sequence[Thread]],
    *,
    fresh: bool,
    multi: bool,
    eager: str | None = None,
    rebuilt: bool = False,
) -> str:
    uid = None
    for e in log.entries:
        if not e.deleted and e.message.role == "user":
            uid = e.message.id
            break
    need = not rebuilt and (
        eager is not None or (uid is not None and any(m.id == uid for m in batch))
    )
    other = load_other_open() if need else ()
    delta = format_delta([], batch, log) if batch else ""
    body = (f"{eager}\n\n{delta}" if delta else eager) if eager is not None else delta
    if rebuilt:
        parts = [_REBUILD_HDR]
        if clean := format_messages(earlier).strip():
            parts.append(f"Recent messages:\n{clean}")
        return "\n\n".join((*parts, f"[thread {tid}] {body}" if multi else body))
    if eager is not None or fresh:
        parts = [format_other_open(other)] if other else []
        if fresh and earlier:
            parts.append(
                f"Messages already in this thread:\n{format_messages(earlier)}"
            )
        text = "\n\n".join((*parts, body))
    else:
        text = format_delta(other, batch, log)
    return f"[thread {tid}] {text}" if multi else text


def format_missing_after_error(thread_id: str | None = None) -> str:
    cmd = f"read --thread {thread_id}" if thread_id is not None else "read"
    return f"post requires --after <msg_id> (the latest message ID you have read in this thread, or --after none if no other messages exist; run '{cmd}' if needed)"


def format_post_conflict(
    unread: Sequence[Message], *, thread_id: str | None = None
) -> str:
    flag = f" --thread {thread_id}" if thread_id is not None else ""
    cmd = f"read --thread {thread_id}" if thread_id is not None else "read"
    n = len(unread)
    noun, pron = ("message", "it") if n == 1 else ("messages", "them")
    stale = "your draft is now stale and must NOT be re-sent unchanged."
    tail = (
        f"compose a fresh reply addressing {pron}, or skip posting if no longer needed."
    )
    if n <= _CONFLICT_MAX_MSGS:
        msg = f"post rejected: {n} newer {noun} arrived; {stale}\n{format_messages(unread)}\nRead the new {noun} above and {tail} Pass{flag} --after {unread[-1].id} when posting."
        if len(msg.encode("utf-8")) <= _CONFLICT_MAX_BYTES:
            return msg
    return f"post rejected: {n} unread {noun} arrived (too large to inline); {stale} Run '{cmd}' to read the new {noun}, then {tail} Pass{flag} --after <latest_msg_id> when posting."
