"""Prompt text the router and bridges send to agent sessions."""

from __future__ import annotations

import shlex
from collections.abc import Callable, Sequence
from pathlib import Path

from agentkit._markdown import render
from agentkit.chat._listing import format_messages, message_body
from agentkit.chat._subprocess import clip_text
from agentkit.chat._types import Message, Thread, ThreadLog

_SNIPPET_CHARS = 100
_REBUILD_HDR = render("chat/prompts#reset")
_CONFLICT_MAX_MSGS = 20
_CONFLICT_MAX_BYTES = 16 * 1024
_INPLACE_EDIT_RULE = " " + render("chat/prompts#edit")


def _sys_prompt(
    cli: str,
    intro: str,
    post: str,
    reset: str = "",
    tail: str = "",
    *,
    supports_edit: bool = True,
) -> str:
    edit_cmds = render("chat/prompts#edit_cmds", cli=cli) if supports_edit else ""
    return render(
        "chat/prompts#system",
        cli_intro=intro,
        post=post,
        cli=cli,
        edit_cmds=edit_cmds,
        edit=_INPLACE_EDIT_RULE if supports_edit else "",
        reset=reset,
        tail=tail,
    )


DEFAULT_SYSTEM_PROMPT = _sys_prompt(
    "agentkit chat", "use", "agentkit chat post --after <msg_id|none> - <<'MSG'"
)


def _t3_cli(socket_path: str | Path) -> str:
    return f"agentkit chat t3 --socket {shlex.quote(str(Path(socket_path).absolute()))}"


def t3_system_prompt(
    socket_path: str | Path,
    *,
    supports_reply: bool = False,
    supports_files: bool = False,
    supports_open_thread: bool = False,
    supports_edit: bool = True,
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
        " " + render("chat/prompts#open_thread", cli=cli, file=farg)
        if supports_open_thread
        else ""
    )
    intro = render("chat/prompts#intro", cli=cli)
    return _sys_prompt(
        cli,
        intro,
        " ".join(post),
        " (including after a session reset)",
        tail,
        supports_edit=supports_edit,
    )


def t3_reply_hint(socket_path: str | Path, *, supports_edit: bool = True) -> str:
    cli = _t3_cli(socket_path)
    edit_alt = render("chat/prompts#edit_alt", cli=cli) if supports_edit else ""
    return render(
        "chat/prompts#reply",
        cli=cli,
        edit_alt=edit_alt,
        edit=_INPLACE_EDIT_RULE if supports_edit else "",
    )


def discord_system_prompt(socket_path: str | Path) -> str:
    base = t3_system_prompt(
        socket_path, supports_reply=True, supports_files=True, supports_open_thread=True
    )
    return render("chat/prompts#discord", base=base)


def discord_voice_system_prompt(socket_path: str | Path) -> str:
    base = t3_system_prompt(socket_path, supports_reply=True, supports_files=True)
    return render("chat/prompts#discord_voice", base=base)


def zulip_system_prompt(socket_path: str | Path) -> str:
    cli = _t3_cli(socket_path)
    base = t3_system_prompt(
        socket_path,
        supports_reply=True,
        supports_files=True,
        supports_open_thread=True,
    )
    return render("chat/prompts#zulip", base=base, cli=cli)


def wecom_system_prompt(socket_path: str | Path) -> str:
    base = t3_system_prompt(
        socket_path,
        supports_reply=False,
        supports_files=True,
        supports_open_thread=False,
        supports_edit=False,
    )
    return render("chat/prompts#wecom", base=base)


def meeting_system_prompt(socket_path: str | Path) -> str:
    base = t3_system_prompt(
        socket_path,
        supports_reply=False,
        supports_files=False,
        supports_open_thread=False,
        supports_edit=False,
    )
    return render("chat/prompts#meeting", base=base)


def meeting_reply_hint(socket_path: str | Path) -> str:
    reply = t3_reply_hint(socket_path, supports_edit=False)
    return render("chat/prompts#meeting_reply", reply=reply)


def meeting_call_prompt(socket_path: str | Path) -> str:
    """Tell the agents of a meeting to answer with T3 Code's voice_speak tool."""
    return render("chat/prompts#call", cli=_t3_cli(socket_path), extra="")


def discord_voice_call_prompt(socket_path: str | Path) -> str:
    cli = _t3_cli(socket_path)
    extra = " " + render("chat/prompts#call_discord", cli=cli)
    return render("chat/prompts#call", cli=cli, extra=extra)


def snippet(text: str) -> str:
    return clip_text(" ".join(text.split()), _SNIPPET_CHARS)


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
        render(
            "chat/prompts#thread",
            key=t.key,
            title="" if t.title == t.key else " " + t.title,
        )
        for t in other_open
    ]
    return render("chat/prompts#threads", rows="\n".join(rows))


def format_user_message(tag: str, msg: Message) -> str:
    return f"[{tag}] {message_body(msg)}"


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
            parts.append(format_user_message(format_reply_tag(item, ref), item))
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
            parts.append(render("chat/prompts#recent", text=clean))
        return "\n\n".join((*parts, f"[thread {tid}] {body}" if multi else body))
    if eager is not None or fresh:
        parts = [format_other_open(other)] if other else []
        if fresh and earlier:
            parts.append(
                render("chat/prompts#history", messages=format_messages(earlier))
            )
        text = "\n\n".join((*parts, body))
    else:
        text = format_delta(other, batch, log)
    return f"[thread {tid}] {text}" if multi else text


def format_missing_after_error(thread_id: str | None = None) -> str:
    cmd = f"read --thread {thread_id}" if thread_id is not None else "read"
    return render("chat/prompts#missing", command=cmd)


def format_post_conflict(
    unread: Sequence[Message], *, thread_id: str | None = None
) -> str:
    flag = f" --thread {thread_id}" if thread_id is not None else ""
    cmd = f"read --thread {thread_id}" if thread_id is not None else "read"
    n = len(unread)
    noun, pron = ("message", "it") if n == 1 else ("messages", "them")
    stale = render("chat/prompts#stale")
    tail = render("chat/prompts#compose", pronoun=pron)
    if n <= _CONFLICT_MAX_MSGS:
        msg = render(
            "chat/prompts#inline",
            count=n,
            noun=noun,
            stale=stale,
            messages=format_messages(unread),
            tail=tail,
            flag=flag,
            latest=unread[-1].id,
        )
        if len(msg.encode("utf-8")) <= _CONFLICT_MAX_BYTES:
            return msg
    return render(
        "chat/prompts#oversize",
        count=n,
        noun=noun,
        stale=stale,
        command=cmd,
        tail=tail,
        flag=flag,
    )
