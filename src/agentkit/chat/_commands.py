"""Local and external agent CLI command dispatch and `--after` policy."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any, TypedDict, Unpack

from agentkit.chat import _external as E
from agentkit.chat import _listing as L
from agentkit.chat import _session as S
from agentkit.chat._core_outbox import check_opts
from agentkit.chat._leak_guard import check_outbound_text
from agentkit.chat._validate import check_str, opt_bool, opt_str

if TYPE_CHECKING:
    from agentkit.chat._router import Router
    from agentkit.chat._types import Thread

logger = logging.getLogger(__name__)
_WRITE_CMDS = frozenset({"post", "edit", "delete", "update-thread", "thread-id"})


class DispatchOpts(TypedDict, total=False):
    resolve_channel: S.ChannelResolver | None
    resolve_open_project: S.ProjectResolver | None
    validate_session: S.SessionValidator | None


def _open_vals(a: dict[str, Any]) -> tuple[str, str, Any, str, bool]:
    t, txt = check_str(a.get("title"), "title"), check_str(a.get("text", ""), "text")
    pr = check_str(a.get("prompt", ""), "prompt")
    return (
        t,
        txt,
        a.get("files", ()),
        pr,
        opt_bool(a, "subscribe") or opt_bool(a, "bind"),
    )


def dispatch(
    router: Router,
    session_id: str | None,
    cmd: str,
    args: dict[str, Any],
    **opts: Unpack[DispatchOpts],
) -> dict[str, Any]:
    """Run one agent CLI command; see `Router.dispatch_command`."""
    check_opts(opts, DispatchOpts, "dispatch")
    sid = "" if session_id is None else check_str(session_id, "session_id")
    res_ch, val_sid = opts.get("resolve_channel"), opts.get("validate_session")
    if cmd == "list":
        return _handle_list(router, sid, args, res_ch)
    if router.externals and (ext := _dispatch_external(router, sid, cmd, args)):
        return ext
    if cmd == "open-thread":
        v = _open_vals(args)
        ch, res_open = opt_str(args, "channel"), opts.get("resolve_open_project")
        t = S.open_for(router, sid, *v[:4], ch, v[4], res_open, val_sid)
        return {"thread_id": t.id, "key": t.key}
    return _run(router, sid, cmd, args, res_ch, val_sid)


def _handle_list(
    router: Router, sid: str, args: dict[str, Any], resolve_ch: S.ChannelResolver | None
) -> dict[str, Any]:
    q = L.parse_list_query(args)
    if q.channel is not None:
        if router.externals and (be := router.match_external(q.channel)):
            return E.list_external_channel(be, q.channel, q)
        res = q.channel
        try:
            if resolve_ch is not None:
                res = resolve_ch(q.channel)
            chans, rows = router.core.list_thread_rows(channel=res, status=q.status)
        except ValueError as exc:
            unk = str(exc).startswith("Unknown channel:")
            if unk or resolve_ch is not None:
                avail = E.collect_available_channels(
                    router.core.list_channels(), router.externals
                )
                bad = (res or q.channel) if unk else q.channel
                raise ValueError(L.unknown_channel_error(bad, avail)) from None
            raise
        return L.render_list(chans, rows, replace(q, channel=res))
    own = None if q.all_channels else S.sole_channel(router, sid)
    chans, rows = router.core.list_thread_rows(channel=own, status=q.status)
    if own is not None:
        return L.render_list(chans, rows, replace(q, channel=own))
    if router.externals:
        return E.list_with_externals_rows(chans, rows, router.externals, q)
    return L.render_list(chans, rows, q)


def _dispatch_external(
    router: Router, sid: str, cmd: str, args: dict[str, Any]
) -> dict[str, Any] | None:
    if cmd == "read":
        ref, ch, limit = L.read_args(args)
        if ch is not None:
            be = router.match_external(ch)
            return (
                {"text": be.read_thread(ref, ch, limit=limit)} if be and ref else None
            )
        if ref is None:
            return None
        try:
            pref = S.sole_channel(router, sid)
            txt = router.core.read_thread(ref, preferred_channel=pref, limit=limit)
            return {"text": txt}
        except ValueError as exc:
            if not str(exc).startswith("Unknown thread:"):
                raise
            for be in router.externals:
                try:
                    return {"text": be.read_thread(ref, None, limit=limit)}
                except E.ExternalNotFoundError:
                    continue
                except Exception:
                    msg = "External backend %r failed during read fallback"
                    logger.warning(msg, be.prefix, exc_info=True)
            raise
    ch = opt_str(args, "channel")
    if ch is None or (be := router.match_external(ch)) is None:
        return None
    if cmd == "open-thread":
        v, rid = _open_vals(args), opt_str(args, "request_id")
        t = E.open_external(router._enter_action, be, ch, *v, rid)
        return {"thread_id": t.id, "key": t.key}
    if cmd != "post":
        raise ValueError(f"{cmd} is not supported for external channel {ch!r}")
    if (ref := opt_str(args, "thread")) is None:
        raise ValueError("--channel needs --thread")
    if args.get("files", ()):
        raise ValueError("--file is not supported for external channels")
    if opt_str(args, "reply_to"):
        raise ValueError("--reply-to is not supported for external channels")
    if opt_str(args, "after") is not None:
        raise ValueError("--after is not supported for external threads")
    text = check_str(args.get("text"), "text")
    check_outbound_text(text, field="text")
    if (author := opt_str(args, "author")) is not None:
        check_outbound_text(author, field="author")
    rid = opt_str(args, "request_id")
    return {"msg_id": be.post(ref, ch, text=text, author=author, request_id=rid)}


def _run(
    router: Router,
    sid: str,
    cmd: str,
    args: dict[str, Any],
    res_ch: S.ChannelResolver | None,
    val_sid: S.SessionValidator | None,
) -> dict[str, Any]:
    core = router.core
    ch_of = lambda v: v if v is None or res_ch is None else res_ch(v)
    if cmd == "read":
        ref, ch, limit = L.read_args(args)
        if ref is not None:
            pref = S.sole_channel(router, sid)
            txt = core.read_thread(
                ref, channel=ch_of(ch), preferred_channel=pref, limit=limit
            )
            return {"text": txt}
        p, thread = _target(router, sid, cmd, None, None)
        msgs = core.thread_log(p, thread.id).live
        return {"text": L.format_messages(msgs[-limit:] if limit is not None else msgs)}
    if cmd == "feed":
        ref, ch, limit = L.read_args(args)
        role = args.get("role", "all")
        if role not in ("all", "agent"):
            raise ValueError("role must be 'all' or 'agent'")
        p, thread = _target(router, sid, cmd, ref, ch_of(ch))
        busy = router.thread_busy(thread.id)
        thread, log = core.thread_snapshot(p, thread.id)
        msgs = log.live
        if role == "agent":
            msgs = [m for m in msgs if m.role == "agent"]
        if limit is not None:
            msgs = msgs[-limit:]
        return {
            "thread_id": thread.id,
            "title": thread.title,
            "status": thread.status,
            "busy": busy,
            "messages": [
                {"id": m.id, "role": m.role, "text": m.text, "ts": m.ts} for m in msgs
            ],
        }
    if cmd == "subscribe":
        ref, ch = check_str(args.get("thread"), "thread"), ch_of(
            opt_str(args, "channel")
        )
        if not sid:
            raise ValueError("subscribe needs a session ID")
        if val_sid is not None:
            val_sid(sid)
        _, t, _ = router.subscribe(sid, ref, channel=ch)
        return {"thread_id": t.id, "key": t.key}
    ref, ch = opt_str(args, "thread"), opt_str(args, "channel")
    if ch is not None and ref is None:
        raise ValueError("--channel needs --thread")
    ch = ch_of(ch)
    if cmd == "unsubscribe":
        if not sid:
            raise ValueError("unsubscribe needs a session ID")
        return {"unsubscribed": router.unsubscribe(sid, ref, channel=ch)}
    if cmd not in _WRITE_CMDS:
        raise ValueError(f"Unknown CLI command: {cmd!r}")
    p, thread = _target(router, sid, cmd, ref, ch)
    tid = thread.id
    if cmd == "post":
        files = args.get("files", ())
        text = check_str(args.get("text", "" if files else None), "text")
        after, rep, fne = (
            opt_str(args, "after"),
            args.get("reply_to"),
            opt_bool(args, "force_no_edit"),
        )
        mid = router.post_for(
            p, tid, sid, text, after=after, reply_to=rep, files=files, force_no_edit=fne
        )
        return {"msg_id": mid}
    if cmd == "edit":
        text = check_str(args.get("text"), "text")
        if opt_bool(args, "last"):
            if opt_str(args, "msg_id") is not None:
                raise ValueError("--last cannot be combined with msg_id")
            aid, sole = router._author_scope(sid, tid)
            return {
                "msg_id": core.edit_last_by_id(
                    p, tid, text, author_id=aid, fallback_any_agent=sole
                )
            }
        mid = check_str(args.get("msg_id"), "msg_id")
        core.edit_by_id(p, tid, mid, text)
        return {"msg_id": mid}
    if cmd == "delete":
        core.delete_by_id(p, tid, check_str(args.get("msg_id"), "msg_id"))
        return {}
    if cmd == "update-thread":
        core.update_thread_by_id(
            p, tid, status=args.get("status"), follow=args.get("follow")
        )
        return {}
    return {"thread_id": tid}


def _target(
    router: Router, sid: str, cmd: str, ref: str | None, ch: str | None
) -> tuple[str, Thread]:
    if ref is None:
        subs = router._membership_rows("session", sid) if sid else []
        tid = S.sole(subs, cmd).thread_id
        if (found := router.core.find_thread_by_id(tid)) is None:
            raise ValueError(f"Unknown thread: {tid!r}")
        return found
    pref = S.sole_channel(router, sid)
    p, t = router.core.resolve_thread(ref, channel=ch, preferred_channel=pref)
    if cmd in _WRITE_CMDS and all(
        sub.thread_id != t.id for sub in router._membership_rows("session", sid)
    ):
        raise ValueError(f"This session is not subscribed to thread {ref!r}")
    return p, t
