"""Core I/O operations (`Outbox`: outbound delivery, inbound B0, title/status sync)."""

from __future__ import annotations

import contextlib
import logging
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypedDict, TypeVar, Unpack

from agentkit.chat import _types as T
from agentkit.chat import _validate as V
from agentkit.chat._adapter_port import AdapterPort
from agentkit.chat._attachments import FileInput, StagedFiles, resolve_attachments
from agentkit.chat._bounded import KeyedLocks
from agentkit.chat._leak_guard import check_outbound_text
from agentkit.chat._prompts import format_reply_tag, format_user_message
from agentkit.chat._repost_guard import check_repost_records, resolve_edit_record
from agentkit.chat._store import ThreadStore, check_opt_uint
from agentkit.chat._types import DeliveryUnknown, Message, PartialDelivery, Thread
from agentkit.chat._validate import check_str, require_str, segment

logger = logging.getLogger("agentkit.chat._core")
OutboxKind = Literal["post", "edit", "delete"]
TitleShownOp = Literal["record", "unrecord", "confirm"]
_R = TypeVar("_R")
_DELIVERY_ERRS = (PartialDelivery, DeliveryUnknown)


class DuplicateMessage(Exception):
    """The caller required a new message but its external ID was already stored."""


class ReceiveOpts(TypedDict, total=False):
    require_new: bool
    ext_id: str
    reply_to_ext_id: str
    reply_fallback: str
    reply_hint: str | None
    addressed: bool
    blocks_post: bool
    title_fixed: bool
    adoption_floor: int | None
    files: Sequence[FileInput]


class OpenOpts(TypedDict, total=False):
    files: Sequence[FileInput]
    author_id: str | None
    allow_empty: bool
    adoption_floor: int | None
    on_created: Callable[[Thread], None] | None


class PostOpts(TypedDict, total=False):
    reply_to: str | None
    files: Sequence[FileInput]
    author_id: str | None
    expected_last_msg_id: str | None
    self_author_from: int | None
    check_repost: bool
    fallback_any_agent: bool


class EditLastOpts(TypedDict, total=False):
    author_id: str | None
    fallback_any_agent: bool


class TitleOpts(TypedDict, total=False):
    expected_title: str | None
    auto_stage: int | None
    keep: bool


def check_opts(opts: Mapping[str, Any], td: Any, name: str) -> None:
    allowed = td.__required_keys__ | td.__optional_keys__
    if extra := opts.keys() - allowed:
        k = next(iter(extra))
        raise TypeError(f"{name}() got unexpected keyword argument {k!r}")


@dataclass(frozen=True, slots=True)
class LogAppend:
    ext_id: str


@dataclass(frozen=True, slots=True)
class LogEdit:
    text: str
    ext_id: str | None = None


@dataclass(frozen=True, slots=True)
class LogDelete:
    pass


LogOp = LogAppend | LogEdit | LogDelete | None


def outcome_op(
    kind: OutboxKind,
    *,
    old_ext_id: str = "",
    existing_text: str = "",
    new_text: str = "",
    result_ext_id: str | None = None,
    error: BaseException | None = None,
) -> LogOp:
    if error is None:
        if kind == "post":
            assert result_ext_id is not None
            return LogAppend(result_ext_id)
        if kind == "edit":
            ext = None if result_ext_id in (None, old_ext_id) else result_ext_id
            return LogEdit(new_text, ext)
        return LogDelete()
    if isinstance(error, PartialDelivery):
        if kind == "post":
            return LogAppend(error.ext_id) if error.ext_id else None
        if not error.ext_id:
            return LogDelete()
        return (
            LogEdit(existing_text, error.ext_id) if error.ext_id != old_ext_id else None
        )
    if isinstance(error, DeliveryUnknown) and (vis := error.visible_ext_id):
        if kind == "post":
            return LogAppend(vis)
        return LogEdit(existing_text, vis) if vis != old_ext_id else None
    return None


def _opt_str(val: object, field: str) -> None:
    if val is not None:
        check_str(val, field)


def _bool(val: object, field: str) -> None:
    if not isinstance(val, bool):
        raise TypeError(f"{field} must be a bool")


def _call_delivery(fn: Callable[[], _R]) -> tuple[_R | None, BaseException | None]:
    try:
        return fn(), None
    except _DELIVERY_ERRS as exc:
        return None, exc


class Outbox:
    """Serialized Core operations (`open_thread`, `post`, `edit`, `delete`, `receive`)."""

    def __init__(
        self,
        store: ThreadStore,
        port: AdapterPort,
        locks: KeyedLocks[str],
        notify: Callable[[str, str], None],
        find_by_id: Callable[[str, bool], tuple[str, Thread] | None],
        allowed: Callable[[str], bool],
    ) -> None:
        self._store, self._port, self._locks = store, port, locks
        self._notify, self._find_by_id, self._allowed = notify, find_by_id, allowed

    def _check_files(self, files: Sequence[FileInput]) -> None:
        if isinstance(files, str) or not isinstance(files, Sequence):
            raise TypeError(
                "files must be a sequence of path strings or (name, file) pairs"
            )
        if files and not self._port.supports_files:
            raise ValueError("Adapter does not support file attachments")

    def _finish(
        self, p: str, tid: str, mid: str, op: LogOp, err: BaseException | None
    ) -> None:
        if isinstance(op, (LogDelete, LogEdit)):
            with self._store.locked():
                if isinstance(op, LogDelete):
                    self._store.append_delete(p, tid, mid)
                else:
                    self._store.append_edit(p, tid, mid, op.text, ext_id=op.ext_id)
            self._notify(p, tid)
        if err is not None:
            raise err

    def receive(
        self,
        p: str,
        key: str,
        text: str,
        title: str | None = None,
        **opts: Unpack[ReceiveOpts],
    ) -> tuple[Thread, Message, str, bool]:
        ext_id = check_str(opts.get("ext_id", ""), "ext_id")
        r_ext = check_str(opts.get("reply_to_ext_id", ""), "reply_to_ext_id")
        r_fb = check_str(opts.get("reply_fallback", ""), "reply_fallback")
        r_hint = opts.get("reply_hint")
        addr, bp = opts.get("addressed", True), opts.get("blocks_post", True)
        t_fix, floor = opts.get("title_fixed", False), opts.get("adoption_floor")
        segment(p, "project")
        require_str(key, "Thread key")
        _opt_str(title, "title")
        _bool(t_fix, "title_fixed")
        check_opt_uint(floor, "adoption_floor")
        check_str(text, "text")
        _opt_str(r_hint, "reply_hint")
        _bool(opts.get("require_new", False), "require_new")
        _bool(addr, "addressed")
        _bool(bp, "blocks_post")
        st, rep = self._store, self._port.supports_reply
        hint = r_hint if rep else None

        def fmt(m: Message, ref: Message | None) -> str:
            tag = format_reply_tag(m, ref, fallback=r_fb) if rep else m.id
            return format_user_message(tag, m)

        def add(tid: str, staged: StagedFiles | None) -> tuple[Message, str]:
            ref = st.find_by_ext_id(p, tid, r_ext) if rep else None
            rid = ref.id if ref else ""
            m = st.append_message(
                p,
                tid,
                "user",
                text,
                ext_id,
                rid,
                reply_hint=hint,
                addressed=addr,
                blocks_post=bp,
                staged=staged,
            )
            return m, fmt(m, ref)

        with st.staged_files(p, opts.get("files", ())) as staged:
            made: tuple[Thread, Message, str] | None = None
            with st.locked():
                if (ex := st.find_by_key(p, key)) is None:
                    thread_id = uuid.uuid4().hex[:12]
                    init = key if title is None else title
                    auto = None if t_fix else 0
                    t = Thread(
                        thread_id, key, init, "", "open", auto, None, (init,), floor
                    )
                    m, body = add(thread_id, staged)
                    st.save(p, t)
                    made = (t, m, body)
                else:
                    thread_id = ex.id
            if made is not None:
                self._notify(p, thread_id)
                return (*made, True)
            with self._locks.acquire(thread_id), st.locked():
                t = st.require(p, thread_id)
                if ext_id and (dup := st.find_by_ext_id_any(p, thread_id, ext_id)):
                    if opts.get("require_new"):
                        raise DuplicateMessage(ext_id)
                    rid = dup.message.reply_to
                    got = (
                        st.get_message_with_ext_id(p, thread_id, rid)
                        if rep and rid
                        else None
                    )
                    return (
                        t,
                        dup.message,
                        fmt(dup.message, got[0] if got else None),
                        False,
                    )
                if t.status == "done" and addr:
                    t.status = "open"
                    st.save(p, t)
                first = not st.has_user_messages(p, thread_id)
                m, body = add(thread_id, staged)
            self._notify(p, thread_id)
            return t, m, body, first

    def open_thread(
        self, p: str, title: str, text: str = "", **opts: Unpack[OpenOpts]
    ) -> Thread:
        check_opts(opts, OpenOpts, "open_thread")
        files, aid = opts.get("files", ()), opts.get("author_id")
        fl_in, st, port = opts.get("adoption_floor"), self._store, self._port
        if not port.supports_open:
            raise ValueError("Adapter does not support opening threads")
        segment(p, "project")
        if not (clean := " ".join(check_str(title, "title").split())):
            raise ValueError("title must be non-empty")
        check_str(text, "text")
        self._check_files(files)
        if aid is not None:
            require_str(aid, "author_id")
        check_opt_uint(fl_in, "adoption_floor")
        if not (text.strip() or files or opts.get("allow_empty", False)):
            raise ValueError("open_thread needs text, files, or prompt")
        port.check_title(title)
        check_outbound_text(text, field="text")
        tid, saved = uuid.uuid4().hex[:12], False
        try:
            with contextlib.ExitStack() as stack:
                atts = resolve_attachments(files, stack)
                with port.open(p, clean) as key:
                    auto = int(key) if key.isascii() and key.isdigit() else None
                    fl = auto if fl_in is None else fl_in
                    t = Thread(tid, key, clean, "", "open", None, None, (clean,), fl)
                    with self._locks.acquire(tid):
                        with st.locked():
                            if st.find_by_key(p, key) is not None:
                                raise ValueError(f"Thread key already exists: {key!r}")
                            st.create_empty_log(p, tid)
                            st.save(p, t)
                            saved = True
                        if text.strip() or atts:
                            try:
                                kw: PostOpts = {"files": atts, "author_id": aid}
                                self.post(p, tid, text, notify=False, **kw)
                            except Exception as exc:
                                m = f"Opened thread {key!r} but posting its first message failed: {exc}"
                                raise RuntimeError(m) from exc
                        if cb := opts.get("on_created"):
                            cb(t)
                    return t
        finally:
            if saved:
                self._notify(p, tid)

    def post(
        self,
        p: str,
        tid: str,
        text: str,
        *,
        notify: bool = True,
        **opts: Unpack[PostOpts],
    ) -> str:
        check_opts(opts, PostOpts, "post")
        rep, files = opts.get("reply_to"), opts.get("files", ())
        aid, exp = opts.get("author_id"), opts.get("expected_last_msg_id")
        self_from = (
            check_opt_uint(opts.get("self_author_from"), "self_author_from") or 0
        )
        chk, fb = opts.get("check_repost", False), opts.get("fallback_any_agent", False)
        st, port = self._store, self._port
        check_str(text, "text")
        if rep is not None:
            require_str(rep, "reply_to")
            if not port.supports_reply:
                raise ValueError("Adapter does not support replies")
        _opt_str(exp, "expected_last_msg_id")
        _opt_str(aid, "author_id")
        _bool(chk, "check_repost")
        _bool(fb, "fallback_any_agent")
        self._check_files(files)
        aids, msg = (frozenset({aid}) if aid is not None else None), None
        with contextlib.ExitStack() as stack:
            atts = resolve_attachments(files, stack)
            with self._locks.acquire(tid):
                with st.locked():
                    key = st.require(p, tid).key
                    if exp is not None:
                        unr = st.list_messages_after(
                            p, tid, exp, skip_author=aid, skip_from=self_from
                        )
                        if any(
                            m.role == "agent" or (m.addressed and m.blocks_post)
                            for m in unr
                        ):
                            raise T.PostConflict(unr)
                    ref_ext: str | None = None
                    if rep is not None:
                        if (hit := st.get_message_with_ext_id(p, tid, rep)) is None:
                            raise ValueError(f"Unknown message id: {rep!r}")
                        if not hit[1]:
                            raise ValueError(f"Message {rep!r} cannot be replied to")
                        ref_ext = hit[1]
                    if chk and not atts:
                        recs = st.list_message_records(p, tid)
                        check_repost_records(
                            recs,
                            text,
                            can_edit=port.can_edit,
                            author_ids=aids,
                            fallback_any_agent=fb,
                            reply_to=rep,
                        )
                res_ext, err = _call_delivery(
                    lambda: port.send(p, key, text, reply_to=ref_ext, files=atts)
                )
                op = outcome_op("post", result_ext_id=res_ext, error=err)
                if isinstance(op, LogAppend):
                    names = [n for n, _ in atts]
                    with st.locked():
                        msg = st.append_message(
                            p, tid, "agent", text, op.ext_id, rep or "", names, aid
                        )
        if msg is not None and notify:
            self._notify(p, tid)
        if err is not None:
            raise err
        assert msg is not None
        return msg.id

    def edit(
        self,
        p: str,
        tid: str,
        text: str,
        msg_id: str | None = None,
        **opts: Unpack[EditLastOpts],
    ) -> str:
        check_opts(opts, EditLastOpts, "edit")
        st, port = self._store, self._port
        aid, fb = opts.get("author_id"), opts.get("fallback_any_agent", False)
        check_str(text, "text")
        _opt_str(msg_id, "msg_id")
        _opt_str(aid, "author_id")
        _bool(fb, "fallback_any_agent")
        aids = frozenset({aid}) if aid is not None else None
        with self._locks.acquire(tid):
            with st.locked():
                key, recs = st.require(p, tid).key, st.list_message_records(p, tid)
                ex, ext, tail = resolve_edit_record(
                    recs, msg_id=msg_id, author_ids=aids, fallback_any_agent=fb
                )
            hf = bool(ex.files)
            call = lambda: port.edit(
                p, key, ext, text, has_files=hf, allow_append=tail and not hf
            )
            new_ext, err = _call_delivery(call)
            op = outcome_op(
                "edit",
                old_ext_id=ext,
                existing_text=ex.text,
                new_text=text,
                result_ext_id=new_ext,
                error=err,
            )
            self._finish(p, tid, ex.id, op, err)
        return ex.id

    def delete(self, p: str, tid: str, msg_id: str) -> None:
        check_str(msg_id, "msg_id")
        st, port = self._store, self._port
        if not port.supports_delete:
            raise ValueError("Adapter does not support deleting messages")
        with self._locks.acquire(tid):
            with st.locked():
                key = st.require(p, tid).key
                if (hit := st.get_message_with_ext_id(p, tid, msg_id)) is None:
                    raise ValueError(f"Unknown message id: {msg_id!r}")
                ex, ext = hit
                if ex.role != "agent":
                    raise ValueError(f"Cannot delete non-agent message: {msg_id!r}")
            _, err = _call_delivery(lambda: port.delete(p, key, ext))
            op = outcome_op("delete", old_ext_id=ext, existing_text=ex.text, error=err)
            self._finish(p, tid, msg_id, op, err)

    def sync_display_statuses(
        self, statuses: Mapping[str, str], fail_fast: bool
    ) -> int:
        if not isinstance(statuses, Mapping):
            raise TypeError("statuses must be a mapping")
        _bool(fail_fast, "fail_fast")
        val = {
            check_str(k, "thread_id"): require_str(v, "status")
            for k, v in statuses.items()
        }
        stored: list[tuple[str, Thread]] = []
        for p, tid, item in self._store.scan_all(self._allowed):
            if isinstance(item, Exception):
                logger.warning(
                    "Skipping unreadable thread file %s/%s: %s", p, tid, item
                )
            else:
                stored.append((p, item))
        ambig = {k for k, n in Counter(t.id for _, t in stored).items() if n > 1}
        for tid in sorted(ambig):
            logger.warning(
                "Skipping ambiguous thread_id %r across allowed projects", tid
            )
        uniq = [(p, t) for p, t in stored if t.id not in ambig]
        if not self._port.supports_status:
            return len(uniq)
        synced = 0
        for p, t in uniq:
            try:
                self._port.set_status(p, t.key, val.get(t.id))
                synced += 1
            except Exception as exc:
                if fail_fast:
                    raise
                msg = "Failed to sync display status for %r/%r (%s): %s"
                logger.warning(msg, p, t.key, t.id, exc)
        return synced

    def set_title(
        self, tid: str, title: str | None = None, **opts: Unpack[TitleOpts]
    ) -> bool:
        check_opts(opts, TitleOpts, "set_title")
        exp, stage, keep = (
            opts.get("expected_title"),
            opts.get("auto_stage"),
            opts.get("keep", False),
        )
        _bool(keep, "keep")
        if stage is not None:
            V.positive_int(stage, "auto_stage")
        _opt_str(exp, "expected_title")
        if keep:
            if title is not None:
                raise ValueError("title must be None when keep=True")
            clean = ""
        else:
            raw = check_str(title, "title")
            if not (clean := " ".join(raw.split())):
                raise ValueError("title must be non-empty")
            self._port.check_title(raw)
        if (found := self._find_by_id(tid, True)) is None:
            return False
        p, rid = found[0], found[1].id
        with self._store.locked():
            t = self._store.load(p, rid)
            if t is None or exp not in (None, t.title):
                return False
            if stage is not None and (
                t.status != "open" or t.title_auto is None or stage <= t.title_auto
            ):
                return False
            key, nxt = t.key, t.title if keep else clean
            chg = nxt != t.title
            if chg or t.title_auto != stage or t.title_prev is not None:
                t.title, t.title_auto, t.title_prev = nxt, stage, None
                self._store.save(p, t)
        if chg:
            self._notify(p, rid)
        self._port.title_changed(p, key)
        return True
