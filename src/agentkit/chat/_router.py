"""Router facade over Spec A v2 automaton, delivery engine, store, and Spec T typing."""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Sequence
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self, Unpack

from agentkit.chat import _external as E
from agentkit.chat import _prompts as P
from agentkit.chat import _session as S
from agentkit.chat import _types as T
from agentkit.chat._attachments import FileInput, resolve_attachments
from agentkit.chat._commands import DispatchOpts, dispatch
from agentkit.chat._core import Core
from agentkit.chat._core_outbox import OpenOpts, PostOpts, ReceiveOpts, check_opts
from agentkit.chat._lifecycle import gated
from agentkit.chat._prompts import DEFAULT_SYSTEM_PROMPT
from agentkit.chat._repost_guard import DuplicateRepostError
from agentkit.chat._router_automaton import Row
from agentkit.chat._router_engine import (
    DeliveryEngine,
    post_check_anchor,
    post_cursor_pos,
)
from agentkit.chat._session import SessionActions
from agentkit.chat._validate import check_str, require_str

logger = logging.getLogger(__name__)
__all__ = [
    "DEFAULT_SYSTEM_PROMPT",
    "Ingested",
    "Router",
    "RouterSnapshot",
    "SessionActions",
]
_Str = str | None
_Files = Sequence[FileInput]


@dataclass(frozen=True, slots=True)
class Ingested:
    project: str
    thread: T.Thread
    message: T.Message
    formatted: str
    is_first: bool


@dataclass(frozen=True, slots=True)
class RouterSnapshot:
    closed: bool
    active_sessions: frozenset[str]
    spawning_threads: frozenset[str]
    busy_sessions: frozenset[str]
    emitted_busy_threads: frozenset[str]
    typing_uncertain_threads: frozenset[str]
    typing_in_flight_threads: frozenset[str]


class Router:
    """Routes human messages from a `Core` to runtime sessions via durable rows."""

    def __init__(
        self,
        core: Core,
        *,
        runtime: T.Runtime,
        data_dir: str | Path,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_open_threads: int | None = None,
        externals: Sequence[E.ExternalBackend] = (),
    ) -> None:
        m = max_open_threads
        if m is not None and (isinstance(m, bool) or not isinstance(m, int) or m < 1):
            raise ValueError("max_open_threads must be a positive integer or None")
        self._core, self._externals = core, E.validate_externals(externals)
        cb = lambda tids: self._trigger_typing(tids, best_effort=True)
        self._engine = DeliveryEngine(
            core, runtime, data_dir, system_prompt, m, self.dispatch_command, cb
        )
        self._life = self._engine.life
        try:
            self._engine.start_recovery()
        except BaseException:
            self.close()
            raise

    @property
    def core(self) -> Core:
        return self._core

    @property
    def externals(self) -> tuple[E.ExternalBackend, ...]:
        return self._externals

    def match_external(self, channel: _Str) -> E.ExternalBackend | None:
        return E.match_external(self._externals, channel)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._engine.close()

    def _enter_action(self) -> AbstractContextManager[None]:
        return self._life.enter()

    def _trigger_typing(
        self, tids: Iterable[str], *, best_effort: bool = False
    ) -> None:
        eng, first = self._engine, None
        for tid in dict.fromkeys(tids):
            with eng.lock:
                if not eng.auto.typing.trigger(tid, closed=eng.auto.closed):
                    continue
            while True:
                with eng.lock:
                    a = eng.auto
                    want = a.typing.begin_step(tid, a.want_typing(tid), closed=a.closed)
                    if want is None:
                        eng.life.wake_if_idle()
                        break
                try:
                    if f := self._core.find_thread_by_id(tid):
                        self._core.set_busy_by_id(f[0], tid, want)
                    with eng.lock:
                        eng.auto.typing.finish_ok(tid, want)
                except Exception as exc:
                    if best_effort:
                        logger.warning(
                            "Reconciling typing for %s failed", tid, exc_info=True
                        )
                    else:
                        first = first or exc
                    with eng.lock:
                        if not eng.auto.typing.finish_error(
                            tid, closed=eng.auto.closed
                        ):
                            eng.life.wake_if_idle()
                            break
                except BaseException:
                    with eng.lock:
                        eng.auto.typing.finish_error(tid, closed=True)
                        eng.life.wake_if_idle()
                    raise
        if first is not None:
            raise first

    def _project_rows(self, rows: Sequence[Row]) -> list[T.Subscription]:
        out: list[T.Subscription] = []
        for r in rows:
            if r.session_id is None:
                continue
            sub: T.Subscription | None = None
            if r.cur >= 0:
                try:
                    if f := self._core.find_thread_by_id(
                        r.thread_id, check_allowed=False
                    ):
                        sub = r.to_subscription(
                            self._core.thread_log(f[0], r.thread_id)
                        )
                except (RuntimeError, OSError, ValueError):
                    pass
            out.append(
                sub or T.Subscription(r.thread_id, r.session_id, None, r.sub_gen)
            )
        return out

    def subscriptions_for(self, session_id: str) -> list[T.Subscription]:
        with self._engine.lock:
            rows = self._engine.auto.rows_for_session(session_id)
        return self._project_rows(rows)

    def subscribers_of(self, thread_id: str) -> list[T.Subscription]:
        with self._engine.lock:
            rows = self._engine.auto.rows_for_thread(thread_id)
        return self._project_rows(rows)

    def snapshot(self) -> RouterSnapshot:
        with self._engine.lock:
            a, h = self._engine.auto, self._engine.auto.typing.have_map
            act = frozenset(t for t in a.busy if isinstance(t, str))
            spw = frozenset(t[1] for t in a.busy if isinstance(t, tuple))
            on = frozenset(t for t, v in h.items() if v == "on")
            unk = frozenset(t for t, v in h.items() if v == "?")
            flt = frozenset(a.typing.flight_map)
            return RouterSnapshot(
                a.closed, act, spw, frozenset(a.busy_sessions), on, unk, flt
            )

    @gated
    def session(self, session_id: str) -> SessionActions | None:
        check_str(session_id, "session_id")
        if session_id and self.subscriptions_for(session_id):
            return SessionActions(self, session_id)
        return None

    def _wake_and_type(self, tid: str) -> None:
        self._engine.wake(tid, sync=False)
        self._trigger_typing((tid,), best_effort=True)

    @gated
    def subscribe(
        self, session_id: str, ref: str, *, channel: _Str = None
    ) -> tuple[str, T.Thread, T.Subscription]:
        require_str(session_id, "session_id")
        pref = S.sole_channel(self, session_id)
        p, t = self._core.resolve_thread(ref, channel=channel, preferred_channel=pref)
        eng = self._engine
        with self._core.thread_lock(t.id):
            log = self._core.thread_log(p, t.id)
            with eng.lock:
                if chg := eng.auto.subscribe(t.id, session_id, log):
                    eng.persist_locked()
                row = eng.auto.row_for(t.id, session_id)
                assert row is not None
                sub = row.to_subscription(log)
        if chg:
            self._wake_and_type(t.id)
        return p, t, sub

    @gated
    def unsubscribe(
        self, session_id: str, ref: _Str = None, *, channel: _Str = None
    ) -> bool:
        require_str(session_id, "session_id")
        subs = self.subscriptions_for(session_id)
        if ref is None:
            if channel is not None:
                raise ValueError("--channel needs --thread")
            tid = S.sole(subs, "unsubscribe").thread_id
        elif channel is None and any(s.thread_id == ref for s in subs):
            tid = ref
        else:
            pref = S.sole_channel(self, session_id)
            tid = self._core.resolve_thread(
                ref, channel=channel, preferred_channel=pref
            )[1].id
        eng = self._engine
        with self._core.thread_lock(tid), eng.lock:
            if removed := eng.auto.unsubscribe(tid, session_id):
                eng.persist_locked()
        if removed:
            self._wake_and_type(tid)
        return removed

    @gated
    def notify_session(
        self, session_id: str, text: str, *, thread_ids: Collection[str] | None = None
    ) -> None:
        if isinstance(thread_ids, str):
            raise TypeError("thread_ids must be a collection of thread IDs, not str")
        allow = set(thread_ids) if thread_ids is not None else None
        for sub in self.subscriptions_for(session_id):
            if (allow is None or sub.thread_id in allow) and (
                f := self._core.find_thread_by_id(sub.thread_id)
            ):
                self._core.notify_by_id(f[0], sub.thread_id, text)

    @gated
    def set_session_busy(self, session_id: str, busy: bool) -> None:
        if not isinstance(busy, bool):
            raise TypeError("busy must be a bool")
        eng = self._engine
        with eng.lock:
            tids = eng.auto.set_session_busy(session_id, busy)
            stale = tuple(t for t in eng.auto.typing.stale_threads() if t not in tids)
        if tids:
            self._trigger_typing(tids)
        if stale:
            self._trigger_typing(stale, best_effort=True)

    @gated
    def reconcile_stale_typing(self) -> None:
        with self._engine.lock:
            stale = self._engine.auto.typing.stale_threads()
        if stale:
            self._trigger_typing(stale, best_effort=True)

    @gated
    def ingest_message(
        self,
        project: str,
        key: str,
        text: str,
        title: _Str = None,
        **opts: Unpack[ReceiveOpts],
    ) -> Ingested:
        check_opts(opts, ReceiveOpts, "ingest_message")
        if not key:
            raise ValueError("Thread key must be non-empty")
        if not isinstance(opts.get("title_fixed", False), bool):
            raise TypeError("title_fixed must be a bool")
        fb = check_str(opts.get("reply_fallback", ""), "reply_fallback")
        if opts.get("reply_hint") is None:
            opts["reply_hint"] = fb or None
        eng = self._engine
        with ExitStack() as stack:
            files = resolve_attachments(opts.get("files", ()), stack)
            eng.runtime.check_files(files)
            opts["files"] = files
            t, msg, fmt, first = self._core.receive(project, key, text, title, **opts)
        with self._core.thread_lock(t.id), eng.lock:
            eng.note_ingest_locked(t.id)
            if eng.auto.on_ingest(t.id):
                eng.persist_locked()
        return Ingested(project, t, msg, fmt, first)

    @gated
    def wake(self, thread_id: str, *, sync: bool = False) -> None:
        self._engine.wake(thread_id, sync=sync)

    @gated
    def dispatch_ingested(self, ingested: Ingested) -> None:
        self._engine.wake(ingested.thread.id, sync=True)

    @gated
    def on_message(
        self,
        project: str,
        key: str,
        text: str,
        title: _Str = None,
        **opts: Unpack[ReceiveOpts],
    ) -> None:
        self._engine.wake(
            self.ingest_message(project, key, text, title, **opts).thread.id, sync=True
        )

    @gated
    def post_for(
        self,
        project: str,
        thread_id: str,
        session_id: str,
        text: str,
        *,
        after: _Str = None,
        reply_to: _Str = None,
        files: _Files = (),
        force_no_edit: bool = False,
    ) -> str:
        if after is not None:
            check_str(after, "after")
        if not isinstance(force_no_edit, bool):
            raise TypeError("force_no_edit must be a bool")
        eng = self._engine
        with self._core.thread_lock(thread_id):
            with eng.lock:
                a = eng.auto
                row = a.row_for(thread_id, session_id)
                multi, sole = (
                    len(a.rows_for_session(session_id)) > 1,
                    len(a.rows_for_thread(thread_id)) == 1,
                )
            if row is None:
                raise ValueError(
                    f"This session is not subscribed to thread {thread_id!r}"
                )
            tgt = thread_id if multi else None
            if after is None or not after.strip():
                raise ValueError(P.format_missing_after_error(tgt))
            exp = "" if after == "none" else after
            chk = (
                post_check_anchor(row, exp, self._core.thread_log(project, thread_id))
                if exp
                else ""
            )
            try:
                pkw: PostOpts = {
                    "reply_to": reply_to,
                    "files": files,
                    "author_id": row.as_id,
                    "expected_last_msg_id": chk,
                    "check_repost": not force_no_edit,
                    "fallback_any_agent": sole,
                }
                mid = self._core.post_by_id(project, thread_id, text, **pkw)
            except T.PostConflict as exc:
                msg = P.format_post_conflict(exc.unread, thread_id=tgt)
                raise T.PostConflict(exc.unread, msg) from None
            except DuplicateRepostError as exc:
                raise exc.with_thread(tgt) from None
            except ValueError as exc:
                if exp and str(exc) == f"Unknown message id: {exp!r}":
                    raise ValueError(f"Unknown --after message id: {exp!r}") from None
                raise
            log = self._core.thread_log(project, thread_id)
            if (mid_pos := log.pos(mid)) is not None:
                with eng.lock:
                    cur_row = eng.auto.row_for(thread_id, session_id)
                    pos = (
                        post_cursor_pos(cur_row, exp, mid_pos, log)
                        if cur_row is not None
                        else None
                    )
                    if pos is not None and eng.auto.advance_cursor(
                        thread_id, session_id, pos, log
                    ):
                        eng.persist_locked()
            return mid

    def _author_scope(self, sid: str, tid: str) -> tuple[_Str, bool]:
        with self._engine.lock:
            row = self._engine.auto.row_for(tid, sid)
            sole = len(self._engine.auto.rows_for_thread(tid)) == 1
        return (row.as_id if row is not None else (sid or None)), sole

    @gated
    def open_thread(
        self,
        project: str,
        title: str,
        text: str = "",
        *,
        files: _Files = (),
        prompt: str = "",
        session_id: _Str = None,
    ) -> T.ThreadSummary:
        """Create a new thread on the adapter, commit locally, and optionally start its session."""
        return self._open_thread(
            project, title, text, files, prompt, session_id
        ).to_summary()

    def _open_thread(
        self, proj: str, title: str, text: str, files: _Files, prompt: str, sid: _Str
    ) -> T.Thread:
        eager = bool(check_str(prompt, "prompt").strip())
        if sid is not None:
            require_str(sid, "session_id")
            if eager:
                raise ValueError("prompt cannot be combined with session_id")
        elif not self._engine.runtime.can_start:
            raise ValueError("Runtime cannot start new sessions")
        eng, created = self._engine, None

        def on_com(t: T.Thread) -> None:
            with eng.lock:
                eng.auto.open_thread_init(t.id)
                eng.persist_locked()

        def on_cre(t: T.Thread) -> None:
            nonlocal created
            c0 = len(self._core.thread_log(proj, t.id).entries) - 1
            with eng.lock:
                eng.auto.open_thread_finalize(
                    t.id, c0, subscribe=sid, with_prompt=eager
                )
                try:
                    eng.persist_locked()
                except BaseException:
                    if eager and eng.auto.release_busy((("spawn", t.id),)):
                        eng.life.wake_if_idle()
                    raise
                created = t.id if eager else created

        with eng.reserve_sub(sid):
            try:
                okw: OpenOpts = {
                    "files": files,
                    "author_id": sid,
                    "allow_empty": eager,
                    "on_committed": on_com,
                    "on_created": on_cre,
                }
                t = self._core.open_thread(proj, title, text, **okw)
            except BaseException:
                if created is not None:
                    eng.release((("spawn", created),))
                raise
        if not eager:
            self._wake_and_type(t.id) if sid else eng.wake(t.id, sync=False)
            return t
        try:
            eng.deliver_prompt(proj, t.id, prompt)
        except Exception as exc:
            err = f"Opened thread {t.key!r} but starting its session failed: {exc}"
            raise RuntimeError(err) from exc
        return t

    @gated
    def bind_thread(
        self, project: str, key: str, session_id: str, *, title: _Str = None
    ) -> T.ThreadSummary:
        require_str(project, "project")
        require_str(key, "key")
        require_str(session_id, "session_id")
        if title is not None:
            check_str(title, "title")
        eng, ex = self._engine, self._core.find_thread_by_key(project, key)
        if ex is not None:
            with self._core.thread_lock(ex.id), eng.lock:
                tr = eng.auto.rows.get(ex.id)
                same = bool(tr and len(tr) == 1 and session_id in tr)
                if not same and tr and any(s is not None for s in tr):
                    raise ValueError(f"Thread key already bound: {key!r}")
            if same:
                if title not in (None, ex.title):
                    ex = self._core.ensure_thread(project, key, title=title)[0]
                return ex.to_summary()
        with eng.reserve_sub(session_id, unique=True):
            if ex is None or (title is not None and title != ex.title):
                auto = 0 if title is None else None
                ex = self._core.ensure_thread(
                    project, key, title=title, title_auto=auto
                )[0]
            with self._core.thread_lock(ex.id):
                log = self._core.thread_log(project, ex.id)
                with eng.lock:
                    tr = eng.auto.rows.get(ex.id)
                    if tr and any(s is not None and s != session_id for s in tr):
                        raise ValueError(f"Thread key already bound: {key!r}")
                    if chg := eng.auto.bind_thread(
                        ex.id, session_id, log, reserved=True
                    ):
                        eng.persist_locked()
        if chg:
            self._wake_and_type(ex.id)
        return ex.to_summary()

    @gated
    def dispatch_command(
        self,
        session_id: _Str,
        cmd: str,
        args: dict[str, Any],
        **opts: Unpack[DispatchOpts],
    ) -> dict[str, Any]:
        return dispatch(self, session_id, cmd, args, **opts)
