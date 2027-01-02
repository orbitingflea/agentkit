"""Router facade: checks what callers give, and asks the delivery core for each decision."""

from __future__ import annotations

from collections.abc import Collection, Sequence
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
from agentkit.chat._router_core import groups
from agentkit.chat._router_engine import DeliveryEngine
from agentkit.chat._router_store import Row
from agentkit.chat._session import SessionActions
from agentkit.chat._validate import check_str, require_str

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
        recover: bool = True,
    ) -> None:
        m = max_open_threads
        if m is not None and (isinstance(m, bool) or not isinstance(m, int) or m < 1):
            raise ValueError("max_open_threads must be a positive integer or None")
        if not isinstance(recover, bool):
            raise TypeError("recover must be a bool")
        self._core, self._externals = core, E.validate_externals(externals)
        self._engine = DeliveryEngine(
            core, runtime, data_dir, system_prompt, m, self.dispatch_command
        )
        self._life = self._engine.life
        if recover:
            try:
                self._engine.start_recovery()
            except BaseException:
                self.close()
                raise

    @gated
    def start_recovery(self) -> None:
        """Wake threads loaded at startup that still have unread messages."""
        self._engine.start_recovery()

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

    def _membership_rows(self, kind: str, name: str) -> list[Row]:
        return [
            row for row in self._engine.rows(kind, name) if row.session_id is not None
        ]

    def _project_rows(self, kind: str, name: str) -> list[T.Subscription]:
        out: list[T.Subscription] = []
        cached_tid: str | None = None
        cached_log: T.ThreadLog | None = None
        for row in self._membership_rows(kind, name):
            assert row.session_id is not None
            cursor: str | None = None
            if row.cur >= 0:
                if row.thread_id != cached_tid:
                    found = self._engine.read_log(row.thread_id)
                    cached_tid = row.thread_id
                    cached_log = found[1] if found else None
                if cached_log is not None and row.cur < len(cached_log.entries):
                    cursor = cached_log.entries[row.cur].message.id
            out.append(
                T.Subscription(row.thread_id, row.session_id, cursor, row.sub_gen)
            )
        return out

    def subscriptions_for(self, session_id: str) -> list[T.Subscription]:
        return self._project_rows("session", session_id)

    def subscribers_of(self, thread_id: str) -> list[T.Subscription]:
        return self._project_rows("thread", thread_id)

    def _snapshot_from(self, raw_status: list[str]) -> RouterSnapshot:
        pairs = groups(raw_status, 2)
        names = lambda kind: frozenset(name for key, name in pairs if key == kind)
        return RouterSnapshot(
            bool(names("closed")),
            names("session"),
            names("thread"),
            names("busy"),
            names("shown"),
            names("unsure"),
            names("telling"),
        )

    def snapshot(self) -> RouterSnapshot:
        return self._snapshot_from(self._engine.status())

    def _is_busy_state(
        self, thread_id: str, raw_status: list[str], rows: Sequence[Row]
    ) -> bool:
        state = self._snapshot_from(raw_status)
        return (
            thread_id in state.spawning_threads
            or thread_id in state.emitted_busy_threads
            or thread_id in state.typing_in_flight_threads
            or any(
                row.session_id in state.busy_sessions
                or row.session_id in state.active_sessions
                for row in rows
            )
        )

    @gated
    def thread_busy(self, thread_id: str) -> bool:
        raw_status, rows = self._engine.status_and_rows("thread", thread_id)
        if self._is_busy_state(thread_id, raw_status, rows):
            return True
        sids = [row.session_id for row in rows if row.session_id is not None]
        if not sids or not self._engine.runtime.tracks_pending_turns:
            return False
        if any(self._engine.runtime.has_pending_turn(sid) for sid in sids):
            return True
        raw_status, rows = self._engine.status_and_rows("thread", thread_id)
        return self._is_busy_state(thread_id, raw_status, rows)

    @gated
    def session(self, session_id: str) -> SessionActions | None:
        check_str(session_id, "session_id")
        if session_id and self._membership_rows("session", session_id):
            return SessionActions(self, session_id)
        return None

    def _join(self, tid: str, sid: str, *, alone: bool = False) -> str:
        with self._engine.session_lock(sid):
            answer = self._engine.ask("join", tid, sid, alone, strict=True)[0]
        if answer == "gone":
            raise RuntimeError(f"Thread {tid!r} is gone")
        if answer == "taken":
            raise ValueError(f"Thread {tid!r} already has a session")
        if answer == "in_use":
            raise ValueError(f"session_id already bound: {sid!r}")
        return answer

    def _wake_and_type(self, tid: str) -> None:
        """Do what follows a change that is already saved, so an unreadable log is no error."""
        self._engine.wake(tid, strict=False)
        self._engine.show_typing()

    @gated
    def subscribe(
        self, session_id: str, ref: str, *, channel: _Str = None
    ) -> tuple[str, T.Thread, T.Subscription]:
        require_str(session_id, "session_id")
        pref = S.sole_channel(self, session_id)
        p, t = self._core.resolve_thread(ref, channel=channel, preferred_channel=pref)
        with self._core.thread_lock(t.id):
            is_new = self._join(t.id, session_id) == "now"
            subs = self.subscribers_of(t.id)
        if is_new:
            self._wake_and_type(t.id)
        return p, t, next(sub for sub in subs if sub.session_id == session_id)

    @gated
    def unsubscribe(
        self, session_id: str, ref: _Str = None, *, channel: _Str = None
    ) -> bool:
        require_str(session_id, "session_id")
        subs = self._membership_rows("session", session_id)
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
        with self._core.thread_lock(tid):
            removed = self._engine.says("leave", tid, session_id)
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
        for sub in self._membership_rows("session", session_id):
            if (allow is None or sub.thread_id in allow) and (
                f := self._core.find_thread_by_id(sub.thread_id)
            ):
                self._core.notify_by_id(f[0], sub.thread_id, text)

    @gated
    def set_session_busy(self, session_id: str, busy: bool) -> None:
        if not isinstance(busy, bool):
            raise TypeError("busy must be a bool")
        self._engine.ask("busy", session_id, busy)
        self._engine.show_typing(strict=True, retry=True)

    @gated
    def reconcile_stale_typing(self) -> None:
        self._engine.show_typing(retry=True)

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
        with ExitStack() as stack:
            files = resolve_attachments(opts.get("files", ()), stack)
            self._engine.runtime.check_files(files)
            opts["files"] = files
            t, msg, fmt, first = self._core.receive(project, key, text, title, **opts)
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
            rows = eng.rows("thread", thread_id)
            row = next((r for r in rows if r.session_id == session_id), None)
            if row is None:
                raise ValueError(
                    f"This session is not subscribed to thread {thread_id!r}"
                )
            multi = len(eng.rows("session", session_id)) > 1
            tgt = thread_id if multi else None
            if after is None or not after.strip():
                raise ValueError(P.format_missing_after_error(tgt))
            log = self._core.thread_log(project, thread_id)
            if (place := log.pos(after)) is None and after != "none":
                raise ValueError(f"Unknown --after message id: {after!r}")
            # The post stops at messages from this place on that the agent does not know.
            checked = eng.ask("check", thread_id, session_id, place, strict=True)
            if not checked:
                raise ValueError(
                    f"This session is not subscribed to thread {thread_id!r}"
                )
            known = int(checked[0])
            try:
                pkw: PostOpts = {
                    "reply_to": reply_to,
                    "files": files,
                    "author_id": row.as_id,
                    "expected_last_msg_id": (
                        log.entries[known - 1].message.id if known else ""
                    ),
                    "self_author_from": row.replay_until + 1,
                    "check_repost": not force_no_edit,
                    "fallback_any_agent": len(rows) == 1,
                }
                mid = self._core.post_by_id(project, thread_id, text, **pkw)
            except T.PostConflict as exc:
                msg = P.format_post_conflict(exc.unread, thread_id=tgt)
                raise T.PostConflict(exc.unread, msg) from None
            except DuplicateRepostError as exc:
                raise exc.with_thread(tgt) from None
            eng.ask("posted", thread_id, session_id, place)
            return mid

    def _author_scope(self, sid: str, tid: str) -> tuple[_Str, bool]:
        rows = self._engine.rows("thread", tid)
        names = [row.as_id for row in rows if row.session_id == sid]
        return (names[0] if names else sid or None), len(rows) == 1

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
        eng, started = self._engine, None

        def on_created(t: T.Thread) -> None:
            nonlocal started
            if sid is not None:
                self._join(t.id, sid)
            elif not eng.says("open", t.id, eager, strict=True):
                raise RuntimeError(f"Thread {t.key!r} changed before it was open")
            elif eager:
                started = t.id

        okw: OpenOpts = {
            "files": files,
            "author_id": sid,
            "allow_empty": eager,
            "on_created": on_created,
        }
        try:
            t = self._core.open_thread(proj, title, text, **okw)
        except BaseException:
            if started is not None:
                eng.quit(("thread", started))
            raise
        if not eager:
            self._wake_and_type(t.id)
            return t
        try:
            eng.deliver_prompt(t.id, prompt)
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
        subs = self._membership_rows("thread", ex.id) if ex is not None else []
        is_bound = [sub.session_id for sub in subs] == [session_id]
        if subs and not is_bound:
            raise ValueError(f"Thread key already bound: {key!r}")
        if not is_bound and not eng.says("unused", session_id):
            raise ValueError(f"session_id already bound: {session_id!r}")
        if ex is None or title not in (None, ex.title):
            auto = 0 if title is None else None
            ex = self._core.ensure_thread(project, key, title=title, title_auto=auto)[0]
        with self._core.thread_lock(ex.id):
            is_new = self._join(ex.id, session_id, alone=True) == "now"
        if is_new:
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
