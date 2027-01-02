"""Does what the delivery core decides: starts sessions, runs turns, shows typing signs."""

from __future__ import annotations

import contextlib
import logging
import sys
import threading
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from agentkit.chat import _types as T
from agentkit.chat._attachments import Attachment
from agentkit.chat._bounded import KeyedLocks
from agentkit.chat._core import Core
from agentkit.chat._ipc import IPCServer
from agentkit.chat._lifecycle import Lifecycle
from agentkit.chat._prompts import format_turn_prompt
from agentkit.chat._router_core import DISK_ERRS, DeliveryCore, Logs, groups
from agentkit.chat._router_store import AmbiguousSaveError, RouterStore, Row
from agentkit.chat._runtime_port import RuntimePort
from agentkit.chat._voice_part import VoicePart, join_voice_parts

logger = logging.getLogger(__name__)
_FAIL_NOTICE = "Failed to dispatch message to runtime."
HISTORY_MESSAGES = 50
Owner = tuple[str, ...]
Turn = tuple[str, str, dict[str, str], list[Attachment], VoicePart | None]


class _LostError(RuntimeError):
    """Nothing is left to do for a new session."""


class _PrepFailedError(Exception):
    """Turn preparation failed and `fail` has already cleared the turn."""

    def __init__(self, tid: str, cause: Exception, should_notify: bool) -> None:
        super().__init__(str(cause))
        self.tid, self.cause, self.should_notify = tid, cause, should_notify


def _log_drain_err(fut: Future[Exception | None]) -> None:
    if not fut.cancelled() and (exc := fut.exception()) is not None:
        logger.error("Unhandled background drain error", exc_info=exc)


class DeliveryEngine:
    def __init__(
        self,
        core: Core,
        runtime: T.Runtime,
        data_dir: str | Path,
        system_prompt: str,
        max_open_threads: int | None,
        dispatch_command: Callable[[str | None, str, dict[str, Any]], dict[str, Any]],
    ) -> None:
        self._core, self.runtime = core, RuntimePort(runtime)
        self._sys_prompt, self._max_open = system_prompt, max_open_threads
        self._store = RouterStore(data_dir)
        self._recovery_lock = threading.Lock()
        self._recovery_active = 0
        self._explicit_wakes: set[str] = set()
        self._wake_hint = threading.local()
        self._desk = DeliveryCore(self._find_log, self._save)
        self.ask = self._desk.ask
        try:
            self._threads = self._load()
        except BaseException:
            self._desk.close()
            raise
        self._cond = threading.Condition()
        self._session_locks = KeyedLocks[str]()
        self.life = Lifecycle(self._cond, "Router", idle=self._is_idle)
        self._ipc = IPCServer(dispatch_command)
        self._executor = ThreadPoolExecutor(
            32, thread_name_prefix="agentkit-chat-router"
        )

    def says(self, *question: str | int | None, strict: bool = False) -> bool:
        return self.ask(*question, strict=strict) == ["1"]

    def rows(self, kind: str, name: str) -> list[Row]:
        """Return the rows of a `thread` or a `session`, oldest first."""
        return sorted(_rows(self.ask("rows", kind, name)), key=lambda row: row.sub_gen)

    def status_and_rows(self, kind: str, name: str) -> tuple[list[str], list[Row]]:
        """Return `status` and `rows` from one atomic DeliveryCore lock."""
        status, raw_rows = self._desk.ask_many(("status",), ("rows", kind, name))
        return status, _rows(raw_rows)

    def session_lock(self, session_id: str) -> AbstractContextManager[None]:
        return self._session_locks.acquire(session_id)

    def _session_tids(self, session_id: str) -> tuple[str, ...]:
        return tuple(
            sorted({row.thread_id for row in self.rows("session", session_id)})
        )

    @contextlib.contextmanager
    def _lock_session_threads(self, session_id: str) -> Generator[None]:
        tids = self._session_tids(session_id)
        with contextlib.ExitStack() as stack:
            while True:
                for tid in tids:
                    stack.enter_context(self._core.thread_lock(tid))
                with self._session_locks.acquire(session_id):
                    current = self._session_tids(session_id)
                    if current == tids:
                        yield
                        return
                stack.close()
                tids = current

    def _ask_renew(self, old: str, sid: str) -> list[str]:
        with self._lock_session_threads(old):
            return self.ask("renew", old, sid)

    def _save(self, fields: Sequence[str]) -> None:
        self._store.save(_rows(fields[1:]), int(fields[0]))

    def _require_allowed(self) -> bool:
        return bool(getattr(self._wake_hint, "require_allowed", False))

    def _needs_allowed(self, tid: str, *, require_allowed: bool = False) -> bool:
        if not (require_allowed or self._require_allowed()):
            return False
        with self._recovery_lock:
            return tid not in self._explicit_wakes

    def _enter_recovery(self) -> None:
        with self._recovery_lock:
            self._recovery_active += 1

    def _leave_recovery(self) -> None:
        with self._recovery_lock:
            self._recovery_active -= 1
            if self._recovery_active == 0:
                self._explicit_wakes.clear()

    @contextlib.contextmanager
    def _log_scope(
        self,
        *,
        pair: tuple[str, str] | None = None,
        require_allowed: bool = False,
    ) -> Generator[None]:
        prev_pair = getattr(self._wake_hint, "pair", None)
        prev_allowed = self._require_allowed()
        self._wake_hint.pair = pair
        self._wake_hint.require_allowed = require_allowed or prev_allowed
        try:
            yield
        finally:
            self._wake_hint.pair = prev_pair
            self._wake_hint.require_allowed = prev_allowed

    def _find_log(
        self, tid: str, project_hint: str | None = None
    ) -> tuple[str, T.ThreadLog] | None:
        require_allowed = self._needs_allowed(tid)
        if project_hint is None:
            hint = getattr(self._wake_hint, "pair", None)
            if hint is not None and hint[0] == tid:
                self._wake_hint.pair = None
                project_hint = hint[1]
        if project_hint is not None and (
            not require_allowed or self._core.is_project_allowed(project_hint)
        ):
            try:
                return project_hint, self._core.thread_log(project_hint, tid)
            except (RuntimeError, FileNotFoundError):
                pass
        if found := self._core.find_thread_by_id(tid, check_allowed=False):
            if require_allowed and not self._core.is_project_allowed(found[0]):
                return None
            return found[0], self._core.thread_log(found[0], tid)
        return None

    def read_log(
        self, tid: str, *, project_hint: str | None = None
    ) -> tuple[str, T.ThreadLog] | None:
        try:
            return self._find_log(tid, project_hint)
        except DISK_ERRS as exc:
            logger.warning("Skipping unreadable log %s: %s", tid, exc)
            return None

    def _load(self) -> list[str]:
        statuses: dict[str, T.ThreadStatus] = {}
        projects: dict[str, str | None] = {}
        readable: set[str] = set()
        is_complete = True
        for project, tid, item in self._core.scan_threads():
            if not tid:
                is_complete = False
                logger.warning("Skipping unreadable project %s: %s", project, item)
            else:
                prev = projects.get(tid, project)
                projects[tid] = project if prev == project else None
                if isinstance(item, Exception):
                    logger.warning("Skipping unreadable thread %s: %s", tid, item)
                    statuses.setdefault(tid, "done")
                else:
                    statuses[tid] = item.status
                    readable.add(tid)
        rows, number, is_saved = self._store.load(is_complete)
        saved_tids = {row.thread_id for row in rows}
        limit = self.runtime.max_turn_files or sys.maxsize
        flags = (not self.runtime.async_turns, is_complete, is_saved)
        old = [field for row in rows for field in _fields(row)]
        found_threads: list[str | int | None] = []
        for tid, status in sorted(statuses.items()):
            if tid in readable and tid not in saved_tids:
                hint = projects.get(tid) if is_complete else None
                found = self.read_log(tid, project_hint=hint)
                length = len(found[1].entries) if found else 0
            else:
                length = 0
            found_threads.extend((tid, status == "done", length))
        if self.ask("load", number, limit, *flags, len(rows), *old, *found_threads) != [
            "ready"
        ]:
            raise ValueError("Malformed subscriptions file: two rows clash")
        return list(statuses)

    def start_recovery(self) -> None:
        self._enter_recovery()
        try:
            for tid in self._threads:
                try:
                    found = self._core.find_thread_by_id(tid, check_allowed=False)
                    if found is None or not self._core.is_project_allowed(found[0]):
                        continue
                except DISK_ERRS as exc:
                    logger.warning("Skipping unreadable thread %s: %s", tid, exc)
                    continue
                with self._log_scope(pair=(tid, found[0]), require_allowed=True):
                    self.wake(tid, strict=False)
        finally:
            self._leave_recovery()

    def _is_idle(self) -> bool:
        try:
            return self.says("idle")
        except RuntimeError:  # The program has stopped, so nothing can begin.
            return True

    def status(self) -> list[str]:
        try:
            return self.ask("status")
        except RuntimeError:
            return ["closed", ""]

    def _mark_closed(self) -> None:
        with contextlib.suppress(RuntimeError):
            self.ask("close")

    def close(self) -> None:
        self.life.close(on_mark=self._mark_closed, after_mark=self._ipc.close)
        self._executor.shutdown(wait=True)
        self._desk.close()

    def _settle(self) -> None:
        with self._cond:
            self.life.wake_if_idle()

    def wake(self, tid: str, *, sync: bool = False, strict: bool = True) -> None:
        """Begin the work that waits in a thread; with `sync`, wait for it and raise its error.

        Raises the error of a log that cannot be read, or only logs it without `strict`.
        """
        if not self._require_allowed():
            with self._recovery_lock:
                if self._recovery_active > 0:
                    self._explicit_wakes.add(tid)
        while owners := groups(self.ask("wake", tid, strict=strict), 2):
            if not sync:
                self._submit(owners, notify=True)
                return
            try:
                futs = self._submit(owners[1:], notify=False)
            except BaseException:
                self.quit(owners[0])
                raise
            error = self._drain(owners[0], notify=False)
            for err in (error, *(fut.exception() or fut.result() for fut in futs)):
                if err is not None:
                    raise err

    def _submit(
        self,
        owners: Sequence[Owner],
        *,
        notify: bool,
        require_allowed: bool | None = None,
    ) -> list[Future[Exception | None]]:
        allowed = (
            self._require_allowed() if require_allowed is None else require_allowed
        )
        futs: list[Future[Exception | None]] = []
        try:
            for owner in owners:
                if allowed:
                    self._enter_recovery()
                try:
                    fut = self._executor.submit(
                        self._drain, owner, notify=notify, require_allowed=allowed
                    )
                except BaseException:
                    if allowed:
                        self._leave_recovery()
                    raise
                if notify:
                    fut.add_done_callback(_log_drain_err)
                futs.append(fut)
        except BaseException:
            for owner in owners[len(futs) :]:
                self.ask("quit", *owner)
            self._settle()
            raise
        return futs

    def quit(self, owner: Owner, *, require_allowed: bool = False) -> None:
        """End the work of `owner`, and let others do what still waits in its threads."""
        try:
            threads = self.ask("quit", *owner)
        finally:
            self._settle()
        with self._log_scope(require_allowed=require_allowed):
            for tid in threads:
                try:
                    self.wake(tid)
                except Exception:
                    logger.warning("Background wake for %s failed", tid, exc_info=True)

    def _pick_and_prepare(
        self,
        owner: Owner,
        first_tid: str,
        prompt: str | None,
        stack: contextlib.ExitStack,
        *,
        require_allowed: bool = False,
    ) -> tuple[list[str], Turn | None]:
        logs: Logs = {}
        # Hold the session's thread locks across pick + file open + token issue so a
        # concurrent post_for cannot acknowledge undelivered files before
        # runtime.turn runs.
        lock_ctx: AbstractContextManager[None] = (
            self._lock_session_threads(owner[1])
            if owner[0] == "session" and not self.runtime.async_turns
            else contextlib.nullcontext()
        )
        with lock_ctx:
            with self._log_scope(require_allowed=require_allowed):
                step = (
                    self.ask("pick", *owner, logs=logs)
                    if prompt is None
                    else self.ask("first", *owner, first_tid, logs=logs, strict=True)
                )
            if step[0] != "turn":
                return step, None
            try:
                return step, self._prepare_turn(step, logs, prompt, stack)
            except Exception as exc:
                raise _PrepFailedError(step[1], exc, self.says("fail", *owner)) from exc

    def _drain(
        self,
        owner: Owner,
        *,
        notify: bool,
        prompt: str | None = None,
        require_allowed: bool = False,
    ) -> Exception | None:
        """Do the work of `owner` step by step, and return the first error.

        With `prompt`, `owner` is a new thread and only its first turn runs here.
        """
        first_tid, error, is_new, is_done = owner[1], None, False, False
        try:
            while True:
                with contextlib.ExitStack() as file_stack:
                    try:
                        step, prepared = self._pick_and_prepare(
                            owner,
                            first_tid,
                            prompt,
                            file_stack,
                            require_allowed=require_allowed,
                        )
                    except _PrepFailedError as exc:
                        logger.warning("Work for %s failed", owner, exc_info=exc.cause)
                        error = error or exc.cause
                        if exc.should_notify and notify:
                            self._notify_failure(
                                exc.tid, require_allowed=require_allowed
                            )
                        if prompt is not None:
                            is_done = True
                            self._submit(
                                (owner,), notify=True, require_allowed=require_allowed
                            )
                            return error
                        continue
                    if step == ["stop"]:
                        is_done = True
                        self._settle()
                        return error
                    try:
                        if step == ["none"]:
                            raise _LostError(
                                f"{first_tid!r} changed before its first turn"
                            )
                        if step[0] == "start":
                            owner, is_new = self._start("claim", step[1]), True
                            continue
                        assert prepared is not None
                        try:
                            try:
                                self.runtime.turn(*prepared)
                            finally:
                                file_stack.close()
                        except T.SessionInvalidError:
                            if is_new or not self.runtime.can_start:
                                raise
                            owner, is_new = self._start("renew", owner[1]), True
                            continue
                        self.ask("finish", *owner)
                        is_new = False
                    except AmbiguousSaveError as exc:
                        logger.warning("Work for %s failed", owner, exc_info=True)
                        is_done = True
                        self._settle()
                        return error or exc
                    except Exception as exc:
                        is_lost = isinstance(exc, _LostError)
                        if not is_lost:
                            logger.warning("Work for %s failed", owner, exc_info=True)
                        if not is_lost or prompt is not None or self.life.closed:
                            error = error or exc
                        if self.says("fail", *owner) and notify and not is_lost:
                            self._notify_failure(
                                step[1], require_allowed=require_allowed
                            )
                if prompt is not None:
                    is_done = True
                    self._submit((owner,), notify=True, require_allowed=require_allowed)
                    return error
        finally:
            try:
                if not is_done:
                    self.quit(owner, require_allowed=require_allowed)
            finally:
                if require_allowed:
                    self._leave_recovery()

    def deliver_prompt(self, tid: str, prompt: str) -> None:
        if error := self._drain(("thread", tid), notify=False, prompt=prompt):
            raise error

    def _start(self, question: str, name: str) -> Owner:
        """Put a new session where `name` was."""
        sid, answer, keep = self.runtime.start(self._sys_prompt), [""], False
        try:
            answer = (
                self._ask_renew(name, sid)
                if question == "renew"
                else self.ask(question, name, sid)
            )
            keep = answer[0] == "given"
        except AmbiguousSaveError:
            keep = True
            raise
        finally:
            if not keep:
                self.runtime.discard(sid)
        if answer == ["in_use"]:
            raise ValueError(f"New session {sid!r} is already in use")
        if answer[0] != "given":
            closed = answer == ["closed"]
            raise _LostError("Router is closed" if closed else f"Lost {name!r}")
        self.show_typing()
        return ("session", sid)

    def _notify_failure(self, tid: str, *, require_allowed: bool = False) -> None:
        try:
            if found := self._core.find_thread_by_id(tid, check_allowed=False):
                if self._needs_allowed(
                    tid, require_allowed=require_allowed
                ) and not self._core.is_project_allowed(found[0]):
                    return
                self._core.notify_by_id(found[0], tid, _FAIL_NOTICE)
        except Exception:
            logger.warning("Posting notice in %s failed", tid, exc_info=True)

    def _prepare_turn(
        self,
        step: Sequence[str],
        logs: Logs,
        prompt: str | None,
        stack: contextlib.ExitStack,
    ) -> Turn:
        tid, sid = step[1:3]
        fresh, renewed, shared = (flag == "1" for flag in step[3:6])
        start, *places = map(int, step[6:])
        project, log = logs[tid]
        batch = [log.entries[place].message for place in places]
        earlier = [e.message for e in log.entries[:start] if not e.deleted]
        text = format_turn_prompt(
            tid,
            log,
            batch,
            earlier[-HISTORY_MESSAGES:] if fresh else (),
            lambda: self._core.other_open_threads(project, tid, self._max_open),
            fresh=fresh,
            multi=shared,
            eager=prompt,
            rebuilt=renewed,
        )
        files = [
            file
            for msg in batch
            if msg.role == "user"
            for file in self._core.open_files(project, tid, msg, stack)
        ]
        token = self._ipc.issue_token(sid)
        stack.callback(self._ipc.revoke_token, token)
        env = {T.ENV_SOCKET: self._ipc.socket_path, T.ENV_TOKEN: token}
        return sid, text, env, files, join_voice_parts([m.voice_part for m in batch])

    def show_typing(self, *, strict: bool = False, retry: bool = False) -> None:
        """Make each typing call that is due; with `strict`, raise the error of a new one."""
        calls = groups(self.ask("signs", retry), 3)
        first: Exception | None = None
        while calls:
            tid, shows, is_new = calls[0]
            is_shown = False
            try:
                if found := self._core.find_thread_by_id(tid):
                    self._core.set_busy_by_id(found[0], tid, shows == "1")
                is_shown = True
            except Exception as exc:
                if strict and is_new == "1":
                    first = first or exc
                else:
                    logger.warning("Showing typing in %s failed", tid, exc_info=True)
            except BaseException:
                for call in calls:
                    while self.ask("told", call[0], False):
                        pass
                self._settle()
                raise
            calls[:1] = groups(self.ask("told", tid, is_shown), 3)
            self._settle()
        if first is not None:
            raise first


def _fields(row: Row) -> tuple[str | int | None, ...]:
    return (
        row.thread_id,
        row.session_id,
        row.as_id,
        row.replay_until + 1,
        row.sub_gen,
        row.fresh,
        row.cur + 1,
    )


def _rows(fields: Sequence[str]) -> list[Row]:
    return [
        Row(
            tid,
            sid or None,
            int(read) - 1,
            fresh == "1",
            author,
            int(number),
            int(begins) - 1,
        )
        for tid, sid, author, begins, number, fresh, read in groups(fields, 7)
    ]
