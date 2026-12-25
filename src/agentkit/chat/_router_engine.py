"""Spec A v2 delivery engine: sole owner of `mu`, executor, `drain`, `deliver_prompt`."""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Callable, Generator, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from agentkit.chat import _router_automaton as ra
from agentkit.chat import _types as T
from agentkit.chat._core import Core
from agentkit.chat._ipc import IPCServer
from agentkit.chat._lifecycle import Lifecycle
from agentkit.chat._prompts import format_turn_prompt
from agentkit.chat._router_store import RouterStore, load_automaton
from agentkit.chat._runtime_port import RuntimePort

logger = logging.getLogger(__name__)
_EMPTY = T.ThreadLog()
_FAIL_NOTICE = "Failed to dispatch message to runtime."
_READ_ERRS = (OSError, ValueError, TypeError, RuntimeError)


def _log_drain_err(fut: Future[Exception | None]) -> None:
    if not fut.cancelled() and (exc := fut.exception()) is not None:
        logger.error("Unhandled background drain error", exc_info=exc)


def post_check_anchor(row: ra.Row, exp: str, log: T.ThreadLog) -> str:
    if not exp or (pp := log.pos(exp)) is None:
        return exp
    if log.entries[pp].message.author_id == row.as_id and row.cur < pp:
        if 0 <= row.cur < len(log.entries):
            return log.entries[row.cur].message.id
        return ""
    return exp


def post_cursor_pos(
    row: ra.Row, exp: str, mid_pos: int, log: T.ThreadLog
) -> int | None:
    ep = log.pos(exp) if exp else -1
    if ep is None:
        return None
    own = bool(exp) and log.entries[ep].message.author_id == row.as_id
    base = row.cur if own else ep
    passive = any(
        not e.deleted and e.message.role == "user" and not e.message.addressed
        for e in log.entries[max(0, base + 1) : mid_pos]
    )
    pos = base if passive else mid_pos
    for i in range(max(0, row.cur + 1), pos + 1):
        e = log.entries[i]
        if not e.deleted and e.message.role == "user" and e.message.files:
            return i - 1
    return pos


class DeliveryEngine:
    """Sole owner of lock `mu`, `RouterAutomaton`, `RouterStore`, and worker executor."""

    def __init__(
        self,
        core: Core,
        runtime: T.Runtime,
        data_dir: str | Path,
        system_prompt: str,
        max_open_threads: int | None,
        dispatch_command: Callable[[str | None, str, dict[str, Any]], dict[str, Any]],
        on_typing: Callable[[Iterable[str]], None],
    ) -> None:
        self._core, self._on_typing = core, on_typing
        self.runtime = RuntimePort(runtime)
        self._sys_prompt, self._max_open = system_prompt, max_open_threads
        self._store, self.lock = RouterStore(data_dir), threading.Lock()
        self._cond = threading.Condition(self.lock)
        self._seq, self._order, self._rewake = 0, {}, set()
        self.auto, self._startup_due = load_automaton(
            self._store,
            core.scan_threads,
            core.thread_log,
            max_turn_files=self.runtime.max_turn_files,
        )
        self.life = Lifecycle(self._cond, "Router", idle=self.auto.is_idle)
        self._ipc = IPCServer(dispatch_command)
        self._executor = ThreadPoolExecutor(
            32, thread_name_prefix="agentkit-chat-router"
        )

    def start_recovery(self) -> None:
        due, self._startup_due = self._startup_due, ()
        for tid in due:
            if self._core.find_thread_by_id(tid, check_allowed=True) is not None:
                self.wake(tid, sync=False)

    def persist_locked(self) -> None:
        self._store.save(self.auto.all_rows(), self.auto.next_sub_gen)

    def note_ingest_locked(self, tid: str) -> None:
        if tid not in self._order:
            self._seq += 1
            self._order[tid] = self._seq

    @contextlib.contextmanager
    def reserve_sub(self, sid: str | None, *, unique: bool = False) -> Generator[None]:
        if sid is None:
            yield
            return
        with self.lock:
            if unique and not self.auto.can_bind_new(sid):
                raise ValueError(f"session_id already bound: {sid!r}")
            self.auto.adjust_opening_sub(sid, 1)
        try:
            yield
        finally:
            with self.lock:
                self.auto.adjust_opening_sub(sid, -1)

    def _idle_locked(self) -> None:
        if self.auto.is_idle():
            self._order.clear()
            self._rewake.clear()
        self.life.wake_if_idle()

    def close(self) -> None:
        def _mark() -> None:
            self.auto.mark_closed()
            self._order.clear()
            self._rewake.clear()

        self.life.close(on_mark=_mark, after_mark=self._ipc.close)
        self._executor.shutdown(wait=True)

    def wake(self, tid: str, *, sync: bool = False) -> None:
        if (found := self._core.find_thread_by_id(tid, check_allowed=False)) is None:
            return
        log = self._core.thread_log(found[0], tid)
        with self.lock:
            cands = [r.token for r in self.auto.rows_for_thread(tid)] + [("spawn", tid)]
            self._rewake.update(t for t in cands if t in self.auto.busy)
            if not (to_run := self.auto.plan_wake(tid, log)):
                self._idle_locked()
                return
        if not sync:
            self._submit(to_run)
            return
        futs: list[Future[Exception | None]] = []
        try:
            for t in to_run[1:]:
                futs.append(self._executor.submit(self._drain, t, False, True))
        except BaseException:
            self.release((to_run[0], *to_run[1 + len(futs) :]))
            raise
        err: Exception | None = None
        try:
            err = self._drain(to_run[0], False, True)
        finally:
            for fut in futs:
                try:
                    res = fut.result()
                    if err is None:
                        err = res
                except Exception as exc:
                    logger.warning("Sibling drain failed", exc_info=True)
                    if err is None:
                        err = exc
        if err is not None:
            raise err

    def _commit_locked(
        self,
        snap: ra.DurableSnapshot,
        drop: Sequence[ra.Token],
        dropped: list[bool],
    ) -> None:
        try:
            self.persist_locked()
        except BaseException:
            self.auto.restore_durable(snap)
            self.auto.release_busy(drop)
            self._idle_locked()
            dropped.append(True)
            raise

    def _claim_spawn(
        self, tid: str, log: T.ThreadLog | None, dropped: list[bool]
    ) -> tuple[str | None, bool]:
        sid, keep = self.runtime.start(self._sys_prompt), False
        try:
            with self.lock:
                snap = self.auto.snapshot_durable()
                try:
                    claimed = self.auto.claim_spawn(tid, sid, log)
                except ValueError:
                    self._idle_locked()
                    dropped.append(True)
                    raise
                closed = self.auto.closed
                if claimed is None:
                    self._idle_locked()
                else:
                    self._commit_locked(snap, (claimed, ("spawn", tid)), dropped)
                    keep = True
        finally:
            if not keep:
                self.runtime.discard(sid)
        if claimed is not None:
            self._on_typing((tid,))
            return claimed, False
        self._wake_all((tid,))
        return None, closed

    def _rebuild(
        self,
        old_sid: str,
        prompt_tid: str | None = None,
        *,
        dropped: list[bool],
    ) -> ra.RebuildOutcome | None:
        with self.lock:
            if not self.auto.can_rebuild(old_sid):
                self._idle_locked()
                return None
        s2, keep = self.runtime.start(self._sys_prompt), False
        try:
            while True:
                logs = self._token_logs(old_sid)[1] if prompt_tid is not None else None
                with self.lock:
                    if prompt_tid is not None and old_sid in self._rewake:
                        continue
                    snap = self.auto.snapshot_durable()
                    try:
                        out = self.auto.finish_rebuild(
                            old_sid, s2, prompt_tid=prompt_tid, logs=logs
                        )
                    except ValueError:
                        self._idle_locked()
                        dropped.append(True)
                        raise
                    if out.new_token is not None:
                        self._commit_locked(snap, (out.new_token, old_sid), dropped)
                        keep = True
                    drop = prompt_tid is not None and not (
                        out.retry or out.handoff_drain
                    )
                    if out.new_token is None or drop:
                        self._idle_locked()
                    break
        finally:
            if not keep:
                self.runtime.discard(s2)
        if out.new_token is None:
            return None
        if out.renamed_threads:
            self._on_typing(out.renamed_threads)
        return out

    def deliver_prompt(self, project: str, tid: str, prompt: str) -> None:
        tok: ra.Token = ("spawn", tid)
        handed, ok, dropped = False, False, []
        try:
            claimed, _ = self._claim_spawn(tid, None, dropped)
            if claimed is None:
                handed = True
                raise RuntimeError(f"Thread {tid!r} claimed before prompt started")
            tok, rebuilt = claimed, False
            while True:
                assert isinstance(tok, str)
                _, logs = self._token_logs(tok)
                with self.lock:
                    if tok in self._rewake:
                        continue
                    step, more = self.auto.prompt_prepare_turn(tid, tok, logs)
                    multi = len(self.auto.rows_for_session(tok)) > 1
                    if step is None:
                        handed = True
                        if not more:
                            self._idle_locked()
                if step is None:
                    if more:
                        self._submit((tok,))
                    self._wake_all((tid,))
                    raise RuntimeError(f"Session {tok!r} left {tid!r} before prompt")
                try:
                    log = logs.get(tid, _EMPTY)
                    self._exec(project, log, step, tok, multi, rebuilt, prompt)
                except T.SessionInvalidError:
                    if rebuilt or not self.runtime.can_start:
                        raise
                    rebuilt, out = True, self._rebuild(tok, tid, dropped=dropped)
                    if out is None or not out.retry:
                        handed = True
                        if out and out.handoff_drain and out.new_token:
                            self._submit((out.new_token,))
                        self._wake_all((tid,))
                        raise RuntimeError(f"Prompt rebuild lost {tid!r}") from None
                    assert out.new_token is not None
                    tok = out.new_token
                    continue
                end = step.batch_end_pos if step.batch else step.row.cur
                self._advance(project, tid, tok, end)
                ok = True
                return
        finally:
            if dropped:
                with self.lock:
                    wakes = (
                        (tid,)
                        if isinstance(tok, tuple)
                        else tuple(r.thread_id for r in self.auto.rows_for_session(tok))
                    )
                self._wake_all(wakes)
            elif not handed:
                if isinstance(tok, tuple):
                    self.release((tok,))
                    self._wake_all((tid,))
                else:
                    self._handoff(tok, None if ok else tid)

    def _drain(self, tok: ra.Token, notify: bool, ret: bool) -> Exception | None:
        handed, rebuilt, rb_tid, err, dropped = False, False, None, None, []
        try:
            while True:
                projs, logs = self._token_logs(tok)
                with self.lock:
                    if tok in self._rewake:
                        continue
                    if (
                        step := self.auto.pick_drain_step(tok, logs, self._order)
                    ) is None:
                        self._idle_locked()
                        handed = True
                        return err
                    multi = (
                        isinstance(tok, str)
                        and len(self.auto.rows_for_session(tok)) > 1
                    )
                tid, proj = step.row.thread_id, projs[step.row.thread_id]
                if step.kind == "spawn":
                    try:
                        claimed, closed = self._claim_spawn(
                            tid, self._load_log(proj, tid), dropped
                        )
                    except Exception as exc:
                        logger.warning("Spawn for %s failed", tid, exc_info=True)
                        err = err or (exc if ret else None)
                        self._fail_step(proj, step, tok, notify, still=not dropped)
                        if dropped:
                            handed = True
                            return err
                        continue
                    if claimed is not None:
                        tok, rebuilt = claimed, True
                        continue
                    handed = True
                    return err or (
                        RuntimeError("Router is closed") if ret and closed else None
                    )
                assert isinstance(tok, str)
                try:
                    self._exec(
                        proj, logs[tid], step, tok, multi, rebuilt and rb_tid == tid
                    )
                except Exception as exc:
                    if not (
                        isinstance(exc, T.SessionInvalidError)
                        and not rebuilt
                        and self.runtime.can_start
                    ):
                        logger.warning("Turn for %s failed", tid, exc_info=True)
                        err = err or (exc if ret else None)
                        self._fail_step(proj, step, tok, notify, still=True)
                        continue
                    try:
                        out = self._rebuild(tok, dropped=dropped)
                    except Exception as rb_exc:
                        logger.warning("Rebuild for %s failed", tid, exc_info=True)
                        err = err or (rb_exc if ret else None)
                        self._fail_step(proj, step, tok, notify, still=not dropped)
                        if dropped:
                            handed = True
                            return err
                        continue
                    if out is None or out.new_token is None:
                        handed, closed = True, self.auto.closed
                        if not closed:
                            self._wake_all((tid,))
                        return err or (
                            RuntimeError("Router is closed") if ret and closed else None
                        )
                    tok, rebuilt, rb_tid = out.new_token, True, tid
                    continue
                self._advance(proj, tid, tok, step.batch_end_pos)
                rebuilt, rb_tid = False, None
        finally:
            if not handed and not dropped:
                self.release((tok,))

    def _advance(self, proj: str, tid: str, sid: str, end: int) -> None:
        post_log = self._load_log(proj, tid)
        with self.lock:
            if self.auto.advance_cursor(tid, sid, end, post_log, turn_ok=True):
                self.persist_locked()

    def _fail_step(
        self, proj: str, st: ra.DrainStep, tok: ra.Token, notify: bool, *, still: bool
    ) -> None:
        tid = st.row.thread_id
        with self.lock:
            exists = self.auto.mark_failed(tid, st.row.session_id, st.sig_snap)
            wakes: tuple[str, ...] = ()
            if not still:
                wakes = (
                    (tid,)
                    if isinstance(tok, tuple)
                    else tuple(r.thread_id for r in self.auto.rows_for_session(tok))
                )
        if notify and exists:
            try:
                self._core.notify_by_id(proj, tid, _FAIL_NOTICE)
            except Exception:
                logger.warning("Posting notice in %s failed", tid, exc_info=True)
        if not still:
            self._wake_all(wakes)

    def _handoff(self, tok: ra.Token, tid: str | None = None) -> None:
        more = False
        while True:
            _, logs = self._token_logs(tok)
            with self.lock:
                if tok in self._rewake:
                    continue
                if not (more := self.auto.handoff_or_drop(tok, logs)):
                    self._idle_locked()
                break
        if more:
            self._submit((tok,))
        if tid is not None:
            self._wake_all((tid,))

    def release(self, tokens: Sequence[ra.Token]) -> None:
        with self.lock:
            if self.auto.release_busy(tokens):
                self._idle_locked()

    def _submit(self, tokens: Sequence[ra.Token]) -> None:
        sent = 0
        try:
            for tok in tokens:
                fut = self._executor.submit(self._drain, tok, True, False)
                fut.add_done_callback(_log_drain_err)
                sent += 1
        except BaseException:
            self.release(tokens[sent:])
            raise

    def _wake_all(self, tids: Iterable[str]) -> None:
        for tid in dict.fromkeys(tids):
            try:
                self.wake(tid, sync=False)
            except Exception:
                logger.warning("Background wake for %s failed", tid, exc_info=True)

    def _exec(
        self,
        proj: str,
        log: T.ThreadLog,
        st: ra.DrainStep,
        sid: str,
        multi: bool,
        rebuilt: bool,
        eager: str | None = None,
    ) -> None:
        tid = st.row.thread_id
        other = lambda: self._core.other_open_threads(proj, tid, self._max_open)
        prompt = format_turn_prompt(
            tid,
            log,
            st.batch,
            st.earlier_snap,
            other,
            fresh=st.row.fresh,
            multi=multi,
            eager=eager,
            rebuilt=rebuilt,
        )
        token = self._ipc.issue_token(sid)
        env = {T.ENV_SOCKET: self._ipc.socket_path, T.ENV_TOKEN: token}
        try:
            with contextlib.ExitStack() as stack:
                files = [
                    file
                    for m in st.batch
                    if m.role == "user"
                    for file in self._core.open_files(proj, tid, m, stack)
                ]
                self.runtime.turn(sid, prompt, env, files)
        finally:
            self._ipc.revoke_token(token)

    def _load_log(self, proj: str, tid: str) -> T.ThreadLog:
        try:
            return self._core.thread_log(proj, tid)
        except _READ_ERRS as exc:
            logger.warning("Skipping unreadable log %s/%s: %s", proj, tid, exc)
            return _EMPTY

    def _token_logs(
        self, tok: ra.Token
    ) -> tuple[dict[str, str], dict[str, T.ThreadLog]]:
        with self.lock:
            self._rewake.discard(tok)
            if isinstance(tok, tuple):
                tids = (tok[1],) if self.auto.row_for(tok[1], None) is not None else ()
            else:
                tids = tuple(r.thread_id for r in self.auto.rows_for_session(tok))
        projs, logs = {}, {}
        for tid in tids:
            try:
                if f := self._core.find_thread_by_id(tid, check_allowed=False):
                    projs[tid], logs[tid] = f[0], self._core.thread_log(f[0], tid)
            except _READ_ERRS as exc:
                logger.warning("Skipping unreadable log %s: %s", tid, exc)
        return projs, logs
