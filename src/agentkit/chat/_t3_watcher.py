"""Single-threaded T3 Code shell stream watcher for busy state and failure notices."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Self

from agentkit.chat import _t3_client as tc
from agentkit.chat import _t3_failures as tf
from agentkit.chat._router import Router
from agentkit.chat._t3_runtime import T3Runtime
from agentkit.chat._validate import check_seconds

if TYPE_CHECKING:
    from websockets.sync.client import ClientConnection

_TAG = "orchestration.subscribeShell"
logger = logging.getLogger("agentkit.chat.t3code")
_OPTS: dict[str, Any] = {
    "requestCompletionMarker": True,
    "omitIdleSubagents": True,
    "omitOlderSettled": True,
    "omitIdleSubagentParents": True,
}


class T3FailureWatcher:
    """Watch T3 Code's shell stream and notify chat threads on settled run failures."""

    def __init__(
        self,
        router: Router,
        runtime: T3Runtime,
        *,
        settle_delay: float = 40.0,
        reconnect_delays: Sequence[float] = (1.0, 3.0, 5.0, 15.0),
    ) -> None:
        self._tracker = tf.FailureTracker(
            settle_delay, datetime.now(UTC) - timedelta(seconds=60)
        )
        self._reconnect_delays = tuple(
            check_seconds(delay, "reconnect_delays", allow_zero=True)
            for delay in reconnect_delays
        )
        if not self._reconnect_delays:
            raise ValueError("reconnect_delays must not be empty")
        self._router, self._runtime = router, runtime
        self._stop, self._ws_lock = threading.Event(), threading.Lock()
        self._ws: ClientConnection | None = None
        self._healthy = False
        self._thread = threading.Thread(
            target=self._run, name="agentkit-chat-t3-failure-watcher", daemon=True
        )
        self._runtime.attach_watcher(self)
        try:
            self._thread.start()
        except BaseException:
            self._runtime.detach_watcher(self)
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._stop.set()
        with self._ws_lock:
            ws = self._ws
        if ws is not None:
            ws.close()
        if self._thread is not threading.current_thread():
            self._thread.join()

    def _run(self) -> None:
        from websockets.exceptions import WebSocketException

        attempt = 0
        try:
            while not self._stop.is_set():
                self._tracker.synced = self._healthy = False
                resub = oversize = False
                try:
                    resub = self._subscribe()
                except (OSError, RuntimeError, WebSocketException) as exc:
                    oversize = isinstance(
                        exc, tc._OversizeT3Error
                    ) or 1009 in tc._ws_close_codes(exc)
                    if not self._stop.is_set():
                        err = (
                            str(exc)
                            if isinstance(exc, RuntimeError)
                            else tc._ws_error_detail(exc)[0]
                        )
                        if oversize:
                            msg = "T3 failure watcher closed with WS 1009 (%s; client max_size=%d bytes); retrying in %.0fs"
                            logger.error(
                                msg, err, tc._WS_MAX_BYTES, tc._OVERSIZE_RETRY_DELAY
                            )
                        else:
                            logger.warning("T3 failure watcher disconnected: %s", err)
                if self._healthy:
                    attempt = 0
                if resub:
                    continue
                if self._stop.is_set():
                    break
                self._runtime.detach_watcher(self)
                for sid in self._tracker.on_disconnect():
                    self._emit_busy(sid, False)
                if oversize:
                    self._tracker.last_seq, delay = None, tc._OVERSIZE_RETRY_DELAY
                else:
                    delay = self._reconnect_delays[
                        min(attempt, len(self._reconnect_delays) - 1)
                    ]
                    attempt += 1
                self._stop.wait(delay)
        finally:
            self._runtime.detach_watcher(self)
            for sid in self._tracker.on_disconnect():
                self._emit_busy(sid, False)

    def _subscribe(self) -> bool:
        ws = self._runtime.client.connect()
        with self._ws_lock:
            if self._stop.is_set():
                ws.close()
                return False
            self._ws = ws
        try:
            with ws:
                return self._stream(ws)
        finally:
            with self._ws_lock:
                self._ws = None

    def _stream(self, ws: ClientConnection) -> bool:
        rid, seq = uuid.uuid4().hex, self._tracker.last_seq
        pay = dict(_OPTS) if seq is None else {**_OPTS, "afterSequence": seq}
        req = {"_tag": "Request", "id": rid, "tag": _TAG, "payload": pay, "headers": []}
        self._runtime.attach_watcher(self, observed_seq=seq)
        ws.send(json.dumps(req))
        ack = json.dumps({"_tag": "Ack", "requestId": rid})
        while not self._stop.is_set():
            try:
                raw = ws.recv(timeout=self._tracker.poll_timeout(time.monotonic()))
            except TimeoutError:
                self._fire_due()
                continue
            try:
                dec = json.loads(raw)
            except ValueError as exc:
                raise RuntimeError(f"T3 {_TAG} sent a malformed frame") from exc
            for f in dec if isinstance(dec, list) else [dec]:
                kind = f.get("_tag") if isinstance(f, dict) else None
                if kind == "Ping":
                    ws.send(tc._PONG)
                elif kind == "Chunk" and f.get("requestId") == rid:
                    for item in (
                        f.get("values") if isinstance(f.get("values"), list) else ()
                    ):
                        if self._apply_item(item, raw, seq is not None):
                            return True
                    ws.send(ack)
                elif kind in ("Exit", "Defect", "ClientProtocolError"):
                    raise RuntimeError(f"T3 {_TAG} ended: {kind}")
            self._fire_due()
        return False

    def _apply_item(self, item: object, raw: str | bytes, resumed: bool) -> bool:
        eff = self._tracker.handle_item(
            item, time.monotonic(), self._subscribed_rows, resumed=resumed
        )
        if eff.authoritative_snapshot:
            self._healthy = True
            sz = len(raw.encode()) if isinstance(raw, str) else len(raw)
            if sz > tc._WS_MAX_BYTES // 4:
                msg = "T3 shell snapshot frame is large: %d bytes (limit %d bytes)"
                logger.warning(msg, sz, tc._WS_MAX_BYTES)
        for sid, busy in eff.busy_updates:
            self._emit_busy(sid, busy)
        if eff.snapshot_seq is not None:
            self._runtime.note_shell_snapshot(eff.snapshot_seq)
        elif eff.thread_seq is not None:
            self._runtime.note_shell_thread(*eff.thread_seq)
        if eff.reconcile_typing:
            self._healthy = True
            try:
                self._router.reconcile_stale_typing()
            except Exception:
                logger.warning("T3 stale typing reconcile failed", exc_info=True)
        return eff.resubscribe

    def _fire_due(self) -> None:
        tr, warn = self._tracker, "T3 failure notice for thread %s failed"
        for sid, entry in tr.pop_due(time.monotonic()):
            if self._stop.is_set():
                return
            try:
                res = tr.resolve_due(sid, entry, self._subscribed_rows(sid))
            except Exception:
                logger.warning(warn, sid, exc_info=True)
                tr.retry_or_remember(sid, entry, (), time.monotonic())
                continue
            if not res:
                continue
            failed: list[tf.SubRow] = []
            for tid, gen in res[1]:
                if self._stop.is_set():
                    return
                try:
                    self._router.notify_session(sid, res[0], thread_ids=(tid,))
                    tr.mark_delivered(sid, tid, gen, entry)
                except Exception:
                    logger.warning(warn, sid, exc_info=True)
                    failed.append((tid, gen))
            if failed:
                tr.retry_or_remember(sid, entry, failed, time.monotonic())

    def _subscribed_rows(self, sid: str) -> frozenset[tf.SubRow]:
        return frozenset(
            (r.thread_id, r.sub_gen)
            for r in self._router._membership_rows("session", sid)
        )

    def _emit_busy(self, sid: str, busy: bool) -> None:
        try:
            self._router.set_session_busy(sid, busy)
        except Exception:
            logger.warning("T3 busy update for thread %s failed", sid, exc_info=True)
