"""Async WebSocket client for the WeCom AI Bot long-connection gateway."""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import contextlib
import hashlib
import json
import logging
import math
import threading
import uuid
from collections.abc import Callable
from typing import Any

from agentkit.chat._types import DeliveryUnknown
from agentkit.chat._wecom_wire import (
    DEFAULT_HEARTBEAT_INTERVAL,
    DEFAULT_SEND_TIMEOUT,
    DEFAULT_WS_URL,
    MAX_UPLOAD_CHUNKS,
    UPLOAD_CHUNK_BYTES,
    classify_media_type,
)

logger = logging.getLogger("agentkit.chat.wecom")

CMD_SUBSCRIBE = "aibot_subscribe"
CMD_PING = "ping"
CMD_MSG_CALLBACK = "aibot_msg_callback"
CMD_EVENT_CALLBACK = "aibot_event_callback"
CMD_SEND_MSG = "aibot_send_msg"
CMD_UPLOAD_INIT = "aibot_upload_media_init"
CMD_UPLOAD_CHUNK = "aibot_upload_media_chunk"
CMD_UPLOAD_FINISH = "aibot_upload_media_finish"


class WeComApiError(RuntimeError):
    """Non-zero `errcode` returned by the WeCom long-connection gateway."""

    def __init__(self, cmd: str, errcode: int, errmsg: str) -> None:
        self.cmd = cmd
        self.errcode = errcode
        self.errmsg = errmsg
        super().__init__(f"WeCom {cmd} failed (errcode={errcode}): {errmsg}")


class WeComWSClient:
    """Thread-safe long-connection client for WeCom AI Bot WebSocket RPC and events."""

    def __init__(
        self,
        *,
        bot_id: str,
        secret: str,
        ws_url: str = DEFAULT_WS_URL,
        heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
        send_timeout: float = DEFAULT_SEND_TIMEOUT,
        reconnect_base_delay: float = 1.0,
        reconnect_max_delay: float = 30.0,
        on_message: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._bot_id = bot_id
        self._secret = secret
        self._ws_url = ws_url
        self._heartbeat_interval = heartbeat_interval
        self._send_timeout = send_timeout
        self._reconnect_base = reconnect_base_delay
        self._reconnect_max = reconnect_max_delay
        self._on_message = on_message

        self._state_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ws: Any = None
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._stop_event = threading.Event()
        self._async_stop: asyncio.Event | None = None
        self._ready_event = threading.Event()
        self._authenticated_once = False

    def set_on_message(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """Set callback invoked for each `aibot_msg_callback` frame."""
        self._on_message = callback

    def wait_ready(self, timeout: float = 15.0) -> bool:
        """Block until the first `aibot_subscribe` succeeds or `timeout` elapses."""
        return self._ready_event.wait(timeout)

    def stop(self) -> None:
        """Request shutdown and close any live WebSocket connection."""
        self._stop_event.set()
        with self._state_lock:
            loop = self._loop
            async_stop = self._async_stop
            ws = self._ws
        if loop is not None and not loop.is_closed():
            if async_stop is not None:
                loop.call_soon_threadsafe(async_stop.set)
            if ws is not None:
                loop.call_soon_threadsafe(
                    lambda sock=ws: asyncio.ensure_future(sock.close())
                )

    def run_forever(self) -> None:
        """Run the WebSocket connection and reconnect loop until `stop()`."""
        asyncio.run(self._run_loop())

    async def _run_loop(self) -> None:
        from websockets.asyncio.client import connect
        from websockets.exceptions import WebSocketException

        loop = asyncio.get_running_loop()
        async_stop = asyncio.Event()
        with self._state_lock:
            self._loop = loop
            self._async_stop = async_stop
        if self._stop_event.is_set():
            async_stop.set()

        attempt = 0
        try:
            while not self._stop_event.is_set():
                try:
                    async with connect(
                        self._ws_url,
                        open_timeout=self._send_timeout,
                        close_timeout=5.0,
                        ping_interval=None,
                    ) as ws:
                        await self._session(ws)
                        attempt = 0
                except WeComApiError:
                    if not self._authenticated_once:
                        raise
                    attempt += 1
                    logger.exception("WeCom auth error after prior session; retrying")
                except (OSError, RuntimeError, WebSocketException) as exc:
                    if self._stop_event.is_set():
                        break
                    attempt += 1
                    logger.warning(
                        "WeCom connection error (attempt %d): %s", attempt, exc
                    )
                finally:
                    self._clear_connection()
                if self._stop_event.is_set():
                    break
                delay = min(
                    self._reconnect_base * (2 ** min(attempt - 1, 5)),
                    self._reconnect_max,
                )
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(async_stop.wait(), timeout=delay)
        finally:
            self._clear_connection()
            with self._state_lock:
                self._loop = None
                self._async_stop = None

    def _clear_connection(self) -> None:
        with self._state_lock:
            self._ws = None
            pending = list(self._pending.values())
            self._pending.clear()
        for fut in pending:
            if not fut.done():
                fut.set_exception(ConnectionError("WeCom WebSocket disconnected"))

    async def _session(self, ws: Any) -> None:
        reader = asyncio.create_task(self._read_frames(ws))
        heartbeat: asyncio.Task[None] | None = None
        try:
            await self._rpc(
                ws,
                CMD_SUBSCRIBE,
                {"bot_id": self._bot_id, "secret": self._secret},
                timeout=self._send_timeout,
            )
            with self._state_lock:
                self._ws = ws
            self._authenticated_once = True
            self._ready_event.set()
            logger.info("WeCom long connection subscribed")
            heartbeat = asyncio.create_task(self._heartbeat_loop(ws))
            await reader
        finally:
            if heartbeat is not None:
                heartbeat.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await heartbeat
            if not reader.done():
                reader.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reader

    async def _heartbeat_loop(self, ws: Any) -> None:
        from websockets.exceptions import WebSocketException

        missed = 0
        while not self._stop_event.is_set():
            await asyncio.sleep(self._heartbeat_interval)
            if self._stop_event.is_set():
                return
            try:
                await self._rpc(ws, CMD_PING, None, timeout=self._send_timeout)
                missed = 0
            except (OSError, RuntimeError, WebSocketException) as exc:
                missed += 1
                logger.warning("WeCom heartbeat failed (%d/2): %s", missed, exc)
                if missed >= 2:
                    await ws.close()
                    return

    async def _read_frames(self, ws: Any) -> None:
        async for raw in ws:
            text = (
                raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
            )
            try:
                frame = json.loads(text)
            except json.JSONDecodeError:
                logger.warning("Ignoring non-JSON WeCom frame")
                continue
            if not isinstance(frame, dict):
                continue
            cmd = frame.get("cmd")
            headers = frame.get("headers")
            req_id = headers.get("req_id") if isinstance(headers, dict) else None
            if isinstance(req_id, str) and not cmd:
                fut = self._pending.pop(req_id, None)
                if fut is not None and not fut.done():
                    fut.set_result(frame)
                continue
            if cmd == CMD_MSG_CALLBACK:
                if self._on_message is not None:
                    self._on_message(frame)
            elif cmd == CMD_EVENT_CALLBACK:
                body = frame.get("body")
                ev = body.get("event") if isinstance(body, dict) else None
                ev_type = ev.get("eventtype") if isinstance(ev, dict) else None
                logger.info("WeCom event callback: %s", ev_type)
                if ev_type == "disconnected_event":
                    logger.error(
                        "WeCom connection displaced by another client; stopping without reconnecting"
                    )
                    self._stop_event.set()
                    await ws.close()
                    return

    async def _rpc(
        self,
        ws: Any,
        cmd: str,
        body: dict[str, Any] | None,
        *,
        timeout: float,
        is_delivery: bool = False,
    ) -> dict[str, Any]:
        from websockets.exceptions import WebSocketException

        req_id = f"{cmd}_{uuid.uuid4().hex[:12]}"
        payload: dict[str, Any] = {"cmd": cmd, "headers": {"req_id": req_id}}
        if body is not None:
            payload["body"] = body
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = fut
        try:
            await asyncio.wait_for(
                ws.send(json.dumps(payload, ensure_ascii=False)), timeout=timeout
            )
        except TimeoutError as exc:
            self._pending.pop(req_id, None)
            with contextlib.suppress(Exception):
                await ws.close()
            err = TimeoutError(f"WeCom {cmd} timed out writing to WebSocket")
            if is_delivery:
                raise DeliveryUnknown(err) from exc
            raise err from exc
        except (ConnectionError, WebSocketException) as exc:
            self._pending.pop(req_id, None)
            if is_delivery:
                raise DeliveryUnknown(exc) from exc
            raise
        except Exception:
            self._pending.pop(req_id, None)
            raise
        try:
            reply = await asyncio.wait_for(fut, timeout=timeout)
        except TimeoutError as exc:
            self._pending.pop(req_id, None)
            err = TimeoutError(f"WeCom {cmd} timed out waiting for ack")
            if is_delivery:
                raise DeliveryUnknown(err) from exc
            raise err from exc
        except ConnectionError as exc:
            if is_delivery:
                raise DeliveryUnknown(exc) from exc
            raise
        errcode = reply.get("errcode", 0)
        if errcode != 0:
            raise WeComApiError(cmd, int(errcode), str(reply.get("errmsg", "")))
        return reply

    def _call_sync(
        self,
        cmd: str,
        body: dict[str, Any],
        *,
        timeout: float | None = None,
        is_delivery: bool = False,
    ) -> dict[str, Any]:
        with self._state_lock:
            loop = self._loop
            ws = self._ws
        if loop is None or ws is None or loop.is_closed():
            raise RuntimeError("WeCom WebSocket is not connected")
        wait = self._send_timeout if timeout is None else timeout
        fut = asyncio.run_coroutine_threadsafe(
            self._rpc(ws, cmd, body, timeout=wait, is_delivery=is_delivery), loop
        )
        try:
            return fut.result(timeout=wait + 5.0)
        except concurrent.futures.TimeoutError as exc:
            fut.cancel()
            if not loop.is_closed():
                loop.call_soon_threadsafe(
                    lambda sock=ws: asyncio.ensure_future(sock.close())
                )
            err = TimeoutError(f"WeCom {cmd} timed out waiting for event loop")
            if is_delivery:
                raise DeliveryUnknown(err) from exc
            raise err from exc

    def send_markdown(self, chatid: str, content: str) -> str:
        """Send a markdown message via `aibot_send_msg` and return its `req_id`."""
        reply = self._call_sync(
            CMD_SEND_MSG,
            {
                "chatid": chatid,
                "msgtype": "markdown",
                "markdown": {"content": content},
            },
            is_delivery=True,
        )
        headers = reply.get("headers")
        if isinstance(headers, dict) and isinstance(headers.get("req_id"), str):
            return headers["req_id"]
        return ""

    def upload_and_send_media(self, chatid: str, filename: str, data: bytes) -> str:
        """Upload media in chunks over WebSocket and send it to `chatid`."""
        if not data:
            raise ValueError(f"cannot upload empty attachment {filename!r}")
        total_size = len(data)
        total_chunks = math.ceil(total_size / UPLOAD_CHUNK_BYTES)
        if total_chunks > MAX_UPLOAD_CHUNKS:
            raise ValueError(
                f"attachment {filename!r} exceeds WeCom chunk limit ({total_chunks} > {MAX_UPLOAD_CHUNKS})"
            )
        media_type = classify_media_type(filename)
        md5_hex = hashlib.md5(data).hexdigest()
        init_reply = self._call_sync(
            CMD_UPLOAD_INIT,
            {
                "type": media_type,
                "filename": filename,
                "total_size": total_size,
                "total_chunks": total_chunks,
                "md5": md5_hex,
            },
        )
        init_body = init_reply.get("body")
        upload_id = init_body.get("upload_id") if isinstance(init_body, dict) else None
        if not isinstance(upload_id, str) or not upload_id:
            raise RuntimeError(f"WeCom upload init missing upload_id: {init_reply}")
        for idx in range(total_chunks):
            start = idx * UPLOAD_CHUNK_BYTES
            chunk = data[start : start + UPLOAD_CHUNK_BYTES]
            self._call_sync(
                CMD_UPLOAD_CHUNK,
                {
                    "upload_id": upload_id,
                    "chunk_index": idx,
                    "base64_data": base64.b64encode(chunk).decode("ascii"),
                },
            )
        finish_reply = self._call_sync(CMD_UPLOAD_FINISH, {"upload_id": upload_id})
        finish_body = finish_reply.get("body")
        media_id = (
            finish_body.get("media_id") if isinstance(finish_body, dict) else None
        )
        if not isinstance(media_id, str) or not media_id:
            raise RuntimeError(f"WeCom upload finish missing media_id: {finish_reply}")
        send_reply = self._call_sync(
            CMD_SEND_MSG,
            {
                "chatid": chatid,
                "msgtype": media_type,
                media_type: {"media_id": media_id},
            },
            is_delivery=True,
        )
        headers = send_reply.get("headers")
        if isinstance(headers, dict) and isinstance(headers.get("req_id"), str):
            return headers["req_id"]
        return ""
