"""WeCom AI Bot long-connection `Adapter` bridging single and group chats to Core."""

from __future__ import annotations

import hashlib
import http.client
import io
import logging
import queue
import re
import threading
import urllib.parse
import urllib.request
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any, BinaryIO

from agentkit.chat._bounded import BoundedDict
from agentkit.chat._router import Router
from agentkit.chat._types import DeliveryUnknown, PartialDelivery
from agentkit.chat._validate import segment
from agentkit.chat._wecom_history import Store, WeComHistoryTracker
from agentkit.chat._wecom_mcp import WeComMsgMcpClient
from agentkit.chat._wecom_wire import (
    DEFAULT_HEARTBEAT_INTERVAL,
    DEFAULT_SEND_TIMEOUT,
    DEFAULT_WS_URL,
    MAX_DOWNLOAD_BYTES,
    MAX_UPLOAD_CHUNKS,
    UPLOAD_CHUNK_BYTES,
    InboundMedia,
    InboundMessage,
    WeComHistoryPollConfig,
    decrypt_wecom_media,
    format_inbound_text,
    parse_callback_message,
    sanitize_filename,
    split_markdown,
)
from agentkit.chat._wecom_ws import WeComWSClient

__all__ = [
    "WeComAdapter",
    "WeComHistoryPollConfig",
    "cli_entrypoint",
]

logger = logging.getLogger("agentkit.chat.wecom")
_DEDUP_CAP = 4096
_QUEUE_CAP = 1024


def _filename_from_url(url: str, fallback: str) -> str:
    parsed = urllib.parse.urlparse(url)
    candidate = Path(urllib.parse.unquote(parsed.path)).name
    return sanitize_filename(candidate, fallback=fallback)


def _download_media(
    media: InboundMedia,
    *,
    msgid: str,
    index: int,
    media_dir: Path,
    timeout: float,
) -> Path:
    scheme = urllib.parse.urlparse(media.url).scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"unsupported media URL scheme: {scheme!r}")
    req = urllib.request.Request(media.url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read(MAX_DOWNLOAD_BYTES + 1)
        if len(data) > MAX_DOWNLOAD_BYTES:
            raise ValueError(f"media exceeds {MAX_DOWNLOAD_BYTES} bytes")
        raw_len = resp.headers.get("Content-Length")
        if raw_len and raw_len.strip().isdigit() and len(data) < int(raw_len.strip()):
            raise ValueError("media download truncated before Content-Length")
        raw_name = resp.headers.get_filename() or ""
    default_ext = {"image": "image.bin", "video": "video.mp4"}.get(
        media.kind, "file.bin"
    )
    filename = sanitize_filename(raw_name, fallback="") if raw_name else ""
    if not filename:
        filename = _filename_from_url(media.url, fallback=default_ext)
    if media.aeskey:
        data = decrypt_wecom_media(data, media.aeskey)
    media_dir.mkdir(parents=True, exist_ok=True)
    safe_id = hashlib.sha256(msgid.encode("utf-8")).hexdigest()[:16]
    target = media_dir / f"{safe_id}_{index}_{filename}"
    target.write_bytes(data)
    return target


class WeComAdapter:
    """WeCom AI Bot long-connection `Adapter` bridging single and group chats to Core."""

    supports_files = True

    def __init__(
        self,
        *,
        bot_id: str,
        secret: str,
        data_dir: str | Path,
        project: str = "wecom",
        allowed_user_ids: Collection[str] | None = None,
        ws_url: str = DEFAULT_WS_URL,
        send_timeout: float = DEFAULT_SEND_TIMEOUT,
        heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
        msg_mcp_url: str = "",
        history_poll: WeComHistoryPollConfig | None = None,
    ) -> None:
        segment(project, "project")
        self._project = project
        self._project_re = re.compile(
            rf"^{re.escape(project)}-(?:group|dm)-[0-9a-f]{{12}}$"
        )
        resolved_data = Path(data_dir).resolve()
        self._media_dir = resolved_data / "wecom_media"
        self._allowed = (
            None if allowed_user_ids is None else frozenset(allowed_user_ids)
        )
        self._send_timeout = send_timeout
        self._client = WeComWSClient(
            bot_id=bot_id,
            secret=secret,
            ws_url=ws_url,
            heartbeat_interval=heartbeat_interval,
            send_timeout=send_timeout,
            on_message=self._on_ws_frame,
        )
        self._router: Router | None = None
        self._stored: BoundedDict[str, str | None] = BoundedDict(_DEDUP_CAP)
        self._in_flight: dict[str, str] = {}
        self._seen_lock = threading.Lock()
        self._queue: queue.Queue[InboundMessage | None] = queue.Queue(_QUEUE_CAP)
        self._worker: threading.Thread | None = None
        self._poller: threading.Thread | None = None
        self._stopped = threading.Event()
        poll_cfg = history_poll or WeComHistoryPollConfig()
        mcp_client = (
            WeComMsgMcpClient(msg_mcp_url, timeout=poll_cfg.timeout)
            if msg_mcp_url
            else None
        )
        self._history = (
            WeComHistoryTracker(
                client=mcp_client,
                state_path=resolved_data / "wecom_history_state.json",
                media_dir=self._media_dir,
                config=poll_cfg,
                allowed_user_ids=self._allowed,
            )
            if mcp_client is not None
            else None
        )

    @property
    def client(self) -> WeComWSClient:
        """Underlying WeCom WebSocket client."""
        return self._client

    def bind(self, router: Router) -> None:
        """Bind `router` to receive inbound WeCom messages."""
        self._router = router

    def owns_project(self, project: str) -> bool:
        """Return whether `project` is an isolated WeCom chat project for this adapter."""
        return bool(self._project_re.fullmatch(project))

    def chat_project(self, chattype: str, chatid: str) -> str:
        """Return the isolated per-chat project name for a WeCom conversation."""
        kind = "group" if chattype == "group" else "dm"
        digest = hashlib.sha256(chatid.encode("utf-8")).hexdigest()[:12]
        return f"{self._project}-{kind}-{digest}"

    def can_edit(self, ext_id: str, text: str, *, allow_append: bool = False) -> bool:
        """WeCom AI Bot messages cannot be edited in place."""
        return False

    def edit(self, project: str, key: str, msg_id: str, text: str) -> None:
        """Reject edits because WeCom does not support editing sent messages."""
        raise ValueError("WeCom does not support editing messages")

    def send(
        self,
        project: str,
        key: str,
        text: str = "",
        *,
        files: Sequence[tuple[str, BinaryIO]] = (),
    ) -> str:
        """Send markdown text chunks and optional attachments to WeCom `chatid` `key`."""
        if project not in {self.chat_project(kind, key) for kind in ("group", "dm")}:
            raise ValueError(f"WeCom project {project!r} does not belong to this chat")
        chunks = split_markdown(text) if text.strip() else []
        if not chunks and not files:
            raise ValueError("WeCom send requires non-empty text or attachments")
        max_upload_bytes = UPLOAD_CHUNK_BYTES * MAX_UPLOAD_CHUNKS
        for name, stream in files:
            if stream.seekable():
                pos = stream.tell()
                size = stream.seek(0, io.SEEK_END) - pos
                stream.seek(pos)
                if size == 0:
                    raise ValueError(f"cannot upload empty attachment {name!r}")
                if size > max_upload_bytes:
                    raise ValueError(
                        f"attachment {name!r} exceeds WeCom upload limit ({max_upload_bytes} bytes)"
                    )
        sent_ids: list[str] = []
        try:
            for chunk in chunks:
                sent_ids.append(self._client.send_markdown(key, chunk))
            for name, stream in files:
                data = stream.read(max_upload_bytes + 1)
                if len(data) > max_upload_bytes:
                    raise ValueError(
                        f"attachment {name!r} exceeds WeCom upload limit ({max_upload_bytes} bytes)"
                    )
                sent_ids.append(self._client.upload_and_send_media(key, name, data))
        except DeliveryUnknown as exc:
            if sent_ids:
                raise DeliveryUnknown(
                    exc.cause, visible_ext_id=",".join(sent_ids)
                ) from exc
            raise
        except Exception as exc:
            if sent_ids:
                raise PartialDelivery(",".join(sent_ids), exc) from exc
            raise
        if self._history is not None and project.startswith(f"{self._project}-group-"):
            self._history.touch_active(key)
        return ",".join(sent_ids)

    def _on_ws_frame(self, frame: dict[str, Any]) -> None:
        body = frame.get("body")
        if not isinstance(body, dict):
            return
        msg = parse_callback_message(body)
        if msg is None:
            return
        if self._allowed is not None and msg.userid not in self._allowed:
            return
        with self._seen_lock:
            is_done = self._stored.peek(msg.msgid, "") is None
            if is_done or msg.msgid in self._in_flight:
                return
            if self._queue.full():
                logger.error("WeCom inbound queue is full; dropped %s", msg.msgid)
                return
            self._in_flight[msg.msgid] = msg.chatid
        self._queue.put(msg)

    def _worker_loop(self) -> None:
        while (msg := self._queue.get()) is not None:
            router = self._router
            try:
                if router is None:
                    raise RuntimeError("WeCom adapter has no router")
                self._deliver(router, msg)
            except Exception:
                logger.exception("Failed to deliver WeCom message %s", msg.msgid)
            finally:
                with self._seen_lock:
                    del self._in_flight[msg.msgid]
                if self._history is not None:
                    self._history.notify()

    def _deliver(self, router: Router, msg: InboundMessage) -> None:
        """Store `msg` and wake its thread; a repeat goes on where the last try failed."""
        if msg.msgid not in self._stored:
            self._stored[msg.msgid] = self._store_inbound(router, msg)
        if (thread_id := self._stored[msg.msgid]) is not None:
            router.wake(thread_id)
            self._stored[msg.msgid] = None

    def _store(self, router: Router, chattype: str, chat_id: str, title: str) -> Store:
        project = self.chat_project(chattype, chat_id)

        def store(
            text: str, ext_id: str, addressed: bool, *, require_new: bool = False
        ) -> str:
            ingested = router.ingest_message(
                project,
                chat_id,
                text,
                title=title,
                ext_id=ext_id,
                addressed=addressed,
                require_new=require_new,
            )
            return ingested.thread.id

        return store

    def _poll_loop(self, history: WeComHistoryTracker) -> None:
        def busy(chat_id: str) -> bool:
            with self._seen_lock:
                return chat_id in self._in_flight.values()

        while (due := history.wait_for_due_poll(self._stopped, busy=busy)) is not None:
            router = self._router
            if router is None:
                continue
            chat_id, window = due
            try:
                store = self._store(router, "group", chat_id, f"group {chat_id}")
                thread_id = history.poll(chat_id, window, store)
                if thread_id is not None:
                    router.wake(thread_id)
            except Exception:
                logger.exception("WeCom history poll failed for %s", chat_id)

    def _store_inbound(self, router: Router, msg: InboundMessage) -> str | None:
        """Store `msg` and return the thread to wake, or None for a known message."""
        saved: list[tuple[str, str]] = []
        for idx, item in enumerate(msg.media):
            try:
                path = _download_media(
                    item,
                    msgid=msg.msgid,
                    index=idx,
                    media_dir=self._media_dir,
                    timeout=self._send_timeout,
                )
                saved.append((item.kind, f"saved: {path}"))
            except (OSError, http.client.HTTPException, ValueError) as exc:
                logger.warning("Failed to download WeCom %s: %s", item.kind, exc)
                saved.append((item.kind, f"download failed: {exc}"))
        text = format_inbound_text(msg, saved)
        title = f"group {msg.chatid}" if msg.chattype == "group" else f"dm {msg.userid}"
        store = self._store(router, msg.chattype, msg.chatid, title)
        if msg.chattype == "group" and self._history is not None:
            project = self.chat_project(msg.chattype, msg.chatid)

            def known(ext_id: str) -> bool:
                thread = router.core.find_thread_by_key(project, msg.chatid)
                return thread is not None and router.core.has_ext_id(
                    project, thread.id, ext_id
                )

            return self._history.receive(
                msg.chatid,
                msg.msgtype,
                msg.text,
                msg.create_time,
                text=text,
                ext_id=msg.msgid,
                known=known,
                store=store,
            )
        return store(text, msg.msgid, True)

    def run(self) -> None:
        """Start inbound workers and run the WeCom WebSocket loop until `stop()`."""
        self._worker = threading.Thread(
            target=self._worker_loop, name="wecom-inbound", daemon=True
        )
        self._worker.start()
        if self._history is not None and self._history.polling_enabled:
            self._poller = threading.Thread(
                target=self._poll_loop,
                args=(self._history,),
                name="wecom-history-poll",
                daemon=True,
            )
            self._poller.start()
        try:
            self._client.run_forever()
        finally:
            self._stopped.set()
            if self._history is not None:
                self._history.notify()
            self._queue.put(None)
            self._worker.join()
            if self._poller is not None:
                self._poller.join()

    def stop(self) -> None:
        """Stop the WebSocket client, inbound worker, and history poller."""
        if not self._stopped.is_set():
            self._stopped.set()
            if self._history is not None:
                self._history.notify()
            self._client.stop()


def cli_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Run the `agentkit chat wecom` bridge connecting WeCom chats to T3 Code."""
    from agentkit.chat._wecom_cli import cli_entrypoint as run

    return run(argv)
