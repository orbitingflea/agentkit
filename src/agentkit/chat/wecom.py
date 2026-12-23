"""WeCom AI Bot long-connection `Adapter` and `agentkit chat wecom` CLI runner."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import importlib.util
import logging
import os
import queue
import re
import signal
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Collection, Sequence
from pathlib import Path
from types import FrameType
from typing import Any, BinaryIO

from agentkit.chat._app import open_t3_stack, start_autotitle
from agentkit.chat._bounded import BoundedDict, KeyedLocks
from agentkit.chat._core import Core
from agentkit.chat._prompts import t3_reply_hint, wecom_system_prompt
from agentkit.chat._router import Router
from agentkit.chat._types import Channel, DeliveryUnknown, PartialDelivery
from agentkit.chat._validate import segment
from agentkit.chat._wecom_history import WeComHistoryTracker
from agentkit.chat._wecom_mcp import (
    WeComMsgMcpClient,
    format_history_text,
    save_history_media,
)
from agentkit.chat._wecom_wire import (
    DEFAULT_HEARTBEAT_INTERVAL,
    DEFAULT_SEND_TIMEOUT,
    DEFAULT_WS_URL,
    ENV_T3_TOKEN,
    ENV_WECOM_BOT_ID,
    ENV_WECOM_CONFIG,
    ENV_WECOM_MSG_MCP_URL,
    ENV_WECOM_SECRET,
    MAX_DOWNLOAD_BYTES,
    MAX_UPLOAD_CHUNKS,
    UPLOAD_CHUNK_BYTES,
    InboundMedia,
    InboundMessage,
    WeComHistoryPollConfig,
    decrypt_wecom_media,
    format_inbound_text,
    load_config,
    parse_callback_message,
    sanitize_filename,
    split_markdown,
)
from agentkit.chat._wecom_ws import WeComApiError, WeComWSClient

__all__ = [
    "ENV_T3_TOKEN",
    "ENV_WECOM_BOT_ID",
    "ENV_WECOM_CONFIG",
    "ENV_WECOM_MSG_MCP_URL",
    "ENV_WECOM_SECRET",
    "WeComAdapter",
    "WeComApiError",
    "WeComHistoryPollConfig",
    "WeComMsgMcpClient",
    "WeComWSClient",
    "cli_entrypoint",
    "load_config",
]

logger = logging.getLogger("agentkit.chat.wecom")
_DEDUP_CAP = 4096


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

    supports_reply = False
    supports_files = True
    supports_edit_append = False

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
        client: WeComWSClient | None = None,
        msg_mcp_url: str = "",
        history_poll: WeComHistoryPollConfig | None = None,
        history_client: WeComMsgMcpClient | None = None,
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
        self._client = client or WeComWSClient(
            bot_id=bot_id,
            secret=secret,
            ws_url=ws_url,
            heartbeat_interval=heartbeat_interval,
            send_timeout=send_timeout,
        )
        self._client.set_on_message(self._on_ws_frame)
        self._router: Router | None = None
        self._seen: BoundedDict[str, bool] = BoundedDict(_DEDUP_CAP)
        self._in_flight: set[str] = set()
        self._seen_lock = threading.Lock()
        self._queue: queue.Queue[InboundMessage | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._poller: threading.Thread | None = None
        self._stopped = threading.Event()
        self._group_locks: KeyedLocks[str] = KeyedLocks()
        poll_cfg = history_poll or WeComHistoryPollConfig()
        mcp_client = history_client or (
            WeComMsgMcpClient(msg_mcp_url, timeout=poll_cfg.timeout)
            if msg_mcp_url
            else None
        )
        self._history = (
            WeComHistoryTracker(
                client=mcp_client,
                state_path=resolved_data / "wecom_history_state.json",
                config=poll_cfg,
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

    def list_channels(self) -> list[Channel]:
        """Return empty static channels; active per-chat projects come from Core."""
        return []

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
        if not self.owns_project(project):
            raise ValueError(f"unknown WeCom project {project!r}")
        chunks = split_markdown(text) if text.strip() else []
        if not chunks and not files:
            raise ValueError("WeCom send requires non-empty text or attachments")
        max_upload_bytes = UPLOAD_CHUNK_BYTES * MAX_UPLOAD_CHUNKS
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
            if msg.msgid in self._seen or msg.msgid in self._in_flight:
                return
            self._in_flight.add(msg.msgid)
        if msg.chattype == "group" and self._history is not None:
            self._history.record_ws_group_message(
                msg.chatid,
                msg.userid,
                msg.msgtype,
                msg.text,
                msg.create_time if msg.create_time is not None else int(time.time()),
            )
        self._queue.put(msg)

    def _worker_loop(self) -> None:
        while True:
            msg = self._queue.get()
            if msg is None:
                return
            delivered = False
            try:
                delivered = self._deliver_inbound(msg)
            except Exception:
                logger.exception("Failed to deliver WeCom message %s", msg.msgid)
            finally:
                with self._seen_lock:
                    self._in_flight.discard(msg.msgid)
                    if delivered:
                        self._seen[msg.msgid] = True

    def _ingest_history_locked(
        self, router: Router, chat_id: str, *, wake: bool
    ) -> str | None:
        history = self._history
        if history is None:
            return None
        try:
            items, next_cursor = history.fetch_new(chat_id)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.warning("WeCom group history sync failed for %s: %s", chat_id, exc)
            return None
        project = self.chat_project("group", chat_id)
        title = f"group {chat_id}"
        active_floor = history.active_since_wall(chat_id) if wake else None
        wake_thread_id: str | None = None
        for item in items:
            if self._allowed is not None and item.userid not in self._allowed:
                history.mark_delivered(chat_id, item)
                continue
            saved_media = (
                save_history_media(history.client, item, media_dir=self._media_dir)
                if item.media_ids
                else []
            )
            text = format_history_text(item, saved_media)
            addressed = wake and (active_floor is None or item.ts >= active_floor)
            ingested = router.ingest_message(
                project,
                chat_id,
                text,
                title=title,
                ext_id=f"mcp:{item.fingerprint()}",
                addressed=addressed,
            )
            history.mark_delivered(chat_id, item)
            if addressed:
                wake_thread_id = ingested.thread.id
        history.advance_cursor(chat_id, next_cursor)
        return wake_thread_id

    def _poll_loop(self) -> None:
        history = self._history
        if history is None:
            return
        while not self._stopped.is_set():
            chat_id = history.wait_for_due_group(self._stopped)
            if chat_id is None or self._stopped.is_set():
                return
            router = self._router
            if router is None:
                continue
            try:
                with self._group_locks.acquire(chat_id):
                    wake_tid = self._ingest_history_locked(router, chat_id, wake=True)
                if wake_tid is not None:
                    router.wake(wake_tid, sync=True)
            except Exception:
                logger.exception("WeCom history poll failed for %s", chat_id)

    def _deliver_inbound(self, msg: InboundMessage) -> bool:
        router = self._router
        if router is None:
            return False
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
        if msg.chattype == "group" and self._history is not None:
            msg_ts = (
                msg.create_time if msg.create_time is not None else int(time.time())
            )
            wake_tid: str | None = None
            with self._group_locks.acquire(msg.chatid):
                if self._history.consume_recent_history_match(
                    msg.chatid, msg.userid, msg.msgtype, msg.text, msg_ts
                ):
                    self._history.touch_active(msg.chatid, wall_ts=msg_ts)
                    return True
                try:
                    self._ingest_history_locked(router, msg.chatid, wake=False)
                except Exception:
                    logger.exception("WeCom group backfill failed for %s", msg.chatid)
                ingested = router.ingest_message(
                    self.chat_project(msg.chattype, msg.chatid),
                    msg.chatid,
                    text,
                    title=title,
                    ext_id=msg.msgid,
                )
                wake_tid = ingested.thread.id
                self._history.touch_active(msg.chatid, wall_ts=msg_ts)
            if wake_tid is not None:
                router.wake(wake_tid, sync=True)
        else:
            router.on_message(
                self.chat_project(msg.chattype, msg.chatid),
                msg.chatid,
                text,
                title=title,
                ext_id=msg.msgid,
            )
        return True

    def run(self) -> None:
        """Start inbound workers and run the WeCom WebSocket loop until `stop()`."""
        self._worker = threading.Thread(
            target=self._worker_loop, name="wecom-inbound", daemon=True
        )
        self._worker.start()
        if self._history is not None and self._history.polling_enabled:
            self._poller = threading.Thread(
                target=self._poll_loop, name="wecom-history-poll", daemon=True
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


def _install_stop_signals(stack: contextlib.ExitStack, stop_fn: Any) -> None:
    def handle(_signum: int, _frame: FrameType | None) -> None:
        stop_fn()

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous = signal.signal(signum, handle)
        stack.callback(signal.signal, signum, previous)


def cli_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Run the `agentkit chat wecom` bridge connecting WeCom chats to T3 Code."""
    parser = argparse.ArgumentParser(
        prog="agentkit chat wecom",
        description="Run the agentkit chat WeCom AI Bot bridge for T3 Code.",
    )
    parser.add_argument(
        "--config",
        help=f"Path to the JSON config file (defaults to {ENV_WECOM_CONFIG}).",
    )
    args = parser.parse_args(argv)
    config_path = args.config or os.environ.get(ENV_WECOM_CONFIG, "")
    bot_id = os.environ.get(ENV_WECOM_BOT_ID, "").strip()
    secret = os.environ.get(ENV_WECOM_SECRET, "").strip()
    if not config_path:
        print(
            f"agentkit chat wecom: pass --config or set {ENV_WECOM_CONFIG}",
            file=sys.stderr,
        )
        return 2
    if not bot_id or not secret:
        print(
            f"agentkit chat wecom: {ENV_WECOM_BOT_ID} and {ENV_WECOM_SECRET} must be set",
            file=sys.stderr,
        )
        return 2
    if importlib.util.find_spec("websockets") is None:
        print(
            "agentkit chat wecom requires agentkit[t3code] (websockets>=15)",
            file=sys.stderr,
        )
        return 2
    try:
        config = load_config(config_path)
        from agentkit.chat.t3code import T3Bridge, T3FailureWatcher, T3Runtime

        prompt = wecom_system_prompt(config.socket_path)
        t3_kwargs: dict[str, Any] = {
            "runtime_mode": "approval-required",
            **config.t3code,
        }
        runtime = T3Runtime(
            **t3_kwargs,
            token=os.environ.get(ENV_T3_TOKEN, ""),
            system_prompt=prompt,
            reply_hint=t3_reply_hint(config.socket_path, supports_edit=False),
        )
        adapter = WeComAdapter(
            bot_id=bot_id,
            secret=secret,
            data_dir=config.data_dir,
            project=config.project,
            allowed_user_ids=config.allowed_user_ids,
            ws_url=config.ws_url,
            send_timeout=config.send_timeout,
            heartbeat_interval=config.heartbeat_interval,
            msg_mcp_url=os.environ.get(ENV_WECOM_MSG_MCP_URL, "").strip(),
            history_poll=config.history_poll,
        )
    except (OSError, TypeError, ValueError) as exc:
        print(f"agentkit chat wecom: {exc}", file=sys.stderr)
        return 2

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    with contextlib.ExitStack() as stack:
        _install_stop_signals(stack, adapter.stop)
        t3 = stack.enter_context(
            open_t3_stack(
                data_dir=config.data_dir,
                adapter=adapter,
                runtime=runtime,
                socket_path=config.socket_path,
                system_prompt=prompt,
                validate_bind_session=runtime.validate_session,
                core_factory=Core,
                router_factory=Router,
                bridge_factory=T3Bridge,
                watcher_factory=T3FailureWatcher,
            )
        )
        if config.autotitle is not None:
            start_autotitle(stack, t3.core, config.data_dir, config.autotitle)
        adapter.bind(t3.router)
        try:
            with contextlib.suppress(KeyboardInterrupt):
                adapter.run()
        except RuntimeError as exc:
            print(f"agentkit chat wecom: {exc}", file=sys.stderr)
            return 2
    return 0
