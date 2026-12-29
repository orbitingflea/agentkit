"""Local fake Zulip HTTP server for deterministic stdlib client and adapter tests."""

from __future__ import annotations

import base64
import json
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from http.server import ThreadingHTTPServer
from typing import Any, Self

from agentkit.chat.zulip import ZulipCredentials
from support.zulip_http import (
    build_register_payload,
    build_upload_response,
    collect_stream_topics,
    make_zulip_handler,
    select_messages,
)
from support.zulip_http import (
    err_payload as _err,
)

_TOPICS_PATH_RE = re.compile(r"^/api/v1/users/me/([0-9]+)/topics$")


@dataclass
class _QueueState:
    queue_id: str
    events: list[dict[str, Any]] = field(default_factory=list)
    expired: bool = False
    deleted: bool = False


class FakeZulipServer:
    """In-process HTTP fake implementing Zulip `/api/v1` endpoints and fault injection."""

    def __init__(
        self,
        *,
        feature_level: int = 350,
        max_message_length: int = 10_000,
        max_topic_length: int = 60,
        max_file_upload_size_mib: int = 25,
        allow_message_editing: bool = True,
        edit_limit_seconds: int | None = 600,
        empty_topic_display_name: str = "general chat",
        heartbeat_wait_seconds: float = 1.0,
    ) -> None:
        self.email, self.api_key = "bot@example.com", "test-api-key"
        self.bot_user_id, self.bot_full_name = 5, "AgentKitChat Bot"
        self.feature_level = feature_level
        self.max_message_length = max_message_length
        self.max_topic_length = max_topic_length
        self.max_file_upload_size_mib = max_file_upload_size_mib
        self.allow_message_editing = allow_message_editing
        self.edit_limit_seconds = edit_limit_seconds
        self.empty_topic_display_name = empty_topic_display_name
        self.typing_started_wait_ms = 1000
        self.heartbeat_wait_seconds = heartbeat_wait_seconds
        self.reject_batch_message_ids = False

        raw_auth = f"{self.email}:{self.api_key}".encode()
        self._expected_auth = f"Basic {base64.b64encode(raw_auth).decode('ascii')}"
        self._cond = threading.Condition()
        self._closed = False
        self._next_msg_id = 100
        self._next_queue_seq = 1
        self._next_upload_seq = 1
        self.users: dict[int, dict[str, Any]] = {
            self.bot_user_id: {
                "user_id": self.bot_user_id,
                "full_name": self.bot_full_name,
                "is_bot": True,
                "is_guest": False,
                "role": 400,
            }
        }
        self.streams: dict[int, dict[str, Any]] = {}
        self.failing_streams: set[int] = set()
        self.subscribed_streams: set[int] = set()
        self.messages: dict[int, dict[str, Any]] = {}
        self._extra_topics: dict[int, list[str]] = {}
        self._queues: dict[str, _QueueState] = {}
        self._faults: deque[tuple[str, str, Any, dict[str, Any] | None]] = deque()
        self.requests: list[dict[str, Any]] = []
        self.sent_messages: list[dict[str, Any]] = []
        self.edited_messages: list[tuple[int, str]] = []
        self.deleted_messages: list[int] = []
        self.uploaded_files: list[dict[str, Any]] = []
        self.typing_events: list[tuple[int, str, str]] = []
        self.register_calls: list[dict[str, Any]] = []
        self.message_fetches: list[dict[str, Any]] = []
        self.heartbeats_sent: int = 0

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_zulip_handler(self))
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread.start()

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    @property
    def credentials(self) -> ZulipCredentials:
        return ZulipCredentials(site=self.url, email=self.email, api_key=self.api_key)

    def count(self, method: str, path: str) -> int:
        return sum(r["method"] == method and r["path"] == path for r in self.requests)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5.0)

    def add_user(
        self,
        user_id: int,
        full_name: str,
        *,
        is_bot: bool = False,
        is_guest: bool = False,
    ) -> None:
        with self._cond:
            self.users[user_id] = {
                "user_id": user_id,
                "full_name": full_name,
                "is_bot": is_bot,
                "is_guest": is_guest,
                "role": 600 if is_guest else 400,
            }

    def add_stream(
        self,
        stream_id: int,
        name: str,
        *,
        invite_only: bool = False,
        subscribed: bool = True,
    ) -> None:
        with self._cond:
            self.streams[stream_id] = {
                "stream_id": stream_id,
                "name": name,
                "invite_only": invite_only,
            }
            if subscribed:
                self.subscribed_streams.add(stream_id)
            else:
                self.subscribed_streams.discard(stream_id)

    def set_subscription(self, stream_id: int, subscribed: bool) -> None:
        with self._cond:
            stream = self.streams[stream_id]
            if subscribed:
                self.subscribed_streams.add(stream_id)
            else:
                self.subscribed_streams.discard(stream_id)
            self._push_event_locked(
                {
                    "type": "subscription",
                    "op": "add" if subscribed else "remove",
                    "subscriptions": [dict(stream)],
                }
            )

    def add_topic(self, stream_id: int, name: str) -> None:
        """Seed an existing topic name in `stream_id` for `GET /users/me/{id}/topics`."""
        with self._cond:
            self._extra_topics.setdefault(stream_id, []).append(name)

    def add_message(
        self,
        stream_id: int,
        topic: str,
        content: str,
        *,
        sender_id: int = 10,
        flags: Sequence[str] = (),
        msg_type: str = "stream",
        emit_event: bool = True,
        timestamp: int | None = None,
    ) -> int:
        with self._cond:
            mid = self._next_msg_id
            self._next_msg_id += 1
            user = self.users.get(sender_id)
            msg: dict[str, Any] = {
                "id": mid,
                "type": msg_type,
                "stream_id": stream_id,
                "subject": topic,
                "sender_id": sender_id,
                "sender_full_name": user["full_name"] if user else f"User {sender_id}",
                "content": content,
                "timestamp": int(time.time()) if timestamp is None else timestamp,
                "flags": list(flags),
            }
            self.messages[mid] = msg
            if emit_event:
                self._push_event_locked(
                    {
                        "type": "message",
                        "message": {k: v for k, v in msg.items() if k != "flags"},
                        "flags": list(flags),
                    }
                )
            return mid

    def push_message_event(
        self, message: dict[str, Any], flags: Sequence[str] = ()
    ) -> None:
        """Push a raw message event directly onto active event queues."""
        with self._cond:
            self._push_event_locked(
                {"type": "message", "message": dict(message), "flags": list(flags)}
            )

    def mention(
        self,
        stream_id: int,
        topic: str,
        text: str,
        *,
        sender_id: int = 11,
        **options: Any,
    ) -> int:
        """Add a message that mentions the bot before `text`."""
        return self.add_message(
            stream_id,
            topic,
            f"@**{self.bot_full_name}|{self.bot_user_id}** {text}",
            sender_id=sender_id,
            flags=["mentioned"],
            **options,
        )

    def update_topic(
        self,
        msg_ids: Sequence[int],
        orig_stream_id: int,
        orig_topic: str,
        new_topic: str,
        *,
        propagate_mode: str = "change_all",
        new_stream_id: int | None = None,
        emit_event: bool = True,
    ) -> None:
        with self._cond:
            target_sid = orig_stream_id if new_stream_id is None else new_stream_id
            for mid in msg_ids:
                if mid in self.messages:
                    self.messages[mid]["subject"] = new_topic
                    self.messages[mid]["stream_id"] = target_sid
            if emit_event:
                ev: dict[str, Any] = {
                    "type": "update_message",
                    "message_id": msg_ids[0] if msg_ids else 0,
                    "message_ids": list(msg_ids),
                    "stream_id": orig_stream_id,
                    "orig_subject": orig_topic,
                    "subject": new_topic,
                    "propagate_mode": propagate_mode,
                }
                if new_stream_id is not None and new_stream_id != orig_stream_id:
                    ev["new_stream_id"] = new_stream_id
                self._push_event_locked(ev)

    def push_event(self, event: dict[str, Any]) -> None:
        with self._cond:
            self._push_event_locked(event)

    def _push_event_locked(
        self,
        event: dict[str, Any],
        *,
        local_queue_id: str | None = None,
        local_id: str | None = None,
    ) -> None:
        for q in self._queues.values():
            if not q.expired and not q.deleted:
                ev = dict(event)
                ev["id"] = len(q.events)
                if local_queue_id and local_id and q.queue_id == local_queue_id:
                    ev["local_message_id"] = local_id
                q.events.append(ev)
        self._cond.notify_all()

    def expire_queues(self) -> None:
        with self._cond:
            for q in self._queues.values():
                q.expired = True
            self._cond.notify_all()

    def queue_fault(
        self,
        method: str,
        path_prefix: str,
        status: int | str,
        body: dict[str, Any] | None = None,
    ) -> None:
        with self._cond:
            self._faults.append((method, path_prefix, status, body))

    def wait_for(self, predicate: Callable[[], bool], *, timeout: float = 15.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.02)
        return predicate()

    def _pop_fault(
        self, method: str, path: str
    ) -> tuple[Any, dict[str, Any] | None] | None:
        with self._cond:
            for idx, (m, pfx, st, body) in enumerate(self._faults):
                if m == method and path.startswith(pfx):
                    del self._faults[idx]
                    return st, body
        return None

    def dispatch_http(
        self,
        method: str,
        path: str,
        query: dict[str, str],
        form: dict[str, str],
        authorization: str,
        *,
        upload: tuple[str, bytes, str] | None = None,
    ) -> tuple[int | str, dict[str, Any] | None]:
        with self._cond:
            self.requests.append(
                {
                    "method": method,
                    "path": path,
                    "query": query,
                    "form": form,
                    "authorization": authorization,
                }
            )
        if authorization != self._expected_auth:
            return 401, _err("UNAUTHORIZED", "Invalid API key")
        if (fault := self._pop_fault(method, path)) is not None:
            st, body = fault
            if st in ("accept_then_drop", "accept_then_502") and (
                method == "POST" and path == "/api/v1/messages"
            ):
                self._do_send_message(form)
                if st == "accept_then_drop":
                    return "drop", None
                return 502, body or _err("ERROR", "bad gateway")
            if st in ("drop", "redirect"):
                return st, None
            return int(st), body or _err("ERROR", "fault")
        if method == "POST" and path == "/api/v1/register":
            return 200, self._do_register(form)
        if method == "GET" and path == "/api/v1/events":
            return self._do_get_events(query)
        if method == "DELETE" and path == "/api/v1/events":
            return 200, self._do_delete_queue(query)
        if method == "GET" and path == "/api/v1/messages":
            return self._do_get_messages(query)
        if method == "GET" and path.startswith("/api/v1/messages/"):
            return self._do_get_single_message(path)
        if method == "POST" and path == "/api/v1/messages":
            return 200, self._do_send_message(form)
        if method == "PATCH" and path.startswith("/api/v1/messages/"):
            return self._do_edit_message(path, form)
        if method == "DELETE" and path.startswith("/api/v1/messages/"):
            return self._do_delete_message(path)
        if method == "POST" and path == "/api/v1/typing":
            return 200, self._do_typing(form)
        if method == "POST" and path == "/api/v1/user_uploads":
            return self._do_upload_file(upload)
        if method == "GET" and (m := _TOPICS_PATH_RE.match(path)):
            return self._do_get_stream_topics(int(m.group(1)))
        return 404, _err("NOT_FOUND", path)

    def _do_register(self, form: dict[str, str]) -> dict[str, Any]:
        with self._cond:
            qid = f"q-{self._next_queue_seq}"
            self._next_queue_seq += 1
            self._queues[qid] = _QueueState(queue_id=qid)
            self.register_calls.append(dict(form))
            return build_register_payload(self, qid)

    def _do_get_events(self, query: dict[str, str]) -> tuple[int, dict[str, Any]]:
        qid = query.get("queue_id", "")
        last_id = int(query.get("last_event_id", "-1"))
        deadline = time.monotonic() + self.heartbeat_wait_seconds
        with self._cond:
            while True:
                q = self._queues.get(qid)
                if q is None or q.expired or q.deleted:
                    return 400, _err("BAD_EVENT_QUEUE_ID", f"Bad event queue id: {qid}")
                if pending := [ev for ev in q.events if ev["id"] > last_id]:
                    return 200, {"result": "success", "events": pending}
                rem = deadline - time.monotonic()
                if self._closed or rem <= 0:
                    hb = {"type": "heartbeat", "id": len(q.events)}
                    q.events.append(hb)
                    self.heartbeats_sent += 1
                    return 200, {"result": "success", "events": [hb]}
                self._cond.wait(timeout=min(rem, 0.2))

    def _do_delete_queue(self, query: dict[str, str]) -> dict[str, Any]:
        qid = query.get("queue_id", "")
        with self._cond:
            if q := self._queues.get(qid):
                q.deleted = True
            self._cond.notify_all()
        return {"result": "success", "msg": ""}

    def _do_get_messages(self, query: dict[str, str]) -> tuple[int, dict[str, Any]]:
        with self._cond:
            self.message_fetches.append(dict(query))
            for cond in json.loads(query.get("narrow", "[]")):
                if cond["operator"] in ("stream", "channel"):
                    if (sid := int(cond["operand"])) in self.failing_streams:
                        return 502, _err("BAD_GATEWAY", "try again")
                    if sid not in self.streams:
                        return 400, _err("BAD_REQUEST", "Invalid narrow operator")
            return select_messages(
                self.messages,
                query,
                reject_batch=self.reject_batch_message_ids,
                empty_topic_display_name=self.empty_topic_display_name,
            )

    def _do_get_single_message(self, path: str) -> tuple[int, dict[str, Any]]:
        mid = int(path.rsplit("/", 1)[1])
        with self._cond:
            self.message_fetches.append({"single_id": mid})
            msg = self.messages.get(mid)
        if msg is None:
            return 400, _err("BAD_REQUEST", "Invalid message(s)")
        return 200, {"result": "success", "message": dict(msg)}

    def _do_send_message(self, form: dict[str, str]) -> dict[str, Any]:
        sid, topic, content = int(form["to"]), form["topic"], form["content"]
        qid, local_id = form.get("queue_id"), form.get("local_id")
        with self._cond:
            mid = self._next_msg_id
            self._next_msg_id += 1
            rec = {
                "id": mid,
                "type": "stream",
                "stream_id": sid,
                "subject": topic,
                "sender_id": self.bot_user_id,
                "sender_full_name": self.bot_full_name,
                "content": content,
                "timestamp": int(time.time()),
                "flags": ["read"],
            }
            self.messages[mid] = rec
            self.sent_messages.append(
                {
                    "id": mid,
                    "stream_id": sid,
                    "topic": topic,
                    "content": content,
                    "queue_id": qid,
                    "local_id": local_id,
                }
            )
            self._push_event_locked(
                {
                    "type": "message",
                    "message": {k: v for k, v in rec.items() if k != "flags"},
                    "flags": ["read"],
                },
                local_queue_id=qid,
                local_id=local_id,
            )
            return {"result": "success", "id": mid}

    def _do_edit_message(
        self, path: str, form: dict[str, str]
    ) -> tuple[int, dict[str, Any]]:
        mid, content = int(path.rsplit("/", 1)[1]), form["content"]
        with self._cond:
            if mid not in self.messages:
                return 400, _err("BAD_REQUEST", "Invalid message(s)")
            self.messages[mid]["content"] = content
            self.edited_messages.append((mid, content))
        return 200, {"result": "success", "msg": ""}

    def _do_delete_message(self, path: str) -> tuple[int, dict[str, Any]]:
        mid = int(path.rsplit("/", 1)[1])
        with self._cond:
            if mid not in self.messages:
                return 400, _err("BAD_REQUEST", "Invalid message(s)")
            del self.messages[mid]
            self.deleted_messages.append(mid)
        return 200, {"result": "success", "msg": ""}

    def _do_typing(self, form: dict[str, str]) -> dict[str, Any]:
        with self._cond:
            self.typing_events.append(
                (int(form["stream_id"]), form["topic"], form["op"])
            )
        return {"result": "success", "msg": ""}

    def _do_upload_file(
        self, upload: tuple[str, bytes, str] | None
    ) -> tuple[int, dict[str, Any]]:
        if upload is None:
            return 400, _err("BAD_REQUEST", "No file uploaded")
        with self._cond:
            seq = self._next_upload_seq
            self._next_upload_seq += 1
            rec, body = build_upload_response(seq, *upload)
            self.uploaded_files.append(rec)
        return 200, body

    def _do_get_stream_topics(self, stream_id: int) -> tuple[int, dict[str, Any]]:
        with self._cond:
            if stream_id not in self.streams:
                return 400, _err("BAD_REQUEST", f"Invalid channel id: {stream_id}")
            topics = collect_stream_topics(
                self.messages, self._extra_topics.get(stream_id, []), stream_id
            )
        return 200, {"result": "success", "msg": "", "topics": topics}
