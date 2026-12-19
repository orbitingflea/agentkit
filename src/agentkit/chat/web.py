"""Optional local HTTP/SSE web frontend (`WebAdapter`, `WebServer`) and `agentkit chat web` runner."""

from __future__ import annotations

import hmac
import logging
import math
import threading
from collections.abc import Sequence
from http import HTTPStatus
from typing import Any, Self

from agentkit.chat._router import Router
from agentkit.chat._types import ThreadSummary
from agentkit.chat._web_adapter import Subscriber, WebAdapter
from agentkit.chat._web_handler import make_handler
from agentkit.chat._web_http import (
    LOOPBACK_HOSTS,
    HTTPServer,
    fail,
    host_allowed,
    is_loopback_host,
    message_json,
    origin_allowed,
)

__all__ = ["WebAdapter", "WebServer", "cli_entrypoint"]

logger = logging.getLogger(__name__)

DEFAULT_MAX_BODY_BYTES = 1024 * 1024
DEFAULT_KEEPALIVE_SECONDS = 20.0


class WebServer:
    """Threaded local HTTP server exposing Core threads under `/v1` with SSE updates."""

    def __init__(
        self,
        router: Router,
        adapter: WebAdapter,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        token: str = "",
        keepalive_seconds: float = DEFAULT_KEEPALIVE_SECONDS,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    ) -> None:
        if not isinstance(token, str):
            raise TypeError("token must be a string")
        if not token and not is_loopback_host(host):
            raise ValueError("Non-loopback host requires a non-empty token")
        if (
            isinstance(keepalive_seconds, bool)
            or not isinstance(keepalive_seconds, (int, float))
            or not math.isfinite(keepalive_seconds)
            or keepalive_seconds <= 0
        ):
            raise ValueError("keepalive_seconds must be a finite positive number")
        if (
            isinstance(max_body_bytes, bool)
            or not isinstance(max_body_bytes, int)
            or max_body_bytes < 1
        ):
            raise ValueError("max_body_bytes must be a positive integer")
        self._router = router
        self._core = router.core
        self._adapter = adapter
        self._token = token.encode("utf-8")
        self._keepalive = float(keepalive_seconds)
        self._max_body = max_body_bytes
        self._lock = threading.Lock()
        self._subs: set[Subscriber] = set()
        self._closed = False
        self._hosts = LOOPBACK_HOSTS | {host.lower()}
        self._httpd = HTTPServer((host, port), make_handler(self))
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="agentkit-chat-web",
            daemon=True,
        )
        self._thread.start()

    @property
    def address(self) -> tuple[str, int]:
        host, port = self._httpd.server_address[:2]
        return str(host), port

    @property
    def url(self) -> str:
        host, port = self.address
        return f"http://{f'[{host}]' if ':' in host else host}:{port}"

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Stop accepting requests and end every open SSE stream."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            subs = list(self._subs)
            self._subs.clear()
        for sub in subs:
            sub.close()
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join()

    def _subscribe(self, project: str, key: str) -> Subscriber | None:
        with self._lock:
            if self._closed:
                return None
            sub = self._adapter.subscribe(project, key)
            self._subs.add(sub)
            return sub

    def _unsubscribe(self, sub: Subscriber) -> None:
        with self._lock:
            self._subs.discard(sub)
        self._adapter.unsubscribe(sub)

    def _local_request(self, host: str | None, origin: str | None) -> bool:
        """Without a token, block DNS rebinding and cross-site browser requests."""
        if self._token:
            return True
        port = self.address[1]
        if not host_allowed(host or "", self._hosts, port):
            return False
        return origin is None or origin_allowed(origin, self._hosts, port)

    def _authorized(self, header: str | None) -> bool:
        if not self._token:
            return True
        scheme, _, value = (header or "").partition(" ")
        if scheme.lower() != "bearer":
            return False
        return hmac.compare_digest(value.strip().encode("utf-8"), self._token)

    def _view(self, project: str, key: str) -> dict[str, Any] | None:
        found = next(
            (t for t in self._core.list_threads(project) if t.key == key), None
        )
        return None if found is None else self._summary(project, found)

    def _summary(self, project: str, thread: ThreadSummary) -> dict[str, Any]:
        return {
            "key": thread.key,
            "title": thread.title,
            "status": thread.status,
            "busy": self._adapter.is_busy(project, thread.key),
        }

    def _virtual(self, key: str, title: str | None = None) -> dict[str, Any]:
        return {"key": key, "title": title or key, "status": "open", "busy": False}

    def _require_view(self, project: str, key: str) -> dict[str, Any]:
        view = self._view(project, key)
        if view is None:
            fail(HTTPStatus.NOT_FOUND, f"Unknown thread key: {key!r}")
        return view

    def _bind(self, project: str, key: str, session_id: str, title: str | None) -> None:
        try:
            self._router.bind_thread(project, key, session_id, title=title)
        except ValueError as exc:
            fail(HTTPStatus.CONFLICT, str(exc))

    def _thread_page(
        self, project: str, key: str, limit: int | None = None
    ) -> dict[str, Any]:
        records = self._core.list_message_records(project, key, limit=limit)
        messages = [message_json(msg, ext_id) for msg, ext_id in records]
        messages += self._adapter.list_notices(project, key)
        messages.sort(key=lambda item: item["ts"])
        return {
            "thread": self._view(project, key) or self._virtual(key),
            "messages": messages[-limit:] if limit is not None else messages,
        }

    def _list_threads(self, project: str) -> dict[str, Any]:
        threads = self._core.list_threads(project)
        return {"threads": [self._summary(project, t) for t in threads]}

    def _create_thread(
        self, project: str, key: str, session_id: str | None, title: str | None
    ) -> dict[str, Any]:
        if session_id is not None:
            self._bind(project, key, session_id, title)
        elif title is not None and self._view(project, key) is not None:
            self._rename(project, key, title)
        return self._view(project, key) or self._virtual(key, title)

    def _rename(self, project: str, key: str, title: str) -> None:
        if not self._core.on_rename(project, key, key, new_title=title):
            fail(HTTPStatus.NOT_FOUND, f"Unknown thread key: {key!r}")

    def _patch_thread(
        self, project: str, key: str, title: str | None, status: object
    ) -> dict[str, Any]:
        if status not in (None, "open", "done"):
            fail(HTTPStatus.BAD_REQUEST, "status must be 'open' or 'done'")
        self._require_view(project, key)
        if title is not None:
            self._rename(project, key, title)
        if status == "done":
            self._core.on_close(project, key)
        elif status == "open":
            self._core.update_thread(project, key, status="open")
        return self._require_view(project, key)

    def _post_message(
        self,
        project: str,
        key: str,
        text: str,
        title: str | None,
        session_id: str | None,
    ) -> dict[str, Any]:
        if session_id is not None:
            self._bind(project, key, session_id, title)
        try:
            self._router.on_message(project, key, text, title=title)
        except (ValueError, TypeError) as exc:
            fail(HTTPStatus.BAD_REQUEST, str(exc))
        except RuntimeError as exc:
            logger.warning("Runtime turn failed for %r/%r", project, key, exc_info=True)
            fail(HTTPStatus.BAD_GATEWAY, f"Runtime turn failed: {exc}")
        return self._thread_page(project, key)


def cli_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Run `agentkit chat web`, serving Core threads over local HTTP/SSE for T3 Code."""
    from agentkit.chat._web_cli import run

    return run(argv)
