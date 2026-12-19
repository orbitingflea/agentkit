"""Zero-dependency stdlib Zulip REST API client with redirect rejection."""

from __future__ import annotations

import base64
import http.client
import io
import json
import math
import mimetypes
import secrets
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from http.client import HTTPMessage
from typing import IO, Any, Literal

from agentkit.chat._zulip_settings import ZulipCredentials

_USER_AGENT = "agentkit-chat-zulip/0.2"
_MAX_RESPONSE_BYTES = 16 * 1024 * 1024

__all__ = [
    "NO_REDIRECT_OPENER",
    "ZulipApiError",
    "ZulipClient",
    "ZulipTransportError",
    "is_not_found_delete_error",
]


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    # Returning None makes urllib raise HTTPError instead of forwarding Basic Auth.
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        return None


NO_REDIRECT_OPENER = urllib.request.build_opener(_RejectRedirects)


class ZulipApiError(RuntimeError):
    """Non-2xx or `result != 'success'` response from the Zulip REST API."""

    def __init__(
        self,
        status: int,
        code: str = "",
        msg: str = "",
        *,
        retry_after: float | None = None,
    ) -> None:
        self.status = status
        self.code = code
        self.msg = msg
        self.retry_after = retry_after
        detail = f"HTTP {status}"
        if code:
            detail = f"{detail} ({code})"
        if msg:
            detail = f"{detail}: {msg}"
        super().__init__(f"Zulip API error: {detail}")


class ZulipTransportError(RuntimeError):
    """Network, socket, or timeout failure talking to Zulip."""


def is_not_found_delete_error(exc: ZulipApiError) -> bool:
    """Return True when Zulip reports a message is already missing on DELETE."""
    if exc.status == 404:
        return True
    if exc.status == 400 and exc.code == "BAD_REQUEST":
        low = exc.msg.lower()
        return "invalid message" in low or "does not exist" in low
    return False


def _parse_retry_after(body: Mapping[str, Any] | None, headers: Any) -> float | None:
    raw: object = body.get("retry-after") if isinstance(body, Mapping) else None
    if raw is None and headers is not None:
        raw = headers.get("Retry-After")
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if math.isfinite(val) and val >= 0 else None


def _encode_params(params: Mapping[str, Any]) -> dict[str, str]:
    encoded: dict[str, str] = {}
    for key, val in params.items():
        if val is None:
            continue
        if isinstance(val, bool):
            encoded[key] = "true" if val else "false"
        elif isinstance(val, (list, tuple, dict)):
            encoded[key] = json.dumps(val, separators=(",", ":"), ensure_ascii=False)
        else:
            encoded[key] = str(val)
    return encoded


def _decode_json_body(raw: bytes) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        decoded = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return None
    return decoded if isinstance(decoded, dict) else None


class ZulipClient:
    """Thin stdlib HTTP client for Zulip `/api/v1` endpoints."""

    __slots__ = ("_auth_header", "_base_url", "_default_timeout", "_opener")

    def __init__(
        self,
        credentials: ZulipCredentials,
        *,
        timeout: float = 30.0,
        opener: urllib.request.OpenerDirector = NO_REDIRECT_OPENER,
    ) -> None:
        raw_auth = f"{credentials.email}:{credentials.api_key}".encode()
        b64 = base64.b64encode(raw_auth).decode("ascii")
        self._auth_header = f"Basic {b64}"
        self._base_url = f"{credentials.site}/api/v1"
        self._default_timeout = float(timeout)
        self._opener = opener

    def _send_request(
        self,
        req: urllib.request.Request,
        *,
        method: str,
        path: str,
        timeout: float,
    ) -> dict[str, Any]:
        try:
            with self._opener.open(req, timeout=timeout) as resp:
                status = int(resp.status)
                raw = resp.read(_MAX_RESPONSE_BYTES + 1)
                resp_headers = resp.headers
        except urllib.error.HTTPError as exc:
            status = exc.code
            try:
                err_raw = exc.read(64 * 1024)
            except OSError:
                err_raw = b""
            finally:
                exc_headers = exc.headers
                exc.close()
            parsed = _decode_json_body(err_raw)
            code = str(parsed.get("code", "")) if parsed else ""
            msg = str(parsed.get("msg", "")) if parsed else (exc.reason or "")
            retry_after = _parse_retry_after(parsed, exc_headers)
            raise ZulipApiError(status, code, msg, retry_after=retry_after) from None
        except (TimeoutError, OSError, http.client.HTTPException) as exc:
            raise ZulipTransportError(f"Zulip {method} {path} failed: {exc}") from exc

        if len(raw) > _MAX_RESPONSE_BYTES:
            raise ZulipTransportError(f"Zulip {method} {path} response exceeded cap")
        decoded = _decode_json_body(raw)
        if decoded is None:
            raise ZulipTransportError(f"Zulip {method} {path} returned invalid JSON")
        if decoded.get("result") != "success":
            code = str(decoded.get("code", ""))
            msg = str(decoded.get("msg", ""))
            retry_after = _parse_retry_after(decoded, resp_headers)
            raise ZulipApiError(status, code, msg, retry_after=retry_after)
        return decoded

    def request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Execute one Zulip REST request with zero automatic retries."""
        eff_timeout = self._default_timeout if timeout is None else float(timeout)
        url = f"{self._base_url}{path}"
        encoded = _encode_params(params) if params else {}
        headers = {
            "Authorization": self._auth_header,
            "User-Agent": _USER_AGENT,
        }
        data: bytes | None = None
        if method in ("GET", "DELETE"):
            if encoded:
                url = f"{url}?{urllib.parse.urlencode(encoded)}"
        else:
            data = urllib.parse.urlencode(encoded).encode("utf-8")
            headers["Content-Type"] = "application/x-www-form-urlencoded; charset=utf-8"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        return self._send_request(req, method=method, path=path, timeout=eff_timeout)

    def register(
        self,
        *,
        event_types: Sequence[str],
        client_capabilities: Mapping[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        # Intentionally omit `empty_topic_name` so Zulip 10+ maps empty topics to
        # `realm_empty_topic_display_name` on both reads and sends.
        caps = (
            {"notification_settings_null": True}
            if client_capabilities is None
            else dict(client_capabilities)
        )
        return self.request(
            "POST",
            "/register",
            params={
                "event_types": list(event_types),
                "apply_markdown": False,
                "slim_presence": True,
                "client_capabilities": caps,
            },
            timeout=timeout,
        )

    def get_events(
        self,
        queue_id: str,
        last_event_id: int,
        *,
        dont_block: bool = False,
        timeout: float | None = None,
    ) -> list[dict[str, Any]]:
        data = self.request(
            "GET",
            "/events",
            params={
                "queue_id": queue_id,
                "last_event_id": last_event_id,
                "dont_block": dont_block,
            },
            timeout=timeout,
        )
        events = data.get("events")
        if not isinstance(events, list):
            raise ZulipTransportError("Zulip /events returned malformed events list")
        return [ev for ev in events if isinstance(ev, dict)]

    def delete_event_queue(self, queue_id: str, *, timeout: float = 5.0) -> None:
        self.request(
            "DELETE", "/events", params={"queue_id": queue_id}, timeout=timeout
        )

    def get_messages(
        self,
        *,
        anchor: int | str | None = None,
        num_before: int = 0,
        num_after: int = 0,
        narrow: Sequence[Mapping[str, Any]] | None = None,
        message_ids: Sequence[int] | None = None,
        timeout: float | None = None,
    ) -> tuple[list[dict[str, Any]], bool]:
        params: dict[str, Any] = {"apply_markdown": False}
        if message_ids is not None:
            params["message_ids"] = list(message_ids)
        else:
            if anchor is not None:
                params["anchor"] = anchor
            params["num_before"] = num_before
            params["num_after"] = num_after
            if narrow is not None:
                params["narrow"] = list(narrow)
        data = self.request("GET", "/messages", params=params, timeout=timeout)
        raw_msgs = data.get("messages")
        if not isinstance(raw_msgs, list):
            raise ZulipTransportError(
                "Zulip /messages returned malformed messages list"
            )
        found_newest = bool(data.get("found_newest", True))
        return [m for m in raw_msgs if isinstance(m, dict)], found_newest

    def get_message(
        self, message_id: int, *, timeout: float | None = None
    ) -> dict[str, Any]:
        data = self.request(
            "GET",
            f"/messages/{message_id}",
            params={"apply_markdown": False},
            timeout=timeout,
        )
        msg = data.get("message")
        if not isinstance(msg, dict):
            raise ZulipTransportError("Zulip /messages/{id} returned malformed message")
        return msg

    def send_stream_message(
        self,
        stream_id: int,
        topic: str,
        content: str,
        *,
        queue_id: str | None = None,
        local_id: str | None = None,
        timeout: float | None = None,
    ) -> int:
        params: dict[str, Any] = {
            "type": "stream",
            "to": stream_id,
            "topic": topic,
            "content": content,
        }
        if queue_id and local_id:
            params["queue_id"] = queue_id
            params["local_id"] = local_id
        data = self.request("POST", "/messages", params=params, timeout=timeout)
        msg_id = data.get("id")
        if isinstance(msg_id, bool) or not isinstance(msg_id, int) or msg_id <= 0:
            raise ZulipTransportError(
                "Zulip POST /messages returned invalid message id"
            )
        return msg_id

    def get_stream_topic_entries(
        self, stream_id: int, *, timeout: float | None = None
    ) -> list[tuple[str, int]]:
        """Return `(name, max_id)` topic pairs via `GET /users/me/{id}/topics`."""
        data = self.request("GET", f"/users/me/{stream_id}/topics", timeout=timeout)
        raw_topics = data.get("topics")
        if not isinstance(raw_topics, list):
            raise ZulipTransportError(
                "Zulip /users/me/{id}/topics returned malformed topics list"
            )
        entries: list[tuple[str, int]] = []
        for item in raw_topics:
            if not isinstance(item, Mapping):
                continue
            name = item.get("name")
            if not isinstance(name, str):
                continue
            raw_max = item.get("max_id", 0)
            max_id = (
                raw_max
                if isinstance(raw_max, int)
                and not isinstance(raw_max, bool)
                and raw_max > 0
                else 0
            )
            entries.append((name, max_id))
        return entries

    def get_stream_topics(
        self, stream_id: int, *, timeout: float | None = None
    ) -> list[str]:
        """Return existing topic names in `stream_id` via `GET /users/me/{id}/topics`."""
        return [
            name
            for name, _ in self.get_stream_topic_entries(stream_id, timeout=timeout)
        ]

    def upload_file(
        self,
        filename: str,
        fp: io.BufferedIOBase,
        *,
        timeout: float | None = None,
    ) -> tuple[str, str]:
        """Upload one binary file via `POST /user_uploads` and return `(name, url)`."""
        eff_timeout = self._default_timeout if timeout is None else float(timeout)
        fp.seek(0)
        payload = fp.read()
        boundary = f"agentkit-chat-{secrets.token_hex(16)}"
        while boundary.encode("ascii") in payload:
            boundary = f"agentkit-chat-{secrets.token_hex(16)}"
        safe_hdr = (
            filename.replace("\\", "_")
            .replace('"', "_")
            .replace("\r", "")
            .replace("\n", "")
        )
        ctype = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        preamble = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="filename"; filename="{safe_hdr}"\r\n'
            f"Content-Type: {ctype}\r\n"
            f"\r\n"
        ).encode()
        epilogue = f"\r\n--{boundary}--\r\n".encode()
        body = preamble + payload + epilogue
        req = urllib.request.Request(
            f"{self._base_url}/user_uploads",
            data=body,
            headers={
                "Authorization": self._auth_header,
                "User-Agent": _USER_AGENT,
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(body)),
            },
            method="POST",
        )
        data = self._send_request(
            req, method="POST", path="/user_uploads", timeout=eff_timeout
        )
        raw_url = data.get("url") or data.get("uri")
        if not isinstance(raw_url, str) or not raw_url.strip():
            raise ZulipTransportError("Zulip POST /user_uploads returned invalid url")
        raw_name = data.get("filename")
        out_name = (
            raw_name.strip()
            if isinstance(raw_name, str) and raw_name.strip()
            else filename
        )
        return out_name, raw_url.strip()

    def edit_message(
        self, message_id: int, content: str, *, timeout: float | None = None
    ) -> None:
        self.request(
            "PATCH",
            f"/messages/{message_id}",
            params={"content": content},
            timeout=timeout,
        )

    def delete_message(self, message_id: int, *, timeout: float | None = None) -> None:
        self.request("DELETE", f"/messages/{message_id}", timeout=timeout)

    def set_typing(
        self,
        stream_id: int,
        topic: str,
        op: Literal["start", "stop"],
        *,
        timeout: float = 5.0,
    ) -> None:
        self.request(
            "POST",
            "/typing",
            params={
                "type": "stream",
                "stream_id": stream_id,
                "topic": topic,
                "op": op,
            },
            timeout=timeout,
        )
