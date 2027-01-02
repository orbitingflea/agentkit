"""Shared T3 Code HTTP/WebSocket transport client and RPC helpers."""

from __future__ import annotations

import http.client
import io
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Generator, Sequence
from http.client import HTTPMessage
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, TypeVar

from agentkit.chat._attachments import Attachment
from agentkit.chat._t3_transport import CloseTracker
from agentkit.chat._types import SessionInvalidError
from agentkit.chat._validate import check_seconds, check_str

if TYPE_CHECKING:
    from websockets.sync.client import ClientConnection
    from websockets.sync.connection import Connection

_TICKET_PATH = "/api/auth/websocket-ticket/rpc"
_TURN_ENDPOINT_PATH = "/api/fork/voice/turn-endpoint"
_TURN_ENDPOINT_PREPARE_PATH = "/api/fork/voice/turn-endpoint/prepare"
_HTTP_MAX_BYTES = 64 * 1024
_MIME_TYPES = {
    ".gif": "image/gif",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".oga": "audio/ogg",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".wav": "audio/wav",
    ".weba": "audio/webm",
    ".pdf": "application/pdf",
}
_R = TypeVar("_R")
_WS_MAX_BYTES = 32 * 1024 * 1024
_OVERSIZE_RETRY_DELAY = 300.0
_PONG = json.dumps({"_tag": "Pong"})
_SESSION_INVALID_TAGS = frozenset(
    {"ProjectionStoreThreadNotFoundError", "ThreadManagementThreadNotFoundError"}
)
_SESSION_INVALID_MARKERS = (
    "No orchestration projection exists for thread",
    "is deleted.",
    "is archived.",
    "Thread not found",
)
# Effect encodes a failure as Fail.error / Die.defect, and a nested Error
# defect as {name, message, cause}; T3 adds `detail` on dispatch errors.
_CAUSE_KEYS = ("error", "defect", "cause", "message", "detail")
logger = logging.getLogger("agentkit.chat.t3code")


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    # Returning None makes urllib raise HTTPError instead of resending the
    # Bearer token to a redirect target.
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


class _TransientT3Error(RuntimeError):
    """A transport failure that an idempotent retry may fix."""


class _OversizeT3Error(RuntimeError):
    """A WebSocket 1009 (message too big) failure that retries will not fix."""


def validate_http_url(
    base_url: object, field: str = "base_url"
) -> tuple[str, urllib.parse.SplitResult]:
    """Validate an http(s) base URL with no query/fragment; return `(cleaned, parts)`."""
    cleaned = check_str(base_url, field).strip().rstrip("/")
    parts = urllib.parse.urlsplit(cleaned)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.query
        or parts.fragment
    ):
        raise ValueError(f"{field} must be an http(s) URL: {base_url!r}")
    return cleaned, parts


class T3Client:
    """Shared HTTP ticket + WebSocket RPC connector with deadline-bounded retries."""

    def __init__(
        self,
        *,
        base_url: str,
        token: str = "",
        timeout: float = 30.0,
        retry_delays: Sequence[float] = (1.0, 3.0, 6.0),
    ) -> None:
        cleaned_url, parts = validate_http_url(base_url)
        self._timeout = check_seconds(timeout, "timeout")
        self._retry_delays = tuple(
            check_seconds(delay, "retry_delays", allow_zero=True)
            for delay in retry_delays
        )
        ws_scheme = "wss" if parts.scheme == "https" else "ws"
        self._base_url = cleaned_url
        self._ws_url = f"{ws_scheme}://{parts.netloc}{parts.path}/ws"
        cleaned_token = check_str(token, "token")
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned_token):
            raise ValueError("token must not contain control characters")
        self._token = cleaned_token
        self._tracker = CloseTracker(_RejectRedirects())

    @property
    def timeout(self) -> float:
        return self._timeout

    @property
    def closed(self) -> bool:
        """Return whether `close()` has been called."""
        return self._tracker.closed

    def close(self) -> None:
        """Abort in-flight T3 HTTP and WebSocket calls and reject new ones."""
        self._tracker.close()

    def with_retries(self, attempt: Callable[[float], _R]) -> _R:
        """Run `attempt(deadline)` retrying transient transport errors until timeout."""
        self._tracker.check_open()
        # One deadline covers every attempt, so `timeout` caps the whole call.
        deadline = time.monotonic() + self._timeout
        for delay in self._retry_delays:
            try:
                return attempt(deadline)
            except _TransientT3Error as exc:
                self._tracker.check_open()
                if deadline - time.monotonic() <= delay:
                    raise
                logger.warning("T3 request failed; retrying in %.1fs: %s", delay, exc)
                self._tracker.wait(delay)
        self._tracker.check_open()
        return attempt(deadline)

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}"} if self._token else {}

    def fetch_ws_ticket(self, deadline: float) -> str:
        """Exchange the Bearer token for a single-use T3 WebSocket RPC ticket."""
        body = self._post(
            "websocket ticket", _TICKET_PATH, b"", self._auth_headers(), deadline
        )
        try:
            data = json.loads(body)
        except ValueError as exc:
            raise RuntimeError("T3 returned a malformed websocket ticket") from exc
        ticket = data.get("ticket") if isinstance(data, dict) else None
        if not isinstance(ticket, str) or not ticket:
            raise RuntimeError("T3 returned a malformed websocket ticket")
        return ticket

    def prepare_voice_turn_endpoint(self, *, timeout: float = 5.0) -> None:
        """Warm up the optional T3 Code fork voice turn-endpoint detector."""
        deadline = time.monotonic() + min(self._timeout, timeout)
        self._post(
            "voice turn-endpoint prepare",
            _TURN_ENDPOINT_PREPARE_PATH,
            b"",
            self._auth_headers(),
            deadline,
        )

    def detect_voice_turn_endpoint(
        self, wav_bytes: bytes, *, timeout: float = 0.5
    ) -> bool:
        """Ask the optional T3 Code fork endpoint whether `wav_bytes` ends a turn."""
        headers = {**self._auth_headers(), "Content-Type": "audio/wav"}
        deadline = time.monotonic() + min(self._timeout, timeout)
        body = self._post(
            "voice turn-endpoint",
            _TURN_ENDPOINT_PATH,
            wav_bytes,
            headers,
            deadline,
        )
        try:
            data = json.loads(body)
        except ValueError as exc:
            raise RuntimeError(
                "T3 returned a malformed voice turn-endpoint response"
            ) from exc
        match data:
            case {"complete": bool() as complete}:
                return complete
            case _:
                raise RuntimeError(
                    "T3 returned a malformed voice turn-endpoint response"
                )

    def upload(self, attachment: Attachment) -> dict[str, Any]:
        """Upload one open file and return its `message.dispatch` attachment record."""
        name, fp = attachment
        size = os.fstat(fp.fileno()).st_size
        mime = _MIME_TYPES.get(Path(name).suffix.lower(), "application/octet-stream")
        record = {
            "type": "image" if mime.startswith("image/") else "file",
            "name": name,
            "mimeType": mime,
            "sizeBytes": size,
        }
        headers = {
            "Content-Type": "application/octet-stream",
            "Content-Length": str(size),
        }

        def attempt(deadline: float) -> dict[str, Any]:
            with self.connect(deadline) as ws:
                match rpc(ws, "attachments.createUploadUrl", record, deadline):
                    case {
                        "attachmentId": str() as upload_id,
                        "relativeUrl": str() as path,
                    }:
                        pass
                    case _:
                        raise RuntimeError("T3 returned a malformed upload URL")
            fp.seek(0)
            self._post("attachment upload", path, fp, headers, deadline)
            return {**record, "id": upload_id}

        return self.with_retries(attempt)

    def _post(
        self,
        label: str,
        path: str,
        data: bytes | io.BufferedIOBase,
        headers: dict[str, str],
        deadline: float,
    ) -> bytes:
        request = urllib.request.Request(
            self._base_url + path, data=data, headers=headers, method="POST"
        )
        try:
            body = self._tracker.open_http(
                request, _remaining(deadline), _HTTP_MAX_BYTES + 1
            )
        except urllib.error.HTTPError as exc:
            exc.close()
            self._tracker.check_open()
            error = _TransientT3Error if 500 <= exc.code < 600 else RuntimeError
            raise error(f"T3 {label} request failed: HTTP {exc.code}") from exc
        except (OSError, http.client.HTTPException) as exc:
            self._tracker.check_open()
            raise _TransientT3Error(f"T3 {label} request failed: {exc}") from exc
        if len(body) > _HTTP_MAX_BYTES:
            raise RuntimeError(f"T3 {label} response is too large")
        return body

    def connect(self, deadline: float | None = None) -> ClientConnection:
        """Open a WebSocket RPC connection to T3 Code."""
        self._tracker.check_open()
        try:
            from websockets.exceptions import WebSocketException
            from websockets.sync.client import connect
        except ImportError as exc:
            raise RuntimeError(
                "T3Runtime needs the websockets package (agentkit[t3code])"
            ) from exc
        limit = time.monotonic() + self._timeout if deadline is None else deadline
        ticket = self.fetch_ws_ticket(limit)
        url = (
            f"{self._ws_url}?orchestrationProtocol=2"
            f"&wsTicket={urllib.parse.quote(ticket, safe='')}"
        )
        try:
            return connect(
                url,
                open_timeout=_remaining(limit),
                close_timeout=2.0,
                max_size=_WS_MAX_BYTES,
                create_connection=self._tracker.ws_connection_type(),
            )
        except (OSError, WebSocketException) as exc:
            self._tracker.check_open()
            raise _ws_error("T3 websocket connection failed", exc) from None


def rpc(
    ws: Connection,
    tag: str,
    payload: dict[str, Any],
    deadline: float,
) -> Any:
    """Send one Effect RPC request on `ws` and return its decoded `Success` value."""
    from websockets.exceptions import WebSocketException

    request_id = uuid.uuid4().hex
    request = {
        "_tag": "Request",
        "id": request_id,
        "tag": tag,
        "payload": payload,
        "headers": [],
    }
    try:
        ws.send(json.dumps(request, ensure_ascii=False))
        while True:
            raw = ws.recv(timeout=_remaining(deadline))
            try:
                decoded = json.loads(raw)
            except ValueError as exc:
                raise RuntimeError(f"T3 {tag} sent a malformed frame") from exc
            frames = decoded if isinstance(decoded, list) else [decoded]
            for frame in frames:
                kind = frame.get("_tag") if isinstance(frame, dict) else None
                if kind is None:
                    raise RuntimeError(f"T3 {tag} sent a malformed frame")
                if kind == "Ping":
                    ws.send(_PONG)
                elif kind in ("Defect", "ClientProtocolError"):
                    raise RuntimeError(f"T3 {tag} failed: {_summarize(frame)}")
                elif kind == "Exit" and frame.get("requestId") == request_id:
                    return _exit_value(tag, frame.get("exit"))
    except TimeoutError as exc:
        raise RuntimeError(f"T3 {tag} timed out") from exc
    except (OSError, WebSocketException) as exc:
        raise _ws_error(f"T3 {tag} failed", exc) from None


def stream(
    ws: Connection,
    tag: str,
    payload: dict[str, Any],
    timeout: Callable[[], float | None],
) -> Generator[tuple[str | bytes, list[Any]] | None]:
    """Subscribe to `tag` on `ws` and yield each raw frame with the values it brings.

    Yields None after `timeout()` seconds without a frame. Ends when T3 ends the
    stream, and raises `RuntimeError` when T3 refuses or breaks it.
    """
    request_id = uuid.uuid4().hex
    request = {
        "_tag": "Request",
        "id": request_id,
        "tag": tag,
        "payload": payload,
        "headers": [],
    }
    ack = json.dumps({"_tag": "Ack", "requestId": request_id})
    ws.send(json.dumps(request))
    while True:
        try:
            raw = ws.recv(timeout=timeout())
        except TimeoutError:
            yield None
            continue
        try:
            decoded = json.loads(raw)
        except ValueError as exc:
            raise RuntimeError(f"T3 {tag} sent a malformed frame") from exc
        for frame in decoded if isinstance(decoded, list) else [decoded]:
            kind = frame.get("_tag") if isinstance(frame, dict) else None
            if kind == "Ping":
                ws.send(_PONG)
            elif kind == "Chunk" and frame.get("requestId") == request_id:
                values = frame.get("values")
                yield raw, values if isinstance(values, list) else []
                ws.send(ack)
            elif kind in ("Defect", "ClientProtocolError"):
                raise RuntimeError(f"T3 {tag} failed: {_summarize(frame)}")
            elif kind == "Exit" and frame.get("requestId") == request_id:
                _exit_value(tag, frame.get("exit"))
                return


def live_thread(
    ws: Connection, session_id: str, deadline: float
) -> tuple[dict[str, Any], list[Any]]:
    """Return the live T3 thread and its recent messages, or raise if invalid."""
    projection = rpc(
        ws, "orchestration.getThreadProjection", {"threadId": session_id}, deadline
    )
    match projection:
        case {"thread": dict() as thread, "messages": list() as messages}:
            if (
                thread.get("deletedAt") is not None
                or thread.get("archivedAt") is not None
            ):
                raise SessionInvalidError(
                    f"T3 thread {session_id} is deleted or archived"
                )
            return thread, messages
        case _:
            raise RuntimeError("T3 returned a malformed thread projection")


def _ws_close_codes(exc: Exception) -> tuple[int | None, int | None]:
    rcvd = getattr(getattr(exc, "rcvd", None), "code", None)
    sent = getattr(getattr(exc, "sent", None), "code", None)
    return rcvd, sent


def _ws_error(prefix: str, exc: Exception) -> RuntimeError:
    detail, transient = _ws_error_detail(exc)
    if 1009 in _ws_close_codes(exc):
        return _OversizeT3Error(f"{prefix}: {detail}")
    error = _TransientT3Error if transient else RuntimeError
    return error(f"{prefix}: {detail}")


def _ws_error_detail(exc: Exception) -> tuple[str, bool]:
    """Return a log-safe detail and whether a retry may help."""
    # repr(InvalidStatus) carries the HTTP response, including headers and body.
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status, int):
        return f"HTTP {status}", 500 <= status < 600
    if isinstance(exc, (OSError, _TransientT3Error)):
        return str(exc), True
    rcvd, sent = _ws_close_codes(exc)
    if rcvd is not None or sent is not None:
        parts = [
            f"{label}={code:d}"
            for label, code in (("rcvd", rcvd), ("sent", sent))
            if code is not None
        ]
        return f"{type(exc).__name__} ({', '.join(parts)})", 1009 not in (rcvd, sent)
    return type(exc).__name__, True


def _exit_value(tag: str, exit_: object) -> Any:
    if isinstance(exit_, dict):
        if exit_.get("_tag") == "Success":
            return exit_.get("value")
        if exit_.get("_tag") == "Failure":
            cause = exit_.get("cause")
            if _is_session_invalid(cause):
                raise SessionInvalidError(f"T3 {tag} failed: {_summarize(cause)}")
            raise RuntimeError(f"T3 {tag} failed: {_summarize(cause)}")
    raise RuntimeError(f"T3 {tag} sent a malformed exit")


def _is_session_invalid(value: object) -> bool:
    if isinstance(value, str):
        return any(marker in value for marker in _SESSION_INVALID_MARKERS)
    if isinstance(value, list):
        return any(_is_session_invalid(item) for item in value)
    if not isinstance(value, dict):
        return False
    if (
        value.get("_tag") in _SESSION_INVALID_TAGS
        or value.get("name") in _SESSION_INVALID_TAGS
    ):
        return True
    return any(_is_session_invalid(value.get(key)) for key in _CAUSE_KEYS)


def _summarize(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)[:2000]


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise RuntimeError("T3 request timed out")
    return remaining
