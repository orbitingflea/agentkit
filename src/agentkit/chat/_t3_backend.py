"""Direct stdlib HTTP `ExternalBackend` for T3 Code's `/api/chat/*` API."""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import UTC, datetime
from typing import Any

from agentkit.chat._external import (
    ExternalNotFoundError,
    parse_external_channel,
    validate_prefix,
)
from agentkit.chat._leak_guard import check_outbound_text
from agentkit.chat._listing import (
    _LINE_BREAK_RE,
    ListStatus,
    _one_line,
    check_list_status,
    validate_limit,
)
from agentkit.chat._t3_client import NO_REDIRECT_OPENER, validate_http_url
from agentkit.chat._types import Channel, ListedThread, Thread, ThreadPage

_THREADS_PATH = "/api/chat/threads"
_MAX_LIST_LIMIT = 200
_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_MAX_ERROR_BYTES = 4096
_MAX_REQUEST_ID_CHARS = 256
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class T3ChatBackend:
    """Direct read-write `ExternalBackend` backed by T3's published `/api/chat/*` API.

    Writes no local JSONL files and keeps native T3 thread and message IDs.
    """

    def __init__(
        self,
        *,
        base_url: str,
        token: str,
        prefix: str = "t3",
        timeout: float = 30.0,
    ) -> None:
        cleaned_url, _ = validate_http_url(base_url)
        if not isinstance(token, str):
            raise TypeError("token must be a string")
        cleaned_token = token.strip()
        if not cleaned_token or _CONTROL_RE.search(cleaned_token):
            raise ValueError("token must be a non-empty string without control chars")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a finite positive number")
        self._base_url = cleaned_url
        self._token = cleaned_token
        self._prefix = validate_prefix(prefix)
        self._timeout = float(timeout)

    @property
    def prefix(self) -> str:
        """Channel prefix handled by this backend (defaults to `'t3'`)."""
        return self._prefix

    def list_channels(self) -> list[Channel]:
        """Return the top-level channel advertised for this T3 Chat backend."""
        return [Channel(self._prefix, "T3 Chat")]

    def list_threads(
        self,
        channel: str | None = None,
        *,
        status: ListStatus = "open",
        limit: int | None = None,
    ) -> ThreadPage:
        """Return structured thread rows from T3 Chat (requesting up to 200 rows)."""
        checked_status = check_list_status(status)
        validate_limit(limit)
        project_id = parse_external_channel(self._prefix, channel)
        params: dict[str, str] = {
            "status": checked_status,
            "limit": str(_MAX_LIST_LIMIT),
        }
        if project_id is not None:
            params["projectId"] = project_id
        query = urllib.parse.urlencode(params)
        data = self._request_json("GET", f"{_THREADS_PATH}?{query}")
        raw_threads = _expect_api_list(data.get("threads"), "threads list")
        complete = len(raw_threads) < _MAX_LIST_LIMIT
        items = raw_threads[:limit] if limit is not None else raw_threads
        rows = tuple(_parse_listed_thread(self._prefix, item) for item in items)
        return ThreadPage(threads=rows, complete=complete)

    def read_thread(
        self,
        ref: str,
        channel: str | None = None,
        *,
        limit: int | None = None,
    ) -> str:
        """Read published messages from a native T3 Chat thread."""
        thread_ref = _require_non_empty_str(ref, "thread")
        validate_limit(limit)
        project_id = parse_external_channel(self._prefix, channel)
        path = f"{_THREADS_PATH}/{urllib.parse.quote(thread_ref, safe='')}/messages"
        if limit is not None:
            path = f"{path}?{urllib.parse.urlencode({'limit': str(limit)})}"
        data = self._request_json("GET", path, not_found_ref=thread_ref)
        if project_id is not None:
            thread_meta = data.get("thread")
            if (
                not isinstance(thread_meta, dict)
                or thread_meta.get("projectId") != project_id
            ):
                raise ExternalNotFoundError(
                    f"Unknown thread {thread_ref!r} in channel {channel!r}"
                )
        raw_messages = _expect_api_list(data.get("messages"), "messages list")
        items = raw_messages[-limit:] if limit is not None else raw_messages
        return _format_t3_messages(items)

    def open_thread(
        self,
        channel: str,
        *,
        title: str,
        text: str = "",
        request_id: str | None = None,
    ) -> Thread:
        """Create a native T3 Chat thread in `t3` or `t3:<projectId>`."""
        project_id = parse_external_channel(self._prefix, channel)
        checked_title = _require_non_empty_str(title, "title")
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        check_outbound_text(checked_title, field="title")
        check_outbound_text(text, field="text")
        payload: dict[str, Any] = {
            "title": checked_title,
            "requestId": _resolve_request_id(request_id),
        }
        if project_id is not None:
            payload["projectId"] = project_id
        if text:
            payload["text"] = text
        data = self._request_json("POST", _THREADS_PATH, body=payload)
        thread_id = _require_api_str(data.get("threadId"), "threadId")
        return Thread(id=thread_id, key=thread_id, title=checked_title, status="open")

    def post(
        self,
        ref: str,
        channel: str,
        *,
        text: str,
        author: str | None = None,
        request_id: str | None = None,
    ) -> str:
        """Post a message to a native T3 Chat thread and return its native message ID."""
        thread_ref = _require_non_empty_str(ref, "thread")
        project_id = parse_external_channel(self._prefix, channel)
        checked_text = _require_non_empty_str(text, "text")
        check_outbound_text(checked_text, field="text")
        payload: dict[str, Any] = {
            "text": checked_text,
            "requestId": _resolve_request_id(request_id),
        }
        if project_id is not None:
            payload["projectId"] = project_id
        if author is not None:
            if not isinstance(author, str):
                raise TypeError("author must be a string")
            check_outbound_text(author, field="author")
            clean_author = _CONTROL_RE.sub("", author).strip()
            if clean_author:
                if clean_author != author:
                    check_outbound_text(clean_author, field="author")
                payload["author"] = clean_author
        path = f"{_THREADS_PATH}/{urllib.parse.quote(thread_ref, safe='')}/messages"
        data = self._request_json(
            "POST",
            path,
            body=payload,
            not_found_ref=thread_ref,
            not_found_channel=channel if project_id is not None else None,
        )
        return _require_api_str(data.get("messageId"), "messageId")

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        not_found_ref: str | None = None,
        not_found_channel: str | None = None,
    ) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/json",
        }
        encoded: bytes | None = None
        if body is not None:
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            f"{self._base_url}{path}",
            data=encoded,
            headers=headers,
            method=method,
        )
        try:
            with NO_REDIRECT_OPENER.open(request, timeout=self._timeout) as response:
                raw = response.read(_MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            detail = _read_error_detail(exc)
            exc.close()
            if exc.code == 404:
                if not_found_ref is not None and not_found_channel is not None:
                    msg = (
                        f"Unknown thread {not_found_ref!r} "
                        f"in channel {not_found_channel!r}"
                    )
                elif not_found_ref is not None:
                    msg = f"Unknown thread: {not_found_ref!r}"
                else:
                    msg = detail or "T3 Chat resource not found"
                raise ExternalNotFoundError(msg) from exc
            if exc.code == 400:
                raise ValueError(detail or "T3 Chat API rejected request") from exc
            if 300 <= exc.code < 400:
                raise RuntimeError(
                    f"T3 Chat API redirect rejected: HTTP {exc.code}"
                ) from exc
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(
                f"T3 Chat API request failed: HTTP {exc.code}{suffix}"
            ) from exc
        except OSError as exc:
            raise RuntimeError(f"T3 Chat API request failed: {exc}") from exc
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise RuntimeError("T3 Chat API response is too large")
        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            raise RuntimeError("T3 Chat API returned malformed JSON") from exc
        return _expect_api_dict(parsed, "JSON object")


def _read_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read(_MAX_ERROR_BYTES)
    except OSError:
        return ""
    if not raw:
        return ""
    try:
        data = json.loads(raw)
    except ValueError:
        return raw.decode("utf-8", errors="replace").strip()
    if isinstance(data, dict):
        message = data.get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()
        code = data.get("code")
        if isinstance(code, str) and code.strip():
            return code.strip()
    return ""


def _resolve_request_id(request_id: str | None) -> str:
    if request_id is None:
        return str(uuid.uuid4())
    if not isinstance(request_id, str):
        raise TypeError("request_id must be a string")
    cleaned = request_id.strip()
    if not cleaned or len(cleaned) > _MAX_REQUEST_ID_CHARS:
        raise ValueError(
            f"request_id must be a non-empty string of at most {_MAX_REQUEST_ID_CHARS} chars"
        )
    return cleaned


def _require_non_empty_str(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if not value.strip():
        raise ValueError(f"{field} must be non-empty")
    return value


def _require_api_str(value: object, field: str) -> str:
    if isinstance(value, str) and value:
        return value
    raise RuntimeError(f"T3 Chat API returned malformed {field}")


def _expect_api_str(value: object, field: str) -> str:
    if isinstance(value, str):
        return value
    raise RuntimeError(f"T3 Chat API returned malformed {field}")


def _expect_api_dict(value: object, field: str) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    raise RuntimeError(f"T3 Chat API returned malformed {field}")


def _expect_api_list(value: object, field: str) -> list[Any]:
    if isinstance(value, list):
        return value
    raise RuntimeError(f"T3 Chat API returned malformed {field}")


def _parse_updated_at(value: object) -> float:
    if not isinstance(value, str) or not value:
        return 0.0
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return 0.0
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def _parse_listed_thread(prefix: str, raw_item: Any) -> ListedThread:
    item = _expect_api_dict(raw_item, "thread entry")
    thread_id = _require_api_str(item.get("id"), "thread.id")
    project_id = item.get("projectId")
    project_name = item.get("projectName")
    status = _expect_api_str(item.get("status", "open"), "thread status")
    title = _expect_api_str(item.get("title", ""), "thread title")
    busy = item.get("busy", False) is True
    if isinstance(project_id, str) and project_id:
        ch_id = f"{prefix}:{project_id}"
        label = (
            project_name
            if isinstance(project_name, str)
            and project_name.strip()
            and project_name != project_id
            else ""
        )
    else:
        ch_id = prefix
        label = "T3 Chat"
    return ListedThread(
        channel_id=ch_id,
        channel_label=label,
        id=thread_id,
        key=thread_id,
        status=status,
        title=title,
        active_at=_parse_updated_at(item.get("updatedAt")),
        busy=busy,
    )


def _format_t3_messages(items: list[Any]) -> str:
    lines: list[str] = []
    for raw_item in items:
        item = _expect_api_dict(raw_item, "message entry")
        msg_id = _require_api_str(item.get("id"), "message.id")
        role = _require_api_str(item.get("role"), "message.role")
        text = _expect_api_str(item.get("text", ""), "message text")
        author = item.get("author")
        role_label = _one_line(role)
        if isinstance(author, str) and author.strip():
            role_label = f"{role_label} ({_one_line(author.strip())})"
        parts = [text] if text else []
        attachments = item.get("attachments", [])
        for att in _expect_api_list(attachments, "message attachments"):
            parts.append(_format_attachment(att))
        body = _LINE_BREAK_RE.sub("\n  ", "\n".join(parts))
        lines.append(f"[{_one_line(msg_id)}] {role_label}: {body}")
    return "\n".join(lines)


def _format_attachment(raw_att: Any) -> str:
    att = _expect_api_dict(raw_att, "attachment")
    name = att.get("name")
    att_type = att.get("type")
    asset_url = att.get("assetUrl")
    label = _one_line(name) if isinstance(name, str) and name else "attachment"
    meta: list[str] = []
    if isinstance(att_type, str) and att_type:
        meta.append(f"type={_one_line(att_type)}")
    if isinstance(asset_url, str) and asset_url:
        meta.append(f"url={_one_line(asset_url)}")
    if meta:
        return f"[attachment] {label} ({', '.join(meta)})"
    return f"[attachment] {label}"
