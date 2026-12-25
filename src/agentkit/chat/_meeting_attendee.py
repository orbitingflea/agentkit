"""Attendee HTTP client, meeting URL classification, and message chunking."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from agentkit.chat._t3_client import NO_REDIRECT_OPENER, validate_http_url
from agentkit.chat._validate import check_seconds

__all__ = [
    "DEFAULT_MAX_CHAT_CHARS",
    "ENV_ATTENDEE_API_KEY",
    "ENV_MEETING_CONFIG",
    "ENV_MEETING_SECRET",
    "ENV_MEETING_SOCKET",
    "ENV_T3_TOKEN",
    "AttendeeClient",
    "AttendeeError",
    "ListenAddress",
    "MeetingPlatform",
    "detect_meeting_platform",
    "split_meeting_message",
]

MeetingPlatform = Literal["zoom", "google_meet"]

ENV_ATTENDEE_API_KEY = "AGENTKIT_CHAT_ATTENDEE_API_KEY"
ENV_MEETING_CONFIG = "AGENTKIT_CHAT_MEETING_CONFIG"
ENV_MEETING_SECRET = "AGENTKIT_CHAT_MEETING_SECRET"
ENV_MEETING_SOCKET = "AGENTKIT_CHAT_MEETING_SOCKET"
ENV_T3_TOKEN = "AGENTKIT_CHAT_T3_TOKEN"
DEFAULT_MAX_CHAT_CHARS = 1000

_MAX_RESPONSE_BYTES = 1024 * 1024
_WEBHOOK_TRIGGERS = (
    "bot.state_change",
    "chat_messages.update",
    "participant_events.join_leave",
)


class AttendeeError(RuntimeError):
    """Raised when an Attendee HTTP API call fails."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True, slots=True)
class ListenAddress:
    """Host and port for a local webhook or WebSocket listener."""

    host: str
    port: int


def detect_meeting_platform(url: str) -> MeetingPlatform:
    """Validate a Zoom or Google Meet URL and return its platform identifier."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("meeting_url must be a non-empty string")
    cleaned = url.strip()
    parts = urllib.parse.urlsplit(cleaned)
    if parts.scheme not in ("https", "http") or not parts.hostname:
        raise ValueError(f"meeting_url must be a valid http(s) URL: {url!r}")
    host = parts.hostname.lower().rstrip(".")
    if host == "zoom.us" or host.endswith(".zoom.us"):
        return "zoom"
    if host == "meet.google.com":
        return "google_meet"
    raise ValueError(
        f"unsupported meeting URL host {host!r}; expected zoom.us or meet.google.com"
    )


def split_meeting_message(
    text: str, max_chars: int = DEFAULT_MAX_CHAT_CHARS
) -> list[str]:
    """Split meeting chat text into chunks of at most `max_chars` characters."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]
    chunks: list[str] = []
    remaining = cleaned
    while len(remaining) > max_chars:
        cut = remaining.rfind("\n", 0, max_chars + 1)
        if cut < max_chars // 2:
            cut = remaining.rfind(" ", 0, max_chars + 1)
        if cut < max_chars // 2:
            cut = max_chars
        part = remaining[:cut].rstrip()
        if part:
            chunks.append(part)
        remaining = remaining[cut:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


class AttendeeClient:
    """Thin stdlib HTTP client for Attendee's public bot REST API."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: float = 20.0,
    ) -> None:
        cleaned, _ = validate_http_url(base_url, "attendee_url")
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("api_key must be a non-empty string")
        self._base_url = cleaned
        self._api_key = api_key.strip()
        self._timeout = float(check_seconds(timeout, "timeout", allow_zero=False))

    def _request(
        self, method: str, path: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        headers = {"Authorization": f"Token {self._api_key}"}
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            self._base_url + path,
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with NO_REDIRECT_OPENER.open(req, timeout=self._timeout) as resp:
                raw = resp.read(_MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            detail = exc.read(1024).decode("utf-8", errors="replace")
            exc.close()
            raise AttendeeError(
                f"Attendee {method} {path} failed: HTTP {exc.code}: {detail}",
                status=exc.code,
            ) from exc
        except OSError as exc:
            raise AttendeeError(f"Attendee {method} {path} failed: {exc}") from exc
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise AttendeeError(f"Attendee {method} {path} response exceeded limit")
        if not raw:
            return {}
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            raise AttendeeError(
                f"Attendee {method} {path} returned invalid JSON"
            ) from exc
        if not isinstance(decoded, dict):
            raise AttendeeError(f"Attendee {method} {path} returned non-object JSON")
        return decoded

    def create_bot(
        self,
        meeting_url: str,
        *,
        bot_name: str,
        webhook_url: str,
        websocket_url: str,
        zoom_oauth_connection_user_id: str | None = None,
        sample_rate: int = 16_000,
    ) -> dict[str, Any]:
        """Dispatch an Attendee bot to a Zoom or Google Meet URL."""
        platform = detect_meeting_platform(meeting_url)
        body: dict[str, Any] = {
            "meeting_url": meeting_url.strip(),
            "bot_name": bot_name,
            "recording_settings": {"format": "none"},
            "webhooks": [{"url": webhook_url, "triggers": list(_WEBHOOK_TRIGGERS)}],
            "websocket_settings": {
                "per_participant_audio": {
                    "url": websocket_url,
                    "sample_rate": sample_rate,
                }
            },
        }
        if platform == "zoom" and zoom_oauth_connection_user_id:
            body["zoom_settings"] = {
                "onbehalf_token": {
                    "zoom_oauth_connection_user_id": zoom_oauth_connection_user_id
                }
            }
        return self._request("POST", "/api/v1/bots", body)

    def send_chat_message(self, bot_id: str, message: str) -> dict[str, Any]:
        """Post one chat message to everyone in the bot's active meeting."""
        return self._request(
            "POST",
            f"/api/v1/bots/{urllib.parse.quote(bot_id, safe='')}/send_chat_message",
            {"message": message, "to": "everyone"},
        )

    def get_bot(self, bot_id: str) -> dict[str, Any]:
        """Fetch current state for `bot_id`."""
        return self._request(
            "GET", f"/api/v1/bots/{urllib.parse.quote(bot_id, safe='')}"
        )
