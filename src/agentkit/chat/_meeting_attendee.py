"""Attendee HTTP client and meeting URL classification."""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Literal

from agentkit.chat._t3_client import NO_REDIRECT_OPENER, validate_http_url
from agentkit.chat._validate import check_seconds

__all__ = [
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
]

MeetingPlatform = Literal["zoom", "google_meet"]

ENV_ATTENDEE_API_KEY = "AGENTKIT_CHAT_ATTENDEE_API_KEY"
ENV_MEETING_CONFIG = "AGENTKIT_CHAT_MEETING_CONFIG"
ENV_MEETING_SECRET = "AGENTKIT_CHAT_MEETING_SECRET"
ENV_MEETING_SOCKET = "AGENTKIT_CHAT_MEETING_SOCKET"
ENV_T3_TOKEN = "AGENTKIT_CHAT_T3_TOKEN"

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
            try:
                with NO_REDIRECT_OPENER.open(req, timeout=self._timeout) as resp:
                    raw = resp.read(_MAX_RESPONSE_BYTES + 1)
            except urllib.error.HTTPError as exc:
                detail = ""
                with exc, suppress(OSError, http.client.HTTPException):
                    detail = exc.read(1024).decode("utf-8", errors="replace")
                raise AttendeeError(
                    f"Attendee {method} {path} failed: HTTP {exc.code}: {detail}",
                    status=exc.code,
                ) from exc
        except (OSError, http.client.HTTPException) as exc:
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
            "metadata": {"bot_name": bot_name},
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

    def _request_bot(
        self,
        method: str,
        bot_id: str,
        action: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        bot = urllib.parse.quote(bot_id, safe="")
        return self._request(method, f"/api/v1/bots/{bot}/{action}", payload)

    def send_chat_message(self, bot_id: str, message: str) -> dict[str, Any]:
        """Post one chat message to everyone in the bot's active meeting."""
        payload = {"message": message, "to": "everyone"}
        return self._request_bot("POST", bot_id, "send_chat_message", payload)

    def leave(self, bot_id: str) -> None:
        """Tell the bot to leave its meeting."""
        self._request_bot("POST", bot_id, "leave", {})

    def participant_names(self, bot_id: str) -> dict[str, str]:
        """Return the names of everyone the bot has met in its meeting, by speaker id."""
        names: dict[str, str] = {}
        action = "participants"
        while True:
            page = self._request_bot("GET", bot_id, action)
            for person in page.get("results") or ():
                if isinstance(name := person.get("name"), str):
                    names[str(person.get("uuid"))] = name
            if not (following := page.get("next")):
                return names
            action = f"participants?{urllib.parse.urlsplit(following).query}"
