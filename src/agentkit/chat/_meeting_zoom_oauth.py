"""Zoom OAuth authorization callback and deauthorization webhook handlers."""

from __future__ import annotations

import hashlib
import hmac
import html
import json
import logging
import urllib.parse
from collections.abc import Mapping
from typing import Any

from agentkit.chat._meeting_attendee import AttendeeClient, AttendeeError

__all__ = ["DEFAULT_ZOOM_DEAUTHORIZE_PATH", "ZoomOAuthCallbacks"]

logger = logging.getLogger("agentkit.chat.meeting")
DEFAULT_ZOOM_DEAUTHORIZE_PATH = "/zoom/deauthorize"
_HTML_TYPE = "text/html; charset=utf-8"
_JSON_TYPE = "application/json; charset=utf-8"


def _verify_zoom_signature(
    *, timestamp: str, signature: str, raw_body: bytes, secret_token: str
) -> bool:
    if not timestamp or not signature or not secret_token:
        return False
    message = f"v0:{timestamp}:".encode() + raw_body
    expected = (
        "v0=" + hmac.new(secret_token.encode(), message, hashlib.sha256).hexdigest()
    )
    return hmac.compare_digest(expected, signature)


def _html_response(status: int, title: str, body: str) -> tuple[int, bytes, str]:
    page = (
        f"<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title>"
        f"<link rel='stylesheet' href='/style.css'></head><body>"
        f"<h1>{html.escape(title)}</h1><p>{body}</p>"
        f"<p><a href='/'>Back</a></p></body></html>"
    ).encode()
    return status, page, _HTML_TYPE


def _json_response(status: int, payload: Mapping[str, Any]) -> tuple[int, bytes, str]:
    return status, json.dumps(payload, ensure_ascii=False).encode(), _JSON_TYPE


class ZoomOAuthCallbacks:
    """Handles Zoom OAuth redirects and signed deauthorization webhooks via Attendee."""

    def __init__(
        self,
        *,
        client: AttendeeClient,
        redirect_uri: str | None = None,
        secret_token: str | None = None,
        deauthorize_path: str = DEFAULT_ZOOM_DEAUTHORIZE_PATH,
    ) -> None:
        self._client = client
        self._redirect_uri = redirect_uri.strip() if redirect_uri else None
        self._secret_token = secret_token.strip() if secret_token else None
        self._deauthorize_path = deauthorize_path

    @property
    def oauth_path(self) -> str | None:
        """Return the registered OAuth callback path, or `None` if disabled."""
        if not self._redirect_uri:
            return None
        return urllib.parse.urlsplit(self._redirect_uri).path or None

    @property
    def deauthorize_path(self) -> str | None:
        """Return the Zoom deauthorization path, or `None` if disabled."""
        return self._deauthorize_path if self._secret_token else None

    def handle_oauth_callback(self, query: str) -> tuple[int, bytes, str]:
        """Exchange a Zoom OAuth authorization code with Attendee and return HTML."""
        if not self._redirect_uri:
            return _json_response(404, {"error": "not_found"})
        qs = urllib.parse.parse_qs(query, keep_blank_values=False)
        if "error" in qs:
            err = html.escape(qs["error"][0])
            return _html_response(
                400,
                "Authorization Cancelled",
                f"Zoom returned error: <code>{err}</code>.",
            )
        code = (qs.get("code") or [""])[0].strip()
        if not code:
            return _html_response(
                200,
                "Zoom OAuth Callback",
                "Ready to receive Zoom authorization redirects.",
            )
        try:
            data = self._client.create_zoom_oauth_connection(
                authorization_code=code,
                redirect_uri=self._redirect_uri,
            )
        except AttendeeError as exc:
            logger.warning("Zoom OAuth connection creation failed: %s", exc)
            return _html_response(
                502,
                "Connection Failed",
                f"Attendee rejected authorization: <pre>{html.escape(str(exc))}</pre>",
            )
        conn_id = html.escape(str(data.get("id", "")))
        user_id = html.escape(str(data.get("user_id", "")))
        return _html_response(
            200,
            "Zoom Connected",
            f"Your Zoom account is connected for On-Behalf-Of meeting joins "
            f"(connection <code>{conn_id}</code>, user <code>{user_id}</code>). "
            f"You may close this tab.",
        )

    def handle_deauthorize_get(self) -> tuple[int, bytes, str]:
        """Report readiness for the Zoom deauthorization webhook endpoint."""
        return _json_response(200, {"status": "ready", "endpoint": "zoom_deauthorize"})

    def handle_deauthorize_post(
        self, raw_body: bytes, *, timestamp: str, signature: str
    ) -> tuple[int, bytes, str]:
        """Verify a Zoom webhook request and process URL validation or deauthorization."""
        if not self._secret_token:
            return _json_response(404, {"error": "not_found"})
        if not _verify_zoom_signature(
            timestamp=timestamp,
            signature=signature,
            raw_body=raw_body,
            secret_token=self._secret_token,
        ):
            logger.warning(
                "Rejected Zoom deauthorization webhook with invalid signature"
            )
            return _json_response(401, {"error": "invalid_signature"})
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return _json_response(400, {"error": "invalid_json"})
        if not isinstance(payload, dict):
            return _json_response(400, {"error": "invalid_payload"})
        event_type = payload.get("event")
        raw_ev = payload.get("payload")
        ev = raw_ev if isinstance(raw_ev, dict) else {}
        if event_type == "endpoint.url_validation":
            plain_token = ev.get("plainToken")
            if not isinstance(plain_token, str) or not plain_token:
                return _json_response(400, {"error": "missing_plain_token"})
            encrypted = hmac.new(
                self._secret_token.encode(), plain_token.encode(), hashlib.sha256
            ).hexdigest()
            return _json_response(
                200, {"plainToken": plain_token, "encryptedToken": encrypted}
            )
        if event_type == "app_deauthorized":
            user_id = ev.get("user_id") if isinstance(ev.get("user_id"), str) else None
            account_id = (
                ev.get("account_id") if isinstance(ev.get("account_id"), str) else None
            )
            try:
                deleted = self._client.delete_zoom_oauth_connections(
                    user_id=user_id, account_id=account_id
                )
            except AttendeeError as exc:
                logger.warning("Failed to delete Zoom OAuth connections: %s", exc)
                return _json_response(502, {"error": "attendee_failed"})
            logger.info(
                "Processed Zoom app_deauthorized webhook (deleted %d connection(s))",
                len(deleted),
            )
            return _json_response(200, {"ok": True, "deleted_connections": deleted})
        return _json_response(200, {"ok": True, "ignored_event": event_type})
