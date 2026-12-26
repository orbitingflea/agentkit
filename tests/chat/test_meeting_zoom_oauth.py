"""Tests for Zoom OAuth callback and deauthorization webhook handling in meetings."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from support.attendee import FakeAttendee, receiver
from support.attendee import sample_meeting_config as _sample_config

from agentkit.chat._app import ENV_T3_TOKEN
from agentkit.chat._meeting_attendee import (
    ENV_ATTENDEE_API_KEY,
    ENV_ZOOM_SECRET_TOKEN,
    AttendeeClient,
)
from agentkit.chat._meeting_cli import cli_entrypoint, load_config
from agentkit.chat._meeting_zoom_oauth import ZoomOAuthCallbacks


def _http_call(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8")
        exc.close()
        return exc.code, text


def _zoom_headers(
    secret: str, raw_body: bytes, ts: str = "1700000000"
) -> dict[str, str]:
    sig = (
        "v0="
        + hmac.new(
            secret.encode(), f"v0:{ts}:".encode() + raw_body, hashlib.sha256
        ).hexdigest()
    )
    return {
        "Content-Type": "application/json",
        "x-zm-request-timestamp": ts,
        "x-zm-signature": sig,
    }


def test_zoom_oauth_routes_are_disabled_by_default(sock_dir: Path) -> None:
    with receiver(sock_dir / "meeting.sock") as srv:
        base = f"http://127.0.0.1:{srv.webhook_port}"
        assert _http_call(f"{base}/oauth/callback")[0] == 404
        assert _http_call(f"{base}/zoom/deauthorize")[0] == 404
        assert (
            _http_call(f"{base}/zoom/deauthorize", method="POST", body=b"{}")[0] == 403
        )


def test_zoom_oauth_callback_exchanges_code_and_escapes_errors(sock_dir: Path) -> None:
    attendee = FakeAttendee()
    try:
        client = AttendeeClient(base_url=attendee.base_url, api_key=attendee.api_key)
        callbacks = ZoomOAuthCallbacks(
            client=client,
            redirect_uri="https://meet.example.com/oauth/callback",
        )
        with receiver(sock_dir / "meeting.sock", zoom_oauth=callbacks) as srv:
            base = f"http://127.0.0.1:{srv.webhook_port}"
            status, body = _http_call(f"{base}/oauth/callback")
            assert status == 200 and "Ready" in body
            assert "/style.css" not in body and "href='/'" not in body

            status, body = _http_call(f"{base}/oauth/callback?error=%3Cbad%3E")
            assert status == 400 and "&lt;bad&gt;" in body and "<bad>" not in body

            status, body = _http_call(f"{base}/oauth/callback?code=auth-code-1")
            assert status == 200
            assert "zoc_1" in body and "zoom_user_1" in body
            assert attendee.created_zoom_connections == [
                {
                    "authorization_code": "auth-code-1",
                    "redirect_uri": "https://meet.example.com/oauth/callback",
                    "is_local_recording_token_supported": False,
                    "is_onbehalf_token_supported": True,
                }
            ]

            attendee.zoom_fail_status = 400
            status, body = _http_call(f"{base}/oauth/callback?code=expired")
            assert status == 502 and "Connection Failed" in body
    finally:
        attendee.close()


def test_zoom_deauthorize_verifies_signature_validates_and_deletes(
    sock_dir: Path,
) -> None:
    attendee = FakeAttendee()
    attendee.zoom_connections = [
        {"id": "zoc_a", "user_id": "u_alice", "account_id": "acct_1"},
        {"id": "zoc_b", "user_id": "u_bob", "account_id": "acct_2"},
        {"id": "zoc_c", "user_id": "u_alice", "account_id": "acct_1"},
    ]
    received_webhooks: list[dict[str, Any]] = []
    secret = "zoom-webhook-secret"
    try:
        client = AttendeeClient(base_url=attendee.base_url, api_key=attendee.api_key)
        callbacks = ZoomOAuthCallbacks(client=client, secret_token=secret)
        with receiver(
            sock_dir / "meeting.sock",
            zoom_oauth=callbacks,
            on_webhook=lambda payload: received_webhooks.append(dict(payload)),
        ) as srv:
            base = f"http://127.0.0.1:{srv.webhook_port}"

            status, body = _http_call(f"{base}/zoom/deauthorize")
            assert status == 200
            assert json.loads(body) == {
                "status": "ready",
                "endpoint": "zoom_deauthorize",
            }

            val_raw = json.dumps(
                {
                    "event": "endpoint.url_validation",
                    "payload": {"plainToken": "plain-123"},
                }
            ).encode()
            assert (
                _http_call(f"{base}/zoom/deauthorize", method="POST", body=val_raw)[0]
                == 401
            )

            status, body = _http_call(
                f"{base}/zoom/deauthorize",
                method="POST",
                body=val_raw,
                headers=_zoom_headers(secret, val_raw),
            )
            assert status == 200
            expected_enc = hmac.new(
                secret.encode(), b"plain-123", hashlib.sha256
            ).hexdigest()
            assert json.loads(body) == {
                "plainToken": "plain-123",
                "encryptedToken": expected_enc,
            }

            deauth_raw = json.dumps(
                {
                    "event": "app_deauthorized",
                    "payload": {"user_id": "u_alice", "account_id": "acct_1"},
                }
            ).encode()
            status, body = _http_call(
                f"{base}/zoom/deauthorize",
                method="POST",
                body=deauth_raw,
                headers=_zoom_headers(secret, deauth_raw),
            )
            assert status == 200
            assert json.loads(body) == {
                "ok": True,
                "deleted_connections": ["zoc_a", "zoc_c"],
            }
            assert [c["id"] for c in attendee.zoom_connections] == ["zoc_b"]

            acct_raw = json.dumps(
                {
                    "event": "app_deauthorized",
                    "payload": {"account_id": "acct_2"},
                }
            ).encode()
            status, body = _http_call(
                f"{base}/zoom/deauthorize",
                method="POST",
                body=acct_raw,
                headers=_zoom_headers(secret, acct_raw),
            )
            assert status == 200
            assert json.loads(body) == {"ok": True, "deleted_connections": ["zoc_b"]}
            assert attendee.zoom_connections == []

            other_raw = json.dumps({"event": "meeting.ended", "payload": {}}).encode()
            status, body = _http_call(
                f"{base}/zoom/deauthorize",
                method="POST",
                body=other_raw,
                headers=_zoom_headers(secret, other_raw),
            )
            assert status == 200
            assert json.loads(body) == {"ok": True, "ignored_event": "meeting.ended"}

            attendee.zoom_fail_status = 500
            status, body = _http_call(
                f"{base}/zoom/deauthorize",
                method="POST",
                body=deauth_raw,
                headers=_zoom_headers(secret, deauth_raw),
            )
            assert status == 502 and json.loads(body) == {"error": "attendee_failed"}

            hook_raw = json.dumps({"trigger": "bot.state_change"}).encode()
            status, _ = _http_call(
                f"{base}/hook?token=tok", method="POST", body=hook_raw
            )
            assert status == 200
            assert received_webhooks == [{"trigger": "bot.state_change"}]
    finally:
        attendee.close()


def test_zoom_deauthorize_skips_newer_reconnections_and_meets_deadline(
    sock_dir: Path,
) -> None:
    attendee = FakeAttendee()
    attendee.zoom_connections = [
        {
            "id": "zoc_old",
            "user_id": "u_alice",
            "account_id": "acct_1",
            "created_at": "2026-12-25T01:00:00Z",
        },
        {
            "id": "zoc_new",
            "user_id": "u_alice",
            "account_id": "acct_1",
            "created_at": "2026-12-25T02:00:00Z",
        },
    ]
    secret = "zoom-webhook-secret"
    try:
        client = AttendeeClient(base_url=attendee.base_url, api_key=attendee.api_key)
        callbacks = ZoomOAuthCallbacks(
            client=client, secret_token=secret, deauthorize_ack_timeout=0.15
        )
        with receiver(sock_dir / "meeting.sock", zoom_oauth=callbacks) as srv:
            base = f"http://127.0.0.1:{srv.webhook_port}"
            retry_raw = json.dumps(
                {
                    "event": "app_deauthorized",
                    "payload": {
                        "user_id": "u_alice",
                        "account_id": "acct_1",
                        "deauthorization_time": "2026-12-25T01:30:00.000Z",
                    },
                }
            ).encode()
            status, body = _http_call(
                f"{base}/zoom/deauthorize",
                method="POST",
                body=retry_raw,
                headers=_zoom_headers(secret, retry_raw),
            )
            assert status == 200
            assert json.loads(body) == {
                "ok": True,
                "deleted_connections": ["zoc_old"],
            }
            assert [c["id"] for c in attendee.zoom_connections] == ["zoc_new"]

            attendee.zoom_delay = 0.4
            slow_raw = json.dumps(
                {
                    "event": "app_deauthorized",
                    "payload": {
                        "user_id": "u_alice",
                        "account_id": "acct_1",
                        "deauthorization_time": "2026-12-25T03:00:00.000Z",
                    },
                }
            ).encode()
            started = time.monotonic()
            status, body = _http_call(
                f"{base}/zoom/deauthorize",
                method="POST",
                body=slow_raw,
                headers=_zoom_headers(secret, slow_raw),
            )
            elapsed = time.monotonic() - started
            assert status == 504 and json.loads(body) == {"error": "attendee_timeout"}
            assert elapsed < 0.35
            deadline = time.monotonic() + 2.0
            while attendee.zoom_connections and time.monotonic() < deadline:
                time.sleep(0.05)
            assert attendee.zoom_connections == []

            attendee.zoom_delay = 0.0
            status, body = _http_call(
                f"{base}/zoom/deauthorize",
                method="POST",
                body=slow_raw,
                headers=_zoom_headers(secret, slow_raw),
            )
            assert status == 200 and json.loads(body) == {
                "ok": True,
                "deleted_connections": [],
            }
    finally:
        attendee.close()


def test_zoom_deauthorize_timeout_before_attendee_failure_allows_retry(
    sock_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    attendee = FakeAttendee()
    attendee.zoom_connections = [
        {
            "id": "zoc_stalled",
            "user_id": "u_alice",
            "account_id": "acct_1",
            "created_at": "2026-12-25T01:00:00Z",
        }
    ]
    attendee.zoom_delay = 0.3
    attendee.zoom_fail_status = 500
    secret = "zoom-webhook-secret"
    try:
        client = AttendeeClient(base_url=attendee.base_url, api_key=attendee.api_key)
        callbacks = ZoomOAuthCallbacks(
            client=client, secret_token=secret, deauthorize_ack_timeout=0.15
        )
        with receiver(sock_dir / "meeting.sock", zoom_oauth=callbacks) as srv:
            base = f"http://127.0.0.1:{srv.webhook_port}"
            deauth_raw = json.dumps(
                {
                    "event": "app_deauthorized",
                    "payload": {
                        "user_id": "u_alice",
                        "account_id": "acct_1",
                        "deauthorization_time": "2026-12-25T02:00:00.000Z",
                    },
                }
            ).encode()
            with caplog.at_level(logging.WARNING, logger="agentkit.chat.meeting"):
                started = time.monotonic()
                status, body = _http_call(
                    f"{base}/zoom/deauthorize",
                    method="POST",
                    body=deauth_raw,
                    headers=_zoom_headers(secret, deauth_raw),
                )
                elapsed = time.monotonic() - started
                assert status == 504
                assert json.loads(body) == {"error": "attendee_timeout"}
                assert elapsed < 0.35

                deadline = time.monotonic() + 2.0
                while (
                    not any(
                        "Failed to delete Zoom OAuth connections" in rec.message
                        for rec in caplog.records
                    )
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.02)
                assert any(
                    "Failed to delete Zoom OAuth connections" in rec.message
                    for rec in caplog.records
                )
            assert [c["id"] for c in attendee.zoom_connections] == ["zoc_stalled"]

            attendee.zoom_delay = 0.0
            attendee.zoom_fail_status = None
            status, body = _http_call(
                f"{base}/zoom/deauthorize",
                method="POST",
                body=deauth_raw,
                headers=_zoom_headers(secret, deauth_raw),
            )
            assert status == 200
            assert json.loads(body) == {
                "ok": True,
                "deleted_connections": ["zoc_stalled"],
            }
            assert attendee.zoom_connections == []
    finally:
        attendee.close()


def test_zoom_oauth_config_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = _sample_config(tmp_path) | {
        "zoom_oauth_redirect_uri": "https://meet.example.com/oauth/callback"
    }
    path = tmp_path / "meeting.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    loaded = load_config(path)
    assert loaded.zoom_oauth_redirect_uri == "https://meet.example.com/oauth/callback"

    for bad_uri in (
        "https://meet.example.com/",
        "https://meet.example.com/healthz",
        "https://meet.example.com/zoom/deauthorize",
        "https://meet.example.com/hook",
    ):
        path.write_text(
            json.dumps(_sample_config(tmp_path) | {"zoom_oauth_redirect_uri": bad_uri}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="zoom_oauth_redirect_uri"):
            load_config(path)

    conflict = _sample_config(tmp_path) | {
        "webhook_url": "https://meet.example.com/zoom/deauthorize"
    }
    path.write_text(json.dumps(conflict), encoding="utf-8")
    monkeypatch.setenv(ENV_ATTENDEE_API_KEY, "key")
    monkeypatch.setenv(ENV_T3_TOKEN, "tok")
    monkeypatch.setenv(ENV_ZOOM_SECRET_TOKEN, "zoom-sec")
    assert cli_entrypoint(["--config", str(path)]) == 2
    assert "/zoom/deauthorize" in capsys.readouterr().err


def test_zoom_oauth_deauthorize_post_after_close_returns_503() -> None:
    attendee = FakeAttendee()
    try:
        client = AttendeeClient(base_url=attendee.base_url, api_key=attendee.api_key)
        callbacks = ZoomOAuthCallbacks(client=client, secret_token="zoom-sec")
        callbacks.close()
        raw = json.dumps(
            {
                "event": "app_deauthorized",
                "payload": {"user_id": "u1", "account_id": "a1"},
            }
        ).encode("utf-8")
        hdrs = _zoom_headers("zoom-sec", raw)
        status, body, _ = callbacks.handle_deauthorize_post(
            raw,
            timestamp=hdrs["x-zm-request-timestamp"],
            signature=hdrs["x-zm-signature"],
        )
        assert status == 503
        assert json.loads(body) == {"error": "shutting_down"}
    finally:
        attendee.close()
