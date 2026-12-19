"""Tests for zero-dep stdlib `ZulipClient` and outbound 429/5xx/redirect rules."""

from __future__ import annotations

import pytest
from support.zulip_server import FakeZulipServer

from agentkit.chat import DeliveryUnknown, PartialDelivery
from agentkit.chat.zulip import (
    ZulipAdapter,
    ZulipApiError,
    ZulipClient,
    ZulipCredentials,
    ZulipTransportError,
)


def test_client_basic_auth_and_rejects_redirects() -> None:
    with FakeZulipServer() as srv:
        srv.add_stream(10, "dev")
        client = ZulipClient(srv.credentials, timeout=5.0)
        reg = client.register(event_types=["message"])
        assert reg["queue_id"] == "q-1"
        # `empty_topic_name` must NOT be declared in client_capabilities.
        assert "empty_topic_name" not in srv.register_calls[0]["client_capabilities"]
        assert srv.register_calls[0]["apply_markdown"] == "false"

        # Invalid credentials raise ZulipApiError(401).
        bad_creds = ZulipCredentials(site=srv.url, email=srv.email, api_key="wrong-key")
        bad_client = ZulipClient(bad_creds, timeout=5.0)
        with pytest.raises(ZulipApiError) as exc_info:
            bad_client.register(event_types=["message"])
        assert exc_info.value.status == 401
        assert "wrong-key" not in str(exc_info.value)

        # Redirects are rejected without forwarding Basic Auth to redirect target.
        srv.queue_fault("POST", "/api/v1/messages", "redirect")
        with pytest.raises(ZulipApiError) as redir_exc:
            client.send_stream_message(10, "bug", "hello")
        assert redir_exc.value.status == 302
        assert not any(r["path"] == "/api/v1/redirected" for r in srv.requests)


def test_429_retries_once_within_budget_and_never_raises_delivery_unknown() -> None:
    sleeps: list[float] = []
    with FakeZulipServer() as srv:
        srv.add_stream(10, "dev")
        adapter = ZulipAdapter(
            credentials=srv.credentials,
            streams=[10],
            send_timeout=5.0,
            sleep=sleeps.append,
        )
        # First 429 sleeps retry-after and succeeds on retry.
        srv.queue_fault(
            "POST",
            "/api/v1/messages",
            429,
            {
                "result": "error",
                "code": "RATE_LIMIT_HIT",
                "msg": "slow",
                "retry-after": 0.25,
            },
        )
        ext_id = adapter.send("zulip-10", "bug", "after retry")
        assert ext_id == "100"
        assert sleeps == [0.25]

        # 429 with retry-after exceeding send_timeout fails immediately (not DeliveryUnknown).
        sleeps.clear()
        srv.queue_fault(
            "POST",
            "/api/v1/messages",
            429,
            {
                "result": "error",
                "code": "RATE_LIMIT_HIT",
                "msg": "slow",
                "retry-after": 60.0,
            },
        )
        with pytest.raises(ZulipApiError) as exc_info:
            adapter.send("zulip-10", "bug", "too slow")
        assert exc_info.value.status == 429
        assert sleeps == []

        # Back-to-back 429 retries at most once, then raises ZulipApiError (not DeliveryUnknown).
        for _ in range(2):
            srv.queue_fault(
                "POST",
                "/api/v1/messages",
                429,
                {
                    "result": "error",
                    "code": "RATE_LIMIT_HIT",
                    "msg": "slow",
                    "retry-after": 0.1,
                },
            )
        with pytest.raises(ZulipApiError) as second_exc:
            adapter.send("zulip-10", "bug", "still throttled")
        assert second_exc.value.status == 429
        assert sleeps == [0.1]


def test_5xx_and_connection_drop_raise_delivery_unknown_without_retry() -> None:
    with FakeZulipServer(max_message_length=10) as srv:
        srv.add_stream(10, "dev")
        adapter = ZulipAdapter(
            credentials=srv.credentials, streams=[10], send_timeout=5.0
        )
        # 502 on first chunk -> DeliveryUnknown with visible_ext_id=None and 0 retries.
        srv.queue_fault("POST", "/api/v1/messages", 502)
        before = len(
            [
                r
                for r in srv.requests
                if r["method"] == "POST" and r["path"] == "/api/v1/messages"
            ]
        )
        with pytest.raises(DeliveryUnknown) as exc502:
            adapter.send("zulip-10", "bug", "hello")
        assert exc502.value.visible_ext_id is None
        after = len(
            [
                r
                for r in srv.requests
                if r["method"] == "POST" and r["path"] == "/api/v1/messages"
            ]
        )
        assert after - before == 1

        # Connection drop -> DeliveryUnknown with zero retries.
        srv.queue_fault("POST", "/api/v1/messages", "drop")
        with pytest.raises(DeliveryUnknown) as exc_drop:
            adapter.send("zulip-10", "bug", "world")
        assert isinstance(exc_drop.value.cause, ZulipTransportError)
        assert exc_drop.value.visible_ext_id is None


def test_multi_chunk_partial_delivery_and_delivery_unknown() -> None:
    with FakeZulipServer(max_message_length=10) as srv:
        srv.add_stream(10, "dev")
        adapter = ZulipAdapter(
            credentials=srv.credentials, streams=[10], send_timeout=5.0
        )
        # Register once so adapter learns max_message_length=10.
        client = ZulipClient(srv.credentials, timeout=5.0)
        assert client.register(event_types=["message"])["max_message_length"] == 10

    with FakeZulipServer(max_message_length=10) as srv:
        srv.add_stream(10, "dev")
        adapter = ZulipAdapter(
            credentials=srv.credentials, streams=[10], send_timeout=5.0
        )
        # Force adapter to sync realm max_message_length=10 via a quick run/stop.
        import threading

        t = threading.Thread(target=adapter.run, daemon=True)
        t.start()
        assert adapter.wait_ready(timeout=5.0)
        adapter.stop()
        t.join(timeout=5.0)

        # Chunk 1 succeeds (id=100), chunk 2 gets 400 -> PartialDelivery(ext_id="100").
        srv.queue_fault(
            "POST", "/api/v1/messages", 200, {"result": "success", "id": 500}
        )
        srv.queue_fault(
            "POST",
            "/api/v1/messages",
            400,
            {"result": "error", "code": "BAD_REQUEST", "msg": "bad"},
        )
        with pytest.raises(PartialDelivery) as p_exc:
            adapter.send("zulip-10", "bug", "1234567890abcdefghij")
        assert p_exc.value.ext_id == "500"

        # Chunk 1 succeeds (id=501), chunk 2 gets 500 -> DeliveryUnknown(visible_ext_id="501").
        srv.queue_fault(
            "POST", "/api/v1/messages", 200, {"result": "success", "id": 501}
        )
        srv.queue_fault("POST", "/api/v1/messages", 500)
        with pytest.raises(DeliveryUnknown) as u_exc:
            adapter.send("zulip-10", "bug", "1234567890abcdefghij")
        assert u_exc.value.visible_ext_id == "501"
