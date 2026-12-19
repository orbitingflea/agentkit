"""Tests for `T3ChatBackend` validation, HTTP/redirect errors, idempotency, and error isolation."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from support.cli import run_t3_cli
from support.t3_chat_server import FakeT3ChatServer

from agentkit.chat import (
    Channel,
    Core,
    ExternalNotFoundError,
    MockAdapter,
    MockRuntime,
    Router,
    T3ChatBackend,
)
from agentkit.chat._external import match_external, parse_external_channel
from agentkit.chat.t3code import T3Bridge
from agentkit.chat.testing import RecordingAdapter


@pytest.fixture
def t3_server() -> Iterator[FakeT3ChatServer]:
    server = FakeT3ChatServer()
    yield server
    server.close()


@pytest.fixture
def sock() -> Iterator[Path]:
    path = Path(tempfile.mkdtemp(prefix="act3-"))
    yield path / "bridge.sock"
    shutil.rmtree(path, ignore_errors=True)


def test_t3_backend_validation_and_prefix_matching(t3_server: FakeT3ChatServer) -> None:
    for bad_token in ("", "   ", "\t\n", "secret-val\nue"):
        with pytest.raises(ValueError, match="token") as exc_info:
            T3ChatBackend(base_url=t3_server.base_url, token=bad_token)
        assert "secret-val" not in str(exc_info.value)
    with pytest.raises(TypeError, match="token"):
        T3ChatBackend(base_url=t3_server.base_url, token=cast(Any, None))
    for bad_url in ("", "ftp://example.com", "http://host?a=1", "http://host#frag"):
        with pytest.raises(ValueError, match="base_url"):
            T3ChatBackend(base_url=bad_url, token="ok")
    for bad_prefix in ("", "t3:sub", "a b", "bad\n"):
        with pytest.raises(ValueError, match="prefix"):
            T3ChatBackend(base_url=t3_server.base_url, token="ok", prefix=bad_prefix)
    for bad_timeout in (0, -1, True, float("inf")):
        with pytest.raises(ValueError, match="timeout"):
            T3ChatBackend(base_url=t3_server.base_url, token="ok", timeout=bad_timeout)

    backend = T3ChatBackend(base_url=t3_server.base_url, token=t3_server.token)
    assert backend.list_channels() == [Channel("t3", "T3 Chat")]
    assert match_external((backend,), "t3") is backend
    assert match_external((backend,), "t3:proj-1") is backend
    assert match_external((backend,), "t30") is None
    assert match_external((backend,), None) is None
    assert parse_external_channel("t3", "t3") is None
    assert parse_external_channel("t3", "t3:proj-1") == "proj-1"
    with pytest.raises(ValueError, match="missing sub-channel"):
        match_external((backend,), "t3:")
    with pytest.raises(ValueError, match="missing sub-channel"):
        parse_external_channel("t3", "t3:   ")


def test_t3_backend_http_auth_redirect_errors_and_idempotency(
    t3_server: FakeT3ChatServer,
) -> None:
    backend = T3ChatBackend(base_url=t3_server.base_url, token=t3_server.token)
    wrong = T3ChatBackend(base_url=t3_server.base_url, token="wrong-token")

    with pytest.raises(RuntimeError, match="HTTP 401"):
        wrong.list_threads("t3")

    t3_server.redirect_next = True
    with pytest.raises(RuntimeError, match="redirect rejected: HTTP 302"):
        backend.list_threads("t3")
    assert t3_server.redirect_target_hits == 0

    t3_server.fail_next_status = 400
    with pytest.raises(ValueError, match="boom-400"):
        backend.list_threads("t3")

    with pytest.raises(ExternalNotFoundError, match="Unknown thread"):
        backend.read_thread("missing-id", "t3")

    t1 = backend.open_thread(
        "t3:proj-a", title="Deploy check", text="start", request_id="req-open-1"
    )
    t2 = backend.open_thread(
        "t3:proj-a", title="Deploy check", text="start", request_id="req-open-1"
    )
    assert t1.id == t2.id and t1.key == t1.id
    assert len(t3_server.threads) == 1

    m1 = backend.post(t1.id, "t3", text="ping", author="Alice", request_id="req-post-1")
    m2 = backend.post(t1.id, "t3", text="ping", author="Alice", request_id="req-post-1")
    assert m1 == m2
    assert len(t3_server.messages[t1.id]) == 2
    assert t3_server.requests[-1]["body"]["author"] == "Alice"
    assert t3_server.requests[-1]["body"]["requestId"] == "req-post-1"
    assert t3_server.requests[-1]["auth"] == f"Bearer {t3_server.token}"

    m3 = backend.post(t1.id, "t3", text="auto-id")
    assert m3 != m1
    assert "projectId" not in t3_server.requests[-1]["body"]
    auto_req_id = t3_server.requests[-1]["body"].get("requestId")
    assert isinstance(auto_req_id, str) and len(auto_req_id) > 0

    m4 = backend.post(t1.id, "t3:proj-a", text="scoped-ok")
    assert m4 != m3
    assert t3_server.requests[-1]["body"]["projectId"] == "proj-a"

    before_msgs = len(t3_server.messages[t1.id])
    with pytest.raises(
        ExternalNotFoundError, match=f"Unknown thread {t1.id!r} in channel 't3:proj-b'"
    ):
        backend.post(t1.id, "t3:proj-b", text="wrong-project")
    assert t3_server.requests[-1]["body"]["projectId"] == "proj-b"
    assert len(t3_server.messages[t1.id]) == before_msgs


def test_router_rejects_duplicate_external_prefixes(
    tmp_path: Path, t3_server: FakeT3ChatServer
) -> None:
    b1 = T3ChatBackend(base_url=t3_server.base_url, token=t3_server.token, prefix="t3")
    b2 = T3ChatBackend(base_url=t3_server.base_url, token=t3_server.token, prefix="t3")
    with (
        Core(data_dir=tmp_path, adapter=MockAdapter()) as core,
        pytest.raises(ValueError, match="Duplicate external backend prefix"),
    ):
        Router(core, runtime=MockRuntime(), data_dir=tmp_path, externals=(b1, b2))


def test_cross_channel_list_isolates_external_backend_errors(
    tmp_path: Path, sock: Path, t3_server: FakeT3ChatServer
) -> None:
    t3_server.seed_thread("thr-ok", project_id="proj-a", project_name="A", title="OK")
    broken_backend = T3ChatBackend(
        base_url=t3_server.base_url, token="wrong-token", prefix="t3"
    )
    healthy_backend = T3ChatBackend(
        base_url=t3_server.base_url, token=t3_server.token, prefix="alt"
    )
    data_dir = tmp_path / "data"
    adapter = RecordingAdapter(channels=(Channel("discord-1-555", "#general"),))
    with (
        Core(data_dir=data_dir, adapter=adapter) as core,
        Router(
            core,
            runtime=MockRuntime(),
            data_dir=data_dir,
            externals=(broken_backend, healthy_backend),
        ) as router,
        T3Bridge(router, socket_path=sock),
    ):
        router.on_message("discord-1-555", "k1", "local hello")
        cli = ["--socket", str(sock)]

        # Unbound list and bound list --all still return local and healthy external threads.
        for args, tid in (
            (["list"], None),
            (["list", "--all"], "sess-1"),
            (["list", "--all", "--limit", "2"], "sess-1"),
        ):
            res = run_t3_cli([*cli, *args], thread_id=tid)
            assert res.returncode == 0, res.stderr
            assert "#general (discord-1-555)" in res.stdout
            assert "key=k1" in res.stdout
            assert "T3 Chat (t3) [unavailable]" in res.stdout
            assert "- thr-ok 2026-01-01 OK" in res.stdout

        # Explicit --channel targeting the broken external backend still fails loudly.
        explicit = run_t3_cli([*cli, "list", "--channel", "t3"], thread_id=None)
        assert explicit.returncode == 1
        assert "HTTP 401" in explicit.stderr
