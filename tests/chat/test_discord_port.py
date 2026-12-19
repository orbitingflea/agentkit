"""Tests for `DiscordCodec` and `DiscordPort` single-attempt HTTP PATCH behavior."""

from __future__ import annotations

import asyncio
import gc
import json
import math
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import aiohttp
import pytest
from support.names_fakes import FakeClock, FakePlatformPort, FakeSource, settle_names

from agentkit.chat._discord_names import (
    DISCORD_MAX_THREAD_NAME,
    STATUS_PREFIXES,
    DiscordCodec,
    DiscordPort,
    strip_status_prefix,
)
from agentkit.chat._names import Limits, NameSync
from agentkit.chat._names_model import (
    Archived,
    EntryState,
    Forbidden,
    Gone,
    Live,
    Moved,
    ReadFailed,
    WriteAborted,
    WriteLimited,
    WriteOk,
    WriteRefused,
    WriteUnclear,
    plan,
)

BELL = STATUS_PREFIXES["blocked"]
RUN = STATUS_PREFIXES["in_progress"]
DONE = STATUS_PREFIXES["done"]


class _FakeResponse:
    def __init__(
        self, status: int, body: Any, headers: dict[str, str] | None = None
    ) -> None:
        self.status = status
        self._body = body
        self.headers = headers or {}

    async def text(self) -> str:
        return self._body if isinstance(self._body, str) else json.dumps(self._body)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        pass


class _FakeSession:
    def __init__(self, outcome: Any) -> None:
        self._outcome = outcome
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> Any:
        self.calls.append((method, url, kwargs))
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


def test_discord_codec_matches_base_idempotent_strip_and_urgent() -> None:
    codec = DiscordCodec()
    for badge in ("", BELL, RUN, DONE):
        assert codec.split(codec.compose("Hello world", badge), managed=True) == (
            badge,
            "Hello world",
        )
        long_base = "a" * 100
        composed = codec.compose(long_base, badge)
        assert len(composed) <= DISCORD_MAX_THREAD_NAME
        got_badge, _ = codec.split(composed, managed=True)
        assert got_badge == badge
        assert codec.matches_base(long_base, composed, managed=True)
    spaced = "a" * 97 + " b"
    composed = codec.compose(spaced, RUN)
    assert composed == RUN + "a" * 97
    assert codec.matches_base(spaced, composed, managed=True)
    assert codec.matches_base("x" * 120, "x" * 100, managed=False)
    assert not codec.matches_base("a" * 99 + "X", "a" * 99 + "Y", managed=False)
    assert not codec.matches_base("a" * 99 + "X", "a" * 99 + "Y", managed=True)
    assert codec.matches_base("a" * 99 + "X", RUN + "a" * 98, managed=True)
    assert not codec.matches_base("alpha", "beta", managed=True)
    assert strip_status_prefix(f"{BELL}{DONE}topic") == "topic"
    assert strip_status_prefix(f"{BELL}{DONE}") == f"{BELL}{DONE}"
    assert strip_status_prefix(strip_status_prefix(f"{BELL}{RUN}x")) == "x"
    assert codec.urgent(BELL)
    assert codec.urgent("\U0001f514\ufe0f ")
    assert not codec.urgent(RUN)
    assert not codec.urgent(DONE)
    assert not codec.urgent("")
    assert codec.split(f"{BELL}note", managed=False) == ("", f"{BELL}note")
    assert DiscordCodec(strip=True).split(f"{BELL}note", managed=False) == (
        BELL,
        "note",
    )


@pytest.mark.parametrize(
    ("outcome", "expected_type", "extra"),
    [
        (_FakeResponse(200, {"id": "42", "name": "New"}), WriteOk, None),
        (_FakeResponse(429, {"retry_after": 12.5}), WriteLimited, 12.5),
        (_FakeResponse(429, "rate limited", {"Retry-After": "9"}), WriteLimited, 9.0),
        (
            _FakeResponse(400, {"code": 50083, "message": "archived"}),
            WriteRefused,
            "archived",
        ),
        (
            _FakeResponse(403, {"code": 50013, "message": "denied"}),
            WriteRefused,
            "forbidden",
        ),
        (
            _FakeResponse(404, {"code": 10003, "message": "unknown"}),
            WriteRefused,
            "gone",
        ),
        (_FakeResponse(400, {"code": 50035, "message": "bad"}), WriteRefused, "error"),
        (_FakeResponse(500, "err"), WriteUnclear, None),
        (_FakeResponse(502, "bad gateway"), WriteUnclear, None),
        (_FakeResponse(504, "timeout"), WriteUnclear, None),
        (OSError(104, "Connection reset by peer"), WriteUnclear, None),
        (TimeoutError(), WriteUnclear, None),
    ],
)
def test_discord_port_write_single_attempt_no_retry(
    outcome: Any, expected_type: type[Any], extra: Any
) -> None:
    session = _FakeSession(outcome)
    gate = asyncio.Event()
    gate.set()
    http = SimpleNamespace(
        _HTTPClient__session=session,
        token="secret-tok",
        user_agent="test-agent",
        proxy=None,
        proxy_auth=None,
        _global_over=gate,
    )
    client = SimpleNamespace(http=http)
    port = DiscordPort(client, lambda _k: None, io_timeout=5.0)
    result = asyncio.run(port.write("42", "New"))
    assert len(session.calls) == 1
    method, url, kwargs = session.calls[0]
    assert method == "PATCH"
    assert url.endswith("/channels/42")
    assert json.loads(kwargs["data"]) == {"name": "New"}
    assert kwargs["headers"]["Authorization"] == "Bot secret-tok"
    assert isinstance(kwargs["timeout"], aiohttp.ClientTimeout)
    assert kwargs["timeout"].total == 5.0
    assert isinstance(result, expected_type)
    if isinstance(result, WriteLimited):
        assert result.retry_after == extra
    elif isinstance(result, WriteRefused):
        assert result.kind == extra


@pytest.mark.parametrize(
    ("outcome", "expected", "place"),
    [
        (
            _FakeResponse(
                200,
                {
                    "id": "42",
                    "type": 11,
                    "name": "Live Title",
                    "guild_id": "1",
                    "parent_id": "100",
                    "thread_metadata": {"archived": False},
                },
            ),
            Live("Live Title"),
            (1, 100),
        ),
        (
            _FakeResponse(
                200,
                {
                    "id": "42",
                    "type": 11,
                    "name": "Old Title",
                    "guild_id": "1",
                    "parent_id": "100",
                    "thread_metadata": {"archived": True},
                },
            ),
            Archived("Old Title"),
            (1, 100),
        ),
        (
            _FakeResponse(
                200,
                {
                    "id": "42",
                    "type": 11,
                    "name": "Other",
                    "guild_id": "1",
                    "parent_id": "999",
                },
            ),
            Moved(),
            (1, 100),
        ),
        (_FakeResponse(403, {"code": 50013, "message": "denied"}), Forbidden, None),
        (_FakeResponse(404, {"code": 10003, "message": "unknown"}), Gone(), None),
        (
            _FakeResponse(429, {"retry_after": 7.5, "global": True}),
            ReadFailed,
            None,
        ),
        (TimeoutError(), ReadFailed, None),
    ],
)
def test_discord_port_read_single_attempt_and_archived_name(
    outcome: Any, expected: Any, place: tuple[int, int] | None
) -> None:
    async def run() -> None:
        session = _FakeSession(outcome)
        gate = asyncio.Event()
        gate.set()
        http = SimpleNamespace(
            _HTTPClient__session=session,
            token="secret-tok",
            user_agent="test-agent",
            proxy=None,
            proxy_auth=None,
            _global_over=gate,
        )
        client = SimpleNamespace(http=http)
        port = DiscordPort(client, lambda _k: place, io_timeout=5.0)
        try:
            res = await port.read("42")
            assert len(session.calls) == 1
            method, url, kwargs = session.calls[0]
            assert method == "GET"
            assert url.endswith("/channels/42")
            assert kwargs["allow_redirects"] is False
            assert isinstance(kwargs["timeout"], aiohttp.ClientTimeout)
            assert kwargs["timeout"].total == 5.0
            if isinstance(expected, type):
                assert isinstance(res, expected)
            else:
                assert res == expected
            if isinstance(res, ReadFailed) and res.retry_after == 7.5:
                assert res.is_global is True
                assert not gate.is_set()
        finally:
            port.close()

    asyncio.run(run())


def test_discord_port_global_wait_timeout_and_stale_return_write_aborted() -> None:
    class _Channel:
        name = "live"

    async def run() -> None:
        session = _FakeSession(_FakeResponse(200, {"id": "42", "name": "New"}))
        gate = asyncio.Event()
        http = SimpleNamespace(
            _HTTPClient__session=session,
            token="tok",
            user_agent="ua",
            proxy=None,
            proxy_auth=None,
            _global_over=gate,
        )
        client = SimpleNamespace(http=http)
        port = DiscordPort(client, lambda _k: None, io_timeout=0.05)
        res = await port.write("42", "New")
        assert isinstance(res, WriteAborted)
        assert session.calls == []
        gate.set()
        res2 = await port.write("42", "New", is_stale=lambda: True)
        assert isinstance(res2, WriteAborted)
        assert session.calls == []
        assert await port.read("42") == Live("New")

        # Fallback fetch_channel path (no raw aiohttp session) does not retain channel.
        refs: list[weakref.ref[_Channel]] = []

        async def fetch_channel(_cid: int) -> _Channel:
            ch = _Channel()
            refs.append(weakref.ref(ch))
            return ch

        fallback = DiscordPort(
            SimpleNamespace(fetch_channel=fetch_channel),
            lambda _k: None,
            io_timeout=0.05,
        )
        assert await fallback.read("42") == Live("live")
        fallback.close()
        gc.collect()
        assert len(refs) == 1 and refs[0]() is None

    asyncio.run(run())


def test_discord_port_disables_redirects_and_propagates_global_429() -> None:
    class _RoutingSession:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, dict[str, Any]]] = []

        def request(self, method: str, url: str, **kwargs: Any) -> Any:
            self.calls.append((method, url, kwargs))
            key = url.rsplit("/", 1)[-1]
            if method == "GET":
                return _FakeResponse(200, {"id": key, "name": f"old-{key}"})
            return _FakeResponse(
                429,
                {"retry_after": 45.0, "global": True},
                {"Retry-After": "45", "X-RateLimit-Global": "true"},
            )

    async def run() -> None:
        session = _RoutingSession()
        gate = asyncio.Event()
        gate.set()
        http = SimpleNamespace(
            _HTTPClient__session=session,
            token="tok",
            user_agent="agent",
            proxy=None,
            proxy_auth=None,
            _global_over=gate,
        )
        client = SimpleNamespace(http=http)
        port = DiscordPort(client, lambda _k: None, io_timeout=5.0)
        clock = FakeClock(1000.0)
        source = FakeSource({"1": "old-1", "2": "old-2"})
        sync = NameSync(DiscordCodec(), source, clock=clock)
        sync.start(port)
        try:
            for key in source.titles:
                sync.on_active(key)
            await settle_names(sync)
            source.set_desired("1", "new-1")
            sync.title_changed("1")
            await settle_names(sync)
            patches = [c for c in session.calls if c[0] == "PATCH"]
            assert len(patches) == 1
            assert patches[0][2]["allow_redirects"] is False
            assert not gate.is_set()
            source.set_desired("2", "new-2")
            sync.title_changed("2")
            await settle_names(sync)
            assert len([c for c in session.calls if c[0] == "PATCH"]) == 1
        finally:
            await sync.stop()
        assert gate.is_set()

    asyncio.run(run())


def test_discord_port_get_global_429_persists_global_retry_across_threads(
    tmp_path: Path,
) -> None:
    class _Get429Session:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def request(self, method: str, url: str, **_kwargs: Any) -> Any:
            self.calls.append((method, url))
            return _FakeResponse(
                429,
                {"retry_after": 45.0, "global": True},
                {"Retry-After": "45", "X-RateLimit-Global": "true"},
            )

    async def run() -> None:
        session = _Get429Session()
        gate = asyncio.Event()
        gate.set()
        http = SimpleNamespace(
            _HTTPClient__session=session,
            token="tok",
            user_agent="agent",
            proxy=None,
            proxy_auth=None,
            _global_over=gate,
        )
        port = DiscordPort(SimpleNamespace(http=http), lambda _k: None, io_timeout=5.0)
        clock = FakeClock(1000.0)
        source = FakeSource({"1": "old-1", "2": "old-2"})
        sync = NameSync(DiscordCodec(), source, data_dir=tmp_path, clock=clock)
        sync.start(port)
        try:
            sync.title_changed("1")
            await settle_names(sync)
            assert len(session.calls) == 1
            sync.title_changed("2")
            await settle_names(sync)
            # Second thread stays gated by persisted global_retry_at without issuing GET.
            assert len(session.calls) == 1
        finally:
            await sync.stop()
        saved = json.loads((tmp_path / "names.json").read_text(encoding="utf-8"))
        assert saved["global_retry_at"] == pytest.approx(1045.0)

    asyncio.run(run())


def test_unmanaged_strip_codec_never_double_prefixes_or_false_adopts(
    tmp_path: Path,
) -> None:
    codec = DiscordCodec(strip=True)
    lim = Limits(delay=30.0, unblock_delay=60.0, window=600.0, cap=2, pacer_rate=1000.0)
    now = 10_000.0
    p = plan(
        EntryState(wire="✅ Launch checklist"),
        "✅ Launch checklist",
        -math.inf,
        now,
        lim,
        codec,
    )
    assert (p.target, p.reason) == (None, "converged")
    assert codec.matches_base("✅ Launch checklist", "✅ Launch checklist", False)

    async def run() -> None:
        clock = FakeClock(now)
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = "plain"
        source = FakeSource({"1": "plain"})
        sync = NameSync(codec, source, limits=lim, data_dir=tmp_path, clock=clock)
        sync.start(port)
        try:
            sync.on_active("1")
            await settle_names(sync)
            source.set_desired("1", "✅ Launch checklist")
            sync.title_changed("1")
            await settle_names(sync)
            assert [name for _, _, name in port.writes] == ["Launch checklist"]
            assert port.wire["1"] == "Launch checklist"
            assert source.adopted == []
        finally:
            await sync.stop()

    asyncio.run(run())


def test_wide_prefix_target_equals_wire_does_not_spin_reads() -> None:
    async def run() -> None:
        clock = FakeClock(1000.0)
        wire = "\U0001f514\ufe0f " + "a" * 97
        port = FakePlatformPort(clock, cap=2, window=600.0)
        port.wire["1"] = wire
        source = FakeSource({"1": "a" * 97 + "X"})

        async def fast_sleep(_dt: float) -> None:
            await asyncio.sleep(0)

        lim = Limits(delay=30.0, unblock_delay=60.0, pacer_rate=1.0)
        sync = NameSync(
            DiscordCodec(), source, limits=lim, clock=clock, sleep=fast_sleep
        )
        sync.start(port)
        try:
            sync.created("1", wire)
            sync.desire("1", "")
            sync.title_changed("1")
            await settle_names(sync, 10)
            assert len(port.reads) == 1
            clock.now = 1030.0
            sync.wake("1")
            await settle_names(sync, 50)
            assert len(port.reads) == 1
            assert port.writes == []
            clock.now = 1060.0
            sync.wake("1")
            await settle_names(sync, 50)
            assert len(port.reads) == 2
            assert port.wire["1"] == "a" * 97 + "X"
        finally:
            await sync.stop()

    asyncio.run(run())


def test_fallback_read_timeout_returns_read_failed_and_http_timeout_wraps_request() -> (
    None
):
    """Regression for #527: fallback read propagates ClientTimeout/TimeoutError cleanly."""
    from agentkit.chat._discord_loop import wrap_http_timeout

    async def run() -> None:
        async def timed_out(_tid: int) -> Any:
            raise TimeoutError("aiohttp ClientTimeout")

        client = SimpleNamespace(fetch_channel=timed_out)
        port = DiscordPort(client, lambda _k: None, io_timeout=5.0)
        out = await port.read("123")
        assert isinstance(out, ReadFailed)
        assert isinstance(out.error, TimeoutError)

        seen_kwargs: list[dict[str, Any]] = []

        async def orig_request(*_args: Any, **kwargs: Any) -> str:
            seen_kwargs.append(kwargs)
            return "ok"

        http = SimpleNamespace(request=orig_request)
        wrap_http_timeout(SimpleNamespace(http=http), 12.5)
        assert await http.request("GET") == "ok"
        assert seen_kwargs == [{"timeout": aiohttp.ClientTimeout(total=12.5)}]

    asyncio.run(run())
