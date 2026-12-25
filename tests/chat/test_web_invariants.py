"""Invariant regression tests for I10 (origin port) and I11 (bounded notices)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentkit.chat._web_http import LOOPBACK_HOSTS, origin_allowed
from agentkit.chat.web import WebAdapter

P = "proj"


@pytest.mark.parametrize(
    ("origin", "port", "expected"),
    [
        # Explicit matching port on non-default server port.
        ("http://localhost:17920", 17920, True),
        ("https://localhost:17920", 17920, True),
        ("http://[::1]:17920", 17920, True),
        ("HTTP://LOCALHOST:17920", 17920, True),
        # Portless origins carry default ports (80/443) and must not match 17920.
        ("http://localhost", 17920, False),
        ("http://[::1]", 17920, False),
        ("http://localhost:80", 17920, False),
        ("http://localhost:17921", 17920, False),
        # Portless http matches only port 80; portless https matches only port 443.
        ("http://localhost", 80, True),
        ("http://[::1]", 80, True),
        ("http://localhost:80", 80, True),
        ("https://localhost", 80, False),
        ("http://localhost:443", 80, False),
        ("https://localhost", 443, True),
        ("https://[::1]", 443, True),
        ("http://localhost", 443, False),
        # Malformed, extra components, userinfo, foreign hosts, non-http schemes.
        ("http://localhost:", 80, False),
        ("http://localhost:17920/", 17920, False),
        ("http://localhost:17920?", 17920, False),
        ("http://localhost:17920#", 17920, False),
        ("http://user@localhost:17920", 17920, False),
        ("ftp://localhost:17920", 17920, False),
        ("http://evil.example:17920", 17920, False),
        ("null", 17920, False),
    ],
)
def test_origin_allowed_requires_exact_effective_port(
    origin: str, port: int, expected: bool
) -> None:
    assert origin_allowed(origin, LOOPBACK_HOSTS, port) is expected


def test_web_adapter_notices_bounded_at_1024_threads(tmp_path: Path) -> None:
    adapter = WebAdapter(tmp_path)
    for i in range(1024):
        adapter.notify(P, f"k{i}", f"notice-{i}")

    # Refresh k0 so k1..k10 become the oldest entries when 10 new keys arrive.
    adapter.notify(P, "k0", "notice-0-fresh")
    for i in range(1024, 1034):
        adapter.notify(P, f"k{i}", f"notice-{i}")

    assert [n["text"] for n in adapter.list_notices(P, "k0")] == [
        "notice-0",
        "notice-0-fresh",
    ]
    for i in range(1, 11):
        assert adapter.list_notices(P, f"k{i}") == []

    retained = [i for i in range(1034) if adapter.list_notices(P, f"k{i}")]
    assert len(retained) == 1024
    assert retained == [0, *range(11, 1034)]
