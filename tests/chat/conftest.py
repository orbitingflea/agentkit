"""Fixtures for all chat tests."""

from __future__ import annotations

import contextlib
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def fake() -> Iterator[Any]:
    """A fake T3 server; it needs `websockets`, so the import waits for a test to ask."""
    from support.t3_server import FakeT3

    with contextlib.closing(FakeT3()) as server:
        yield server


@pytest.fixture
def attendee() -> Iterator[Any]:
    from support.attendee import FakeAttendee

    with contextlib.closing(FakeAttendee()) as server:
        yield server


@pytest.fixture
def sock_dir() -> Iterator[Path]:
    """A folder with a path short enough for a Unix socket."""
    with tempfile.TemporaryDirectory(prefix="akc-") as path:
        yield Path(path)


@pytest.fixture
def sock(sock_dir: Path) -> Path:
    return sock_dir / "bridge.sock"
