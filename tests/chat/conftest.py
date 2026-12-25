"""Fixtures that several chat test files share."""

from __future__ import annotations

import contextlib
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from support.attendee import FakeAttendee
from support.t3_server import FakeT3


@pytest.fixture
def sock_dir() -> Iterator[Path]:
    """A folder with a path short enough for a Unix socket."""
    with tempfile.TemporaryDirectory(prefix="akc-") as path:
        yield Path(path)


@pytest.fixture
def fake_t3() -> Iterator[FakeT3]:
    with contextlib.closing(FakeT3()) as server:
        yield server


@pytest.fixture
def attendee() -> Iterator[FakeAttendee]:
    with contextlib.closing(FakeAttendee()) as server:
        yield server
