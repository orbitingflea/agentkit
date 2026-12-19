"""Smoke tests for package metadata."""

from __future__ import annotations

import agentkit.memory


def test_version() -> None:
    assert agentkit.memory.__version__ == "0.1.0"
