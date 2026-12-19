"""Smoke test for agentkit-helper bootstrap."""

from __future__ import annotations

import agentkit.helper


def test_version() -> None:
    assert agentkit.helper.__version__ == "0.1.0"
