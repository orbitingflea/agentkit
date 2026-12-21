from __future__ import annotations

from pathlib import Path

import pytest

from agentkit.agent import _t3_http

pytest_plugins = ["fakes"]

_REAL_HOME = Path.home()


@pytest.fixture(autouse=True)
def _isolate_default_t3_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    orig = _t3_http._runtime_origin

    def _isolated(base_dir: str | None) -> tuple[str, str] | None:
        if base_dir is None and Path.home() == _REAL_HOME:
            return None
        return orig(base_dir)

    monkeypatch.setattr(_t3_http, "_runtime_origin", _isolated)
