from __future__ import annotations

from pathlib import Path

import pytest

from agentkit.agent import _view

pytest_plugins = ["fakes"]

_REAL_HOME = Path.home()


@pytest.fixture(autouse=True)
def _isolate_default_t3_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    orig = _view.t3_server_dir

    def _isolated(base_dir: str | None) -> str:
        if base_dir is None and Path.home() == _REAL_HOME:
            return "/nonexistent"
        return orig(base_dir)

    monkeypatch.setattr(_view, "t3_server_dir", _isolated)


@pytest.fixture(autouse=True)
def _clear_runner_binaries(monkeypatch: pytest.MonkeyPatch) -> None:
    for runner in ("CLAUDE", "CODEX", "AGY"):
        monkeypatch.delenv(f"AGENTKIT_{runner}_BIN", raising=False)
