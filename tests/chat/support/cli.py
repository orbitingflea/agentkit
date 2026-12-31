"""Subprocess CLI runners for `agentkit chat` and `agentkit chat t3` tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

import pytest

from agentkit.chat import Core, Router, _app, t3code
from agentkit.chat._types import ENV_SOCKET, ENV_TOKEN
from agentkit.chat.t3code import ENV_T3_SOCKET, ENV_T3_THREAD_ID, T3Runtime

SRC_DIR = str(Path(__file__).resolve().parents[3] / "src")


def write_config(tmp_path: Path, config: object, name: str = "config.json") -> Path:
    """Write a JSON config file (or raw text) under `tmp_path` and return its path."""
    path = tmp_path / name
    path.write_text(
        config if isinstance(config, str) else json.dumps(config),
        encoding="utf-8",
    )
    return path


def bridge_config(
    tmp_path: Path,
    sock_dir: Path | None = None,
    *,
    socket_name: str = "bridge.sock",
    t3code_overrides: Mapping[str, Any] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Build a minimal bridge JSON config dict with standard `t3code` defaults."""
    t3_cfg: dict[str, Any] = {
        "base_url": "http://127.0.0.1:1",
        "project_id": "proj-1",
        "provider": "codex",
        "model": "gpt-5-codex",
    }
    if t3code_overrides:
        t3_cfg.update(t3code_overrides)
    sock_root = sock_dir if sock_dir is not None else tmp_path
    return {
        "data_dir": str(tmp_path / "data"),
        "socket_path": str(sock_root / socket_name),
        "t3code": t3_cfg,
        **overrides,
    }


def run_cli(
    args: list[str],
    env_extra: Mapping[str, str],
    stdin_text: str | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run `python -m agentkit.chat` with isolated IPC env vars."""
    env = dict(os.environ)
    env.pop(ENV_SOCKET, None)
    env.pop(ENV_TOKEN, None)
    env["PYTHONPATH"] = SRC_DIR
    env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "agentkit.chat", *args],
        input=stdin_text,
        text=True,
        capture_output=True,
        env=env,
        check=False,
        cwd=cwd,
    )


def run_t3_cli(
    args: list[str],
    *,
    thread_id: str | None,
    env_extra: Mapping[str, str] | None = None,
    stdin_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run `agentkit.chat.t3code.cli_entrypoint` with isolated T3 env vars."""
    env = dict(os.environ)
    for name in (ENV_SOCKET, ENV_TOKEN, ENV_T3_SOCKET, ENV_T3_THREAD_ID):
        env.pop(name, None)
    env["PYTHONPATH"] = SRC_DIR
    if thread_id is not None:
        env[ENV_T3_THREAD_ID] = thread_id
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, "-m", "agentkit.chat", "t3", *args],
        input=stdin_text,
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )


def run_python(code: str) -> str:
    """Run a Python snippet with `PYTHONPATH=src` and assert exit status 0."""
    res = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": SRC_DIR},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    return res.stdout


def spy_t3_stack(seen: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch `T3Runtime`, `T3FailureWatcher`, and `_app.Router` to record calls."""

    class FakeWatcher:
        def __init__(self, router: Router, runtime: T3Runtime) -> None:
            seen["watcher_args"] = (router, runtime)

        def __enter__(self) -> Self:
            seen["watcher_states"].append("entered")
            return self

        def __exit__(self, *_: object) -> None:
            seen["watcher_states"].append("closed")

    def make_runtime(**kwargs: Any) -> T3Runtime:
        seen["runtime_kwargs"] = kwargs
        rt = T3Runtime(**kwargs)
        seen["runtime"] = rt
        return rt

    def make_router(core: Core, **kwargs: Any) -> Router:
        seen["core"] = core
        seen["router_kwargs"] = kwargs
        router = Router(core, **kwargs)
        seen["router"] = router
        return router

    monkeypatch.setattr(t3code, "T3Runtime", make_runtime)
    monkeypatch.setattr(t3code, "T3FailureWatcher", FakeWatcher)
    monkeypatch.setattr(_app, "Router", make_router)


def stop_at_voice(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make a bridge stop when it opens `T3Voice`, and return the prompts it passed."""
    prompts: list[str] = []

    def stop(*_: object, prompt: str) -> None:
        prompts.append(prompt)
        raise ValueError("stop here")

    monkeypatch.setattr(t3code, "T3Voice", stop)
    return prompts
