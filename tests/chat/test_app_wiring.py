"""Unit tests for shared CLI config validation (_app_config) and wiring (_app)."""

from __future__ import annotations

import contextlib
import json
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Self

import pytest

from agentkit.chat import _app, t3code
from agentkit.chat._app import T3Stack, install_signals, open_t3_stack, start_autotitle
from agentkit.chat._app_config import (
    load_object,
    parse_autotitle,
    parse_t3code,
    reject_unknown_keys,
    require_path,
)
from agentkit.chat._core import Core
from agentkit.chat.testing import MockAdapter, MockRuntime


def test_load_object_reject_unknown_keys_and_require_path(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({"data_dir": "/tmp/d"}), encoding="utf-8")
    obj = load_object(cfg_path)
    assert obj == {"data_dir": "/tmp/d"}
    assert require_path(obj, "data_dir") == "/tmp/d"

    with pytest.raises(ValueError, match="config.socket_path"):
        require_path(obj, "socket_path")

    cfg_path.write_text("{bad json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid config JSON"):
        load_object(cfg_path)

    cfg_path.write_text("[]", encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        load_object(cfg_path)

    reject_unknown_keys({"a": 1}, {"a", "b"}, "config")
    with pytest.raises(ValueError, match="unknown keys: extra"):
        reject_unknown_keys({"a": 1, "extra": 2}, {"a"}, "config")
    for name in ("api_token", "encoding_aes_key"):
        with pytest.raises(ValueError, match="must not hold secrets; set ENV_TOKEN"):
            reject_unknown_keys(
                {name: "secret"}, {"a"}, "config", secret_hint="set ENV_TOKEN"
            )


def test_parse_t3code_attach_only_and_spawn_modes() -> None:
    attached = parse_t3code({"base_url": "http://127.0.0.1:3773"}, attach_only=True)
    assert attached == {"base_url": "http://127.0.0.1:3773", "timeout": 30.0}

    with pytest.raises(TypeError, match="must be an object"):
        parse_t3code("nope", attach_only=True)
    with pytest.raises(ValueError, match="base_url"):
        parse_t3code({"base_url": ""}, attach_only=True)
    with pytest.raises(ValueError, match="timeout"):
        parse_t3code(
            {"base_url": "http://127.0.0.1:3773", "timeout": 0}, attach_only=True
        )
    with pytest.raises(ValueError, match="must not hold secrets"):
        parse_t3code(
            {"base_url": "http://127.0.0.1:3773", "token": "x"},
            attach_only=True,
            secret_hint="set AGENTKIT_CHAT_T3_TOKEN",
        )

    spawn = parse_t3code(
        {
            "base_url": "http://127.0.0.1:3773",
            "project_id": "proj-1",
            "provider": "codex",
            "model": "gpt-5",
            "model_options": {"effort": "high", "fast": True},
        }
    )
    assert spawn["project_id"] == "proj-1"

    with pytest.raises(ValueError, match="missing provider, model"):
        parse_t3code({"base_url": "http://127.0.0.1:3773", "project_id": "p"})
    with pytest.raises(TypeError, match="model_options"):
        parse_t3code(
            {
                "base_url": "http://127.0.0.1:3773",
                "project_id": "p",
                "provider": "c",
                "model": "m",
                "model_options": {"bad": 123},
            }
        )


def test_parse_autotitle() -> None:
    assert parse_autotitle(None) is None
    assert parse_autotitle(False) is None
    at = parse_autotitle(
        {
            "command": ["echo", "title"],
            "milestones": [1, 5],
            "quiet_seconds": 0,
            "interval": 2.0,
            "timeout": 10,
            "max_title_chars": 24,
            "title_hold": 300,
        }
    )
    assert at is not None and at["command"] == ["echo", "title"]
    with pytest.raises(ValueError, match="unknown keys: title_hold"):
        parse_autotitle({"command": ["echo"], "title_hold": 10}, allow_title_hold=False)
    with pytest.raises(ValueError, match="command is required"):
        parse_autotitle({})


def test_open_t3_stack_shutdown_order_and_partial_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    failing = ""

    class Tracked:
        def __init__(self, label: str) -> None:
            self.label = label
            events.append(f"open:{label}")
            if label == failing:
                raise RuntimeError(f"boom:{label}")

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            events.append(f"close:{self.label}")

    for owner, name in (
        (_app, "Core"),
        (_app, "Router"),
        (t3code, "T3Bridge"),
        (t3code, "T3FailureWatcher"),
    ):
        monkeypatch.setattr(owner, name, lambda *_, _name=name, **_kw: Tracked(_name))
    adapter = MockAdapter()
    runtime = MockRuntime()
    with open_t3_stack(
        data_dir=tmp_path,
        adapter=adapter,
        runtime=runtime,
        socket_path=tmp_path / "b.sock",
        system_prompt="sys",
    ) as stack_handles:
        assert isinstance(stack_handles, T3Stack)

    assert events == [
        "open:Core",
        "open:Router",
        "open:T3Bridge",
        "open:T3FailureWatcher",
        "close:T3FailureWatcher",
        "close:T3Bridge",
        "close:Router",
        "close:Core",
    ]

    # Failure in watcher unwinds bridge -> router -> core.
    events.clear()
    failing = "T3FailureWatcher"
    with (
        pytest.raises(RuntimeError, match="boom:T3FailureWatcher"),
        open_t3_stack(
            data_dir=tmp_path,
            adapter=adapter,
            runtime=runtime,
            socket_path=tmp_path / "b.sock",
            system_prompt="sys",
        ),
    ):
        pass

    assert events == [
        "open:Core",
        "open:Router",
        "open:T3Bridge",
        "open:T3FailureWatcher",
        "close:T3Bridge",
        "close:Router",
        "close:Core",
    ]


def test_start_autotitle_and_install_signals(tmp_path: Path) -> None:
    adapter = MockAdapter()
    stop = threading.Event()
    prev_handler = signal.getsignal(signal.SIGTERM)

    with contextlib.ExitStack() as stack:
        install_signals(stack, stop.set)
        installed = signal.getsignal(signal.SIGTERM)
        assert callable(installed)
        installed(signal.SIGTERM, None)
        assert stop.is_set()

        core = stack.enter_context(Core(data_dir=tmp_path, adapter=adapter))
        watcher = start_autotitle(
            stack,
            core,
            {
                "command": [sys.executable, "-c", "print('Short Title')"],
                "title_hold": 120.0,
                "max_title_chars": 20,
                "interval": 1.0,
                "start": False,
            },
        )
        assert watcher.poll_once() == 0

    assert signal.getsignal(signal.SIGTERM) == prev_handler


def test_app_imports_keep_optional_dependencies_lazy() -> None:
    code = (
        "import sys, agentkit.chat._app, agentkit.chat._app_config; "
        "loaded = [m for m in ('discord', 'websockets', 'agentkit.chat.t3code', 'agentkit.chat.autotitle') if m in sys.modules]; "
        "assert not loaded, f'eagerly imported: {loaded}'"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
