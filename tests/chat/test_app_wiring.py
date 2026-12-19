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

from agentkit.chat._app import T3Stack, install_signals, open_t3_stack, start_autotitle
from agentkit.chat._app_config import (
    load_object,
    parse_autotitle,
    parse_status_feed,
    parse_t3code,
    parse_taskboard,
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
    with pytest.raises(ValueError, match="must not hold secrets; set ENV_TOKEN"):
        reject_unknown_keys(
            {"api_token": "secret"},
            {"a"},
            "config",
            secret_hint="set ENV_TOKEN",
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


def test_parse_autotitle_status_feed_and_taskboard() -> None:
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
    with pytest.raises(ValueError, match="milestones"):
        parse_autotitle({"command": ["echo"], "milestones": [0]})
    with pytest.raises(ValueError, match="max_title_chars"):
        parse_autotitle({"command": ["echo"], "max_title_chars": True})

    assert parse_status_feed(None) is None
    assert parse_status_feed(False) is None
    sf = parse_status_feed(
        {"command": ["feed"], "restart_delay": 2, "max_restart_delay": 10}
    )
    assert sf is not None and sf["restart_delay"] == 2
    with pytest.raises(ValueError, match="max_restart_delay must be >= restart_delay"):
        parse_status_feed(
            {"command": ["feed"], "restart_delay": 5, "max_restart_delay": 2}
        )
    with pytest.raises(ValueError, match="command"):
        parse_status_feed({"command": ["bad\x00cmd"]})

    assert parse_taskboard(None) is None
    assert parse_taskboard(False) is None
    tb = parse_taskboard(
        {
            "command": ["tasks"],
            "command_name": "my-board_1",
            "timeout": 5,
            "page_size": 8,
        }
    )
    assert tb is not None and tb["page_size"] == 8
    with pytest.raises(ValueError, match="command_name"):
        parse_taskboard({"command": ["tasks"], "command_name": "Bad Name!"})
    with pytest.raises(ValueError, match="page_size"):
        parse_taskboard({"command": ["tasks"], "page_size": 9})


def test_open_t3_stack_shutdown_order_and_partial_rollback(tmp_path: Path) -> None:
    events: list[str] = []

    class Tracked:
        def __init__(self, label: str, *, fail: bool = False) -> None:
            self.label = label
            events.append(f"open:{label}")
            if fail:
                raise RuntimeError(f"boom:{label}")

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            events.append(f"close:{self.label}")

    adapter = MockAdapter()
    runtime = MockRuntime()
    with open_t3_stack(
        data_dir=tmp_path,
        adapter=adapter,
        runtime=runtime,
        socket_path=tmp_path / "b.sock",
        system_prompt="sys",
        core_factory=lambda **kw: Tracked("core"),
        router_factory=lambda *a, **kw: Tracked("router"),
        bridge_factory=lambda *a, **kw: Tracked("bridge"),
        watcher_factory=lambda *a, **kw: Tracked("watcher"),
    ) as stack_handles:
        assert isinstance(stack_handles, T3Stack)

    assert events == [
        "open:core",
        "open:router",
        "open:bridge",
        "open:watcher",
        "close:watcher",
        "close:bridge",
        "close:router",
        "close:core",
    ]

    # Failure in watcher unwinds bridge -> router -> core.
    events.clear()
    with (
        pytest.raises(RuntimeError, match="boom:watcher"),
        open_t3_stack(
            data_dir=tmp_path,
            adapter=adapter,
            runtime=runtime,
            socket_path=tmp_path / "b.sock",
            system_prompt="sys",
            core_factory=lambda **kw: Tracked("core"),
            router_factory=lambda *a, **kw: Tracked("router"),
            bridge_factory=lambda *a, **kw: Tracked("bridge"),
            watcher_factory=lambda *a, **kw: Tracked("watcher", fail=True),
        ),
    ):
        pass

    assert events == [
        "open:core",
        "open:router",
        "open:bridge",
        "open:watcher",
        "close:bridge",
        "close:router",
        "close:core",
    ]


def test_start_autotitle_and_install_signals(tmp_path: Path) -> None:
    adapter = MockAdapter()
    stop = threading.Event()
    prev_handler = signal.getsignal(signal.SIGUSR1)

    with contextlib.ExitStack() as stack:
        install_signals(stack, stop, signals=(signal.SIGUSR1,))
        installed = signal.getsignal(signal.SIGUSR1)
        assert callable(installed)
        installed(signal.SIGUSR1, None)
        assert stop.is_set()

        core = stack.enter_context(Core(data_dir=tmp_path, adapter=adapter))
        watcher = start_autotitle(
            stack,
            core,
            tmp_path,
            {
                "command": [sys.executable, "-c", "print('Short Title')"],
                "title_hold": 120.0,
                "max_title_chars": 20,
                "interval": 1.0,
                "start": False,
            },
        )
        assert watcher.poll_once() == 0

    assert signal.getsignal(signal.SIGUSR1) == prev_handler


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
