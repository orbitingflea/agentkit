"""Regression tests for lazy `agentkit.chat` and `agentkit.chat.t3code` exports."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from support.chat import chat

import agentkit.chat
import agentkit.chat.t3code
from agentkit.chat import MockAdapter, MockRuntime
from agentkit.chat._ipc import IPCServer
from agentkit.chat._types import ENV_SOCKET, ENV_TOKEN
from agentkit.chat.t3code import ENV_T3_SOCKET, ENV_T3_THREAD_ID, T3Bridge

SRC = Path(__file__).resolve().parents[2] / "src"

_FORBIDDEN_CHAT_CLI_MODULES = (
    "agentkit.chat._core",
    "agentkit.chat._core_outbox",
    "agentkit.chat._external",
    "agentkit.chat._ipc",
    "agentkit.chat._leak_guard",
    "agentkit.chat._prompts",
    "agentkit.chat._repost_guard",
    "agentkit.chat._router",
    "agentkit.chat._router_core",
    "agentkit.chat._router_engine",
    "agentkit.chat._router_store",
    "agentkit.chat._session",
    "agentkit.chat._store",
    "agentkit.chat._store_cache",
    "agentkit.chat._store_dir_watch",
    "agentkit.chat._store_log_cache",
    "agentkit.chat._subprocess",
    "agentkit.chat.testing",
    "asyncio",
)

_FORBIDDEN_T3_CLI_MODULES = (
    *_FORBIDDEN_CHAT_CLI_MODULES,
    "agentkit.chat._t3_bridge",
    "agentkit.chat._t3_client",
    "agentkit.chat._t3_failures",
    "agentkit.chat._t3_runtime",
    "agentkit.chat._t3_transport",
    "agentkit.chat._t3_voice",
    "agentkit.chat._t3_watcher",
    "http.client",
    "urllib.request",
)


def _run_probe(
    code: str,
    *,
    home: Path,
    env_extra: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    env = {
        **os.environ,
        "HOME": str(home),
        "PYTHONPATH": str(SRC),
    }
    for key in (
        "AGENT_LAUNCH_HOOK",
        ENV_SOCKET,
        ENV_TOKEN,
        ENV_T3_SOCKET,
        ENV_T3_THREAD_ID,
    ):
        env.pop(key, None)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads(proc.stdout)


@pytest.mark.parametrize(
    ("module_name", "module_obj", "expected_all", "forbidden_on_import"),
    [
        (
            "agentkit.chat",
            agentkit.chat,
            agentkit.chat.__all__,
            _FORBIDDEN_CHAT_CLI_MODULES,
        ),
        (
            "agentkit.chat.t3code",
            agentkit.chat.t3code,
            agentkit.chat.t3code.__all__,
            _FORBIDDEN_T3_CLI_MODULES,
        ),
    ],
)
def test_chat_public_exports_dir_identity_and_from_import(
    tmp_path: Path,
    module_name: str,
    module_obj: object,
    expected_all: list[str],
    forbidden_on_import: tuple[str, ...],
) -> None:
    assert set(expected_all) <= set(dir(module_obj))
    missing = "nonexistent_public_symbol_for_test"
    with pytest.raises(AttributeError):
        getattr(module_obj, missing)

    probe = f"""
import importlib, json, sys

mod = importlib.import_module({module_name!r})
before_access = sorted(sys.modules)
all_names = list(mod.__all__)
dir_names = set(dir(mod))
assert set(all_names) <= dir_names
ns = {{}}
for name in all_names:
    first = getattr(mod, name)
    second = getattr(mod, name)
    assert first is second
    assert name in mod.__dict__
    exec(f"from {module_name} import {{name}}", ns)
    assert ns[name] is first
print(json.dumps({{"before": before_access, "resolved": sorted(all_names)}}))
"""
    data = _run_probe(probe, home=tmp_path)
    assert data["resolved"] == sorted(expected_all)
    loaded_before = set(data["before"])
    unexpected = sorted(mod for mod in forbidden_on_import if mod in loaded_before)
    assert not unexpected, unexpected


def test_chat_testing_submodule_access_stays_lazy_and_cached(tmp_path: Path) -> None:
    probe = """
import importlib, json, sys
import agentkit.chat

assert "testing" in dir(agentkit.chat)
assert "agentkit.chat.testing" not in sys.modules
first = agentkit.chat.testing
second = agentkit.chat.testing
assert first is second
assert first is importlib.import_module("agentkit.chat.testing")
assert first.MockAdapter is agentkit.chat.MockAdapter
assert first.MockRuntime is agentkit.chat.MockRuntime
print(json.dumps({"ok": True}))
"""
    data = _run_probe(probe, home=tmp_path)
    assert data == {"ok": True}


@pytest.mark.skipif(shutil.which("pyrefly") is None, reason="pyrefly not installed")
@pytest.mark.parametrize(
    ("module_name", "filename"),
    [
        ("agentkit.chat", "bad_chat_attr.py"),
        ("agentkit.chat.t3code", "bad_t3code_attr.py"),
    ],
)
def test_chat_lazy_exports_reject_unknown_attribute_statically(
    tmp_path: Path,
    module_name: str,
    filename: str,
) -> None:
    bad = tmp_path / filename
    bad.write_text(
        f"import {module_name}\nx = {module_name}.no_such_symbol\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            "pyrefly",
            "check",
            "--preset",
            "default",
            "--python-interpreter-path",
            sys.executable,
            "--search-path",
            str(SRC),
            str(bad),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "missing-attribute" in proc.stdout + proc.stderr


@pytest.mark.parametrize(
    ("argv", "forbidden"),
    [
        (["chat", "--help"], _FORBIDDEN_CHAT_CLI_MODULES),
        (["chat", "t3", "--help"], _FORBIDDEN_T3_CLI_MODULES),
    ],
)
def test_chat_help_skips_heavy_imports(
    tmp_path: Path,
    argv: list[str],
    forbidden: tuple[str, ...],
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    probe = f"""
import contextlib, io, json, sys
from agentkit.cli import main

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    try:
        rc = main({argv!r})
    except SystemExit as exc:
        rc = exc.code
assert rc == 0
print(json.dumps({{"stdout": buf.getvalue(), "modules": sorted(sys.modules)}}))
"""
    data = _run_probe(probe, home=home)
    assert "usage: agentkit " in str(data["stdout"])
    loaded = set(data["modules"])
    unexpected = sorted(mod for mod in forbidden if mod in loaded)
    assert not unexpected, unexpected


def test_chat_t3_read_skips_heavy_imports(tmp_path: Path, sock: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    with (
        chat(tmp_path / "data", MockAdapter(), MockRuntime()) as (_, router),
        T3Bridge(router, socket_path=sock),
    ):
        router.on_message("p1", "k1", "hello from t3")
        argv = ["chat", "t3", "--socket", str(sock), "read"]
        probe = f"""
import contextlib, io, json, sys
from agentkit.cli import main

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = main({argv!r})
assert rc == 0
print(json.dumps({{"stdout": buf.getvalue(), "modules": sorted(sys.modules)}}))
"""
        data = _run_probe(probe, home=home, env_extra={ENV_T3_THREAD_ID: "sess-1"})

    assert "hello from t3" in str(data["stdout"])
    loaded = set(data["modules"])
    unexpected = sorted(mod for mod in _FORBIDDEN_T3_CLI_MODULES if mod in loaded)
    assert not unexpected, unexpected


def test_chat_read_skips_heavy_imports(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()

    def handler(
        _session_id: str, cmd: str, _args: dict[str, object]
    ) -> dict[str, object]:
        assert cmd == "read"
        return {"text": "[m-1] user: hello from ipc"}

    srv = IPCServer(handler)
    try:
        tok = srv.issue_token("sess-1")
        probe = """
import contextlib, io, json, sys
from agentkit.cli import main

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = main(["chat", "read"])
assert rc == 0
print(json.dumps({"stdout": buf.getvalue(), "modules": sorted(sys.modules)}))
"""
        data = _run_probe(
            probe,
            home=home,
            env_extra={ENV_SOCKET: srv.socket_path, ENV_TOKEN: tok},
        )
    finally:
        srv.close()

    assert "hello from ipc" in str(data["stdout"])
    loaded = set(data["modules"])
    unexpected = sorted(mod for mod in _FORBIDDEN_CHAT_CLI_MODULES if mod in loaded)
    assert not unexpected, unexpected
