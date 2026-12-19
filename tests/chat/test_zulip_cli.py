"""Tests for `agentkit-chat-zulip` config loading, CLI wiring, and zero-dep imports."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self

import pytest

import agentkit.chat._zulip_cli as zulip_cli
import agentkit.chat.zulip
from agentkit.chat import Core, Router
from agentkit.chat._prompts import t3_reply_hint, zulip_system_prompt
from agentkit.chat._zulip_cli import load_config
from agentkit.chat.t3code import T3Bridge, T3Runtime
from agentkit.chat.zulip import (
    ENV_T3_TOKEN,
    ENV_ZULIP_CONFIG,
    ENV_ZULIP_RC,
    StreamConfig,
    ZulipAdapter,
    ZulipReadBackend,
    cli_entrypoint,
)

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")


@pytest.fixture
def sock_dir() -> Iterator[Path]:
    path = Path(tempfile.mkdtemp(prefix="aczu-"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _config(tmp_path: Path, sock_dir: Path, **overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "data_dir": str(tmp_path / "data"),
        "socket_path": str(sock_dir / "bridge.sock"),
        "streams": [10],
        "t3code": {
            "base_url": "http://127.0.0.1:1",
            "project_id": "proj-1",
            "provider": "codex",
            "model": "gpt-5-codex",
        },
    }
    config.update(overrides)
    return config


def _write(tmp_path: Path, config: object) -> Path:
    path = tmp_path / "config.json"
    path.write_text(config if isinstance(config, str) else json.dumps(config))
    return path


def _write_rc(tmp_path: Path) -> Path:
    rc = tmp_path / "bot.zuliprc"
    rc.write_text(
        "[api]\nemail=bot@example.com\nkey=zulip-secret-key\nsite=https://z.example.com\n",
        encoding="utf-8",
    )
    return rc


def _cli_env(monkeypatch: pytest.MonkeyPatch, *, rc: Path | None) -> None:
    for name in (ENV_ZULIP_CONFIG, ENV_ZULIP_RC, ENV_T3_TOKEN):
        monkeypatch.delenv(name, raising=False)
    if rc is not None:
        monkeypatch.setenv(ENV_ZULIP_RC, str(rc))
    monkeypatch.setenv(ENV_T3_TOKEN, "t3-secret-token")


def test_load_config_defaults_and_full(tmp_path: Path, sock_dir: Path) -> None:
    loaded = load_config(_write(tmp_path, _config(tmp_path, sock_dir)))
    assert loaded.project == "zulip"
    assert loaded.streams == (StreamConfig(10, "all", False),)
    assert loaded.listen_public_streams is False
    assert loaded.listen_private_streams is False
    assert loaded.blocked_stream_ids == frozenset()
    assert loaded.read_public_streams is False
    assert loaded.read_private_streams is False
    assert loaded.read_streams == frozenset()
    assert loaded.blocked_read_stream_ids == frozenset()
    assert loaded.allowed_user_ids is None
    assert loaded.allow_guests is False
    assert loaded.adopt_history == 30
    assert loaded.send_timeout == 30.0
    assert loaded.operator_user_id is None

    full = _config(
        tmp_path,
        sock_dir,
        project="lab",
        streams=[
            10,
            {"id": 15, "respond": "mention"},
            {"id": 20, "all_topics": True},
        ],
        listen_public_streams=True,
        listen_private_streams=True,
        blocked_stream_ids=[30, 40],
        read_public_streams=True,
        read_private_streams=True,
        read_streams=[50, 60],
        blocked_read_stream_ids=[70],
        allowed_user_ids=[42, 43],
        allow_guests=True,
        adopt_history=15,
        send_timeout=12.5,
        operator_user_id=99,
    )
    full["t3code"]["runtime_mode"] = "full-access"
    loaded = load_config(_write(tmp_path, full))
    assert loaded.project == "lab"
    assert loaded.streams == (
        StreamConfig(10, "all", False),
        StreamConfig(15, "mention", False),
        StreamConfig(20, "all", True),
    )
    assert loaded.listen_public_streams is True
    assert loaded.listen_private_streams is True
    assert loaded.blocked_stream_ids == frozenset({30, 40})
    assert loaded.read_public_streams is True
    assert loaded.read_private_streams is True
    assert loaded.read_streams == frozenset({50, 60})
    assert loaded.blocked_read_stream_ids == frozenset({70})
    assert loaded.allowed_user_ids == frozenset({42, 43})
    assert loaded.allow_guests is True
    assert loaded.adopt_history == 15
    assert loaded.send_timeout == 12.5
    assert loaded.operator_user_id == 99
    assert loaded.t3code["runtime_mode"] == "full-access"

    # `streams` is optional when either default switch is True, and `blocked_stream_ids=[]` is valid.
    pub_only = {
        k: v for k, v in _config(tmp_path, sock_dir).items() if k != "streams"
    } | {"listen_public_streams": True, "blocked_stream_ids": []}
    loaded_pub = load_config(_write(tmp_path, pub_only))
    assert loaded_pub.streams == ()
    assert loaded_pub.listen_public_streams is True
    assert loaded_pub.listen_private_streams is False
    assert loaded_pub.blocked_stream_ids == frozenset()

    priv_only = _config(tmp_path, sock_dir, streams=[], listen_private_streams=True)
    loaded_priv = load_config(_write(tmp_path, priv_only))
    assert loaded_priv.streams == ()
    assert loaded_priv.listen_private_streams is True


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c: "[1]", "JSON object"),
        (lambda c: "{bad", "invalid config JSON"),
        (lambda c: {**c, "api_key": "x"}, "secrets"),
        (lambda c: {**c, "token": "x"}, "secrets"),
        (lambda c: {**c, "extra": 1}, "unknown keys"),
        (lambda c: {k: v for k, v in c.items() if k != "streams"}, "streams"),
        (lambda c: {**c, "streams": []}, "streams"),
        (
            lambda c: {
                **c,
                "streams": [{"id": 10, "respond": "mention", "all_topics": True}],
            },
            "respond='all'",
        ),
        (lambda c: {**c, "streams": None, "listen_public_streams": True}, "streams"),
        (lambda c: {**c, "listen_public_streams": "yes"}, "listen_public_streams"),
        (lambda c: {**c, "listen_private_streams": 1}, "listen_private_streams"),
        (lambda c: {**c, "blocked_stream_ids": [0]}, "blocked_stream_ids"),
        (lambda c: {**c, "blocked_stream_ids": [True]}, "blocked_stream_ids"),
        (lambda c: {**c, "blocked_stream_ids": "10"}, "blocked_stream_ids"),
        (lambda c: {**c, "blocked_stream_ids": [10]}, "overlap"),
        (lambda c: {**c, "read_public_streams": "yes"}, "read_public_streams"),
        (lambda c: {**c, "read_private_streams": 1}, "read_private_streams"),
        (lambda c: {**c, "read_streams": [0]}, "read_streams"),
        (lambda c: {**c, "read_streams": [True]}, "read_streams"),
        (lambda c: {**c, "read_streams": "20"}, "read_streams"),
        (lambda c: {**c, "blocked_read_stream_ids": [0]}, "blocked_read_stream_ids"),
        (
            lambda c: {**c, "read_streams": [20], "blocked_read_stream_ids": [20]},
            "overlap",
        ),
        (
            lambda c: {
                **c,
                "streams": [10, {"id": 20, "respond": "all"}],
                "blocked_stream_ids": [20],
            },
            "overlap",
        ),
        (lambda c: {**c, "allowed_user_ids": [0]}, "allowed_user_ids"),
        (lambda c: {**c, "allow_guests": "no"}, "allow_guests"),
        (lambda c: {**c, "adopt_history": -1}, "adopt_history"),
        (lambda c: {**c, "send_timeout": 0}, "send_timeout"),
        (lambda c: {**c, "operator_user_id": 0}, "operator_user_id"),
        (lambda c: {**c, "operator_user_id": True}, "operator_user_id"),
    ],
)
def test_load_config_rejects_invalid(
    tmp_path: Path, sock_dir: Path, mutate: Any, message: str
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        load_config(_write(tmp_path, mutate(_config(tmp_path, sock_dir))))


def test_cli_errors_and_no_secret_leak(
    tmp_path: Path,
    sock_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = _write_rc(tmp_path)
    _cli_env(monkeypatch, rc=rc)
    assert cli_entrypoint([]) == 2
    assert "pass --config" in capsys.readouterr().err

    _cli_env(monkeypatch, rc=None)
    cfg = _write(tmp_path, _config(tmp_path, sock_dir))
    assert cli_entrypoint(["--config", str(cfg)]) == 2
    assert ENV_ZULIP_RC in capsys.readouterr().err

    _cli_env(monkeypatch, rc=rc)
    bad = _write(tmp_path, _config(tmp_path, sock_dir, streams=[]))
    assert cli_entrypoint(["--config", str(bad)]) == 2
    out = capsys.readouterr()
    assert "streams" in out.err
    assert "zulip-secret-key" not in out.out + out.err
    assert "t3-secret-token" not in out.out + out.err

    # Missing websockets fails cleanly before startup.
    monkeypatch.setitem(sys.modules, "websockets", None)
    assert cli_entrypoint(["--config", str(cfg)]) == 2
    assert "agentkit-chat-zulip requires agentkit-chat[t3code]" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("t3_overrides", "expected_mode"),
    [({}, "approval-required"), ({"runtime_mode": "full-access"}, "full-access")],
)
def test_cli_wires_core_router_bridge_watcher_and_adapter(
    tmp_path: Path,
    sock_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    t3_overrides: dict[str, Any],
    expected_mode: str,
) -> None:
    import agentkit.chat.t3code as t3code_mod

    rc = _write_rc(tmp_path)
    _cli_env(monkeypatch, rc=rc)
    cfg = _config(
        tmp_path,
        sock_dir,
        project="lab",
        streams=[10, {"id": 20, "respond": "all"}],
        listen_public_streams=True,
        listen_private_streams=False,
        blocked_stream_ids=[30],
        read_public_streams=True,
        read_private_streams=False,
        read_streams=[50],
        blocked_read_stream_ids=[60],
        allowed_user_ids=[7],
        operator_user_id=77,
    )
    cfg["t3code"].update(t3_overrides)
    monkeypatch.setenv(ENV_ZULIP_CONFIG, str(_write(tmp_path, cfg)))
    seen: dict[str, Any] = {"lifecycle": [], "watcher_states": []}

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

    def make_adapter(**kwargs: Any) -> ZulipAdapter:
        seen["adapter_kwargs"] = kwargs
        return ZulipAdapter(**kwargs)

    def make_router(core: Core, **kwargs: Any) -> Router:
        seen["core"] = core
        seen["router_kwargs"] = kwargs
        router = Router(core, **kwargs)
        seen["router"] = router
        return router

    orig_bind = ZulipAdapter.bind

    def spy_bind(self: ZulipAdapter, router: Router) -> None:
        seen["lifecycle"].append("bind")
        orig_bind(self, router)

    def fake_run(self: ZulipAdapter) -> None:
        _ = self
        seen["lifecycle"].append("run")
        seen["socket_live"] = Path(cfg["socket_path"]).is_socket()

    monkeypatch.setattr(t3code_mod, "T3Runtime", make_runtime)
    monkeypatch.setattr(t3code_mod, "T3FailureWatcher", FakeWatcher)
    monkeypatch.setattr(t3code_mod, "T3Bridge", T3Bridge)
    monkeypatch.setattr(agentkit.chat.zulip, "ZulipAdapter", make_adapter)
    monkeypatch.setattr(zulip_cli, "Router", make_router)
    monkeypatch.setattr(ZulipAdapter, "bind", spy_bind)
    monkeypatch.setattr(ZulipAdapter, "run", fake_run)

    assert cli_entrypoint([]) == 0
    assert seen["lifecycle"] == ["bind", "run"]
    assert seen["watcher_states"] == ["entered", "closed"]
    assert seen["socket_live"] is True
    assert seen["runtime_kwargs"]["runtime_mode"] == expected_mode
    expected_prompt = zulip_system_prompt(cfg["socket_path"])
    assert seen["runtime_kwargs"]["system_prompt"] == expected_prompt
    assert seen["router_kwargs"]["system_prompt"] == expected_prompt
    assert seen["runtime_kwargs"]["reply_hint"] == t3_reply_hint(cfg["socket_path"])
    assert seen["adapter_kwargs"]["project"] == "lab"
    assert seen["adapter_kwargs"]["listen_public_streams"] is True
    assert seen["adapter_kwargs"]["listen_private_streams"] is False
    assert seen["adapter_kwargs"]["blocked_stream_ids"] == frozenset({30})
    assert seen["adapter_kwargs"]["read_public_streams"] is True
    assert seen["adapter_kwargs"]["read_private_streams"] is False
    assert seen["adapter_kwargs"]["read_streams"] == frozenset({50})
    assert seen["adapter_kwargs"]["blocked_read_stream_ids"] == frozenset({60})
    assert seen["adapter_kwargs"]["allowed_user_ids"] == frozenset({7})
    assert seen["adapter_kwargs"]["operator_user_id"] == 77
    assert seen["adapter_kwargs"]["credentials"].email == "bot@example.com"
    externals = seen["router_kwargs"]["externals"]
    assert any(
        isinstance(b, ZulipReadBackend) and b.prefix == "lab-ro" for b in externals
    )

    # Without read-only config, no ZulipReadBackend is added to externals.
    monkeypatch.setenv(
        ENV_ZULIP_CONFIG, str(_write(tmp_path, _config(tmp_path, sock_dir)))
    )
    assert cli_entrypoint([]) == 0
    assert not any(
        isinstance(b, ZulipReadBackend) for b in seen["router_kwargs"]["externals"]
    )


def test_import_stays_zero_dependency() -> None:
    code = (
        "import sys, agentkit-chat\n"
        "print('agentkit.chat.zulip' in sys.modules)\n"
        "import agentkit.chat.zulip\n"
        "print('websockets' in sys.modules, 'discord' in sys.modules)\n"
    )
    env = {**os.environ, "PYTHONPATH": _SRC_DIR}
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert out.stdout == "False\nFalse False\n"
