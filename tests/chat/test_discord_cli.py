"""Tests for `agentkit-chat-discord` config loading, CLI wiring, and lazy imports."""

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

import agentkit.chat._discord_cli as discord_cli
import agentkit.chat.discord
from agentkit.chat import Core, Router
from agentkit.chat._discord_cli import load_config
from agentkit.chat.discord import (
    ENV_DISCORD_CONFIG,
    ENV_DISCORD_TOKEN,
    ENV_T3_TOKEN,
    DiscordAdapter,
    cli_entrypoint,
)
from agentkit.chat.t3code import T3Bridge, T3Runtime, t3_reply_hint, t3_system_prompt

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")


@pytest.fixture
def sock_dir() -> Iterator[Path]:
    # Short path under TMPDIR keeps AF_UNIX socket paths below the OS limit.
    path = Path(tempfile.mkdtemp(prefix="acdc-"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _config(tmp_path: Path, sock_dir: Path, **overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "data_dir": str(tmp_path / "data"),
        "socket_path": str(sock_dir / "bridge.sock"),
        "guild_ids": [1],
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


def _cli_env(monkeypatch: pytest.MonkeyPatch, *, token: str | None) -> None:
    for name in (ENV_DISCORD_TOKEN, ENV_DISCORD_CONFIG, ENV_T3_TOKEN):
        monkeypatch.delenv(name, raising=False)
    if token is not None:
        monkeypatch.setenv(ENV_DISCORD_TOKEN, token)
    monkeypatch.setenv(ENV_T3_TOKEN, "t3-secret-token")


def test_load_config_defaults_and_full(tmp_path: Path, sock_dir: Path) -> None:
    loaded = load_config(_write(tmp_path, _config(tmp_path, sock_dir)))
    assert (loaded.project, loaded.guild_ids, loaded.allowed_user_ids) == (
        "discord",
        frozenset({1}),
        None,
    )
    assert loaded.default_channel_id is None
    assert loaded.respond == "all"
    full = _config(
        tmp_path,
        sock_dir,
        project="team",
        guild_ids=[7, 8],
        allowed_user_ids=[9],
        respond="mention",
        default_channel_id=12,
    )
    full["t3code"].update(
        model_options={"reasoningEffort": "high", "fastMode": False},
        runtime_mode="approval-required",
        interaction_mode="plan",
        title_prefix="dc",
        timeout=10,
        tags=["agentkit-chat"],
    )
    loaded = load_config(_write(tmp_path, full))
    assert (loaded.project, loaded.guild_ids, loaded.allowed_user_ids) == (
        "team",
        frozenset({7, 8}),
        frozenset({9}),
    )
    assert loaded.t3code == full["t3code"]
    assert loaded.default_channel_id == 12
    assert loaded.respond == "mention"


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c: "[1]", "JSON object"),
        (lambda c: "{nope", "invalid config JSON"),
        (lambda c: {**c, "token": "x"}, "unknown keys: token"),
        (lambda c: {**c, "data_dir": ""}, "data_dir"),
        (lambda c: {k: v for k, v in c.items() if k != "socket_path"}, "socket_path"),
        (lambda c: {**c, "t3code": []}, "t3code must be an object"),
        (lambda c: {**c, "t3code": {**c["t3code"], "extra": 1}}, "unknown keys"),
        (
            lambda c: {**c, "t3code": {"base_url": "http://x"}},
            "missing project_id, provider, model",
        ),
        (
            lambda c: {**c, "t3code": {**c["t3code"], "model_options": {"a": 1}}},
            "model_options",
        ),
        (lambda c: {k: v for k, v in c.items() if k != "guild_ids"}, "guild_ids"),
        (lambda c: {**c, "guild_ids": []}, "guild_ids"),
        (lambda c: {**c, "guild_ids": 5}, "guild_ids"),
        (lambda c: {**c, "guild_ids": ["1"]}, "guild_ids"),
        (lambda c: {**c, "allowed_user_ids": [0]}, "allowed_user_ids"),
        (lambda c: {**c, "allowed_user_ids": "5"}, "allowed_user_ids"),
        (lambda c: {**c, "default_channel_id": 0}, "default_channel_id"),
        (lambda c: {**c, "default_channel_id": "5"}, "default_channel_id"),
        (lambda c: {**c, "default_channel_id": True}, "default_channel_id"),
        (lambda c: {**c, "respond": "reply"}, "respond"),
        (lambda c: {**c, "respond": None}, "respond"),
        (lambda c: {**c, "respond": True}, "respond"),
    ],
)
def test_load_config_rejects_invalid(
    tmp_path: Path, sock_dir: Path, mutate: Any, message: str
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        load_config(_write(tmp_path, mutate(_config(tmp_path, sock_dir))))


@pytest.mark.parametrize(
    ("config", "token", "message"),
    [
        (None, "discord-secret-token", "pass --config"),
        ({}, None, ENV_DISCORD_TOKEN),
        ("{bad", "discord-secret-token", "invalid config JSON"),
        ({"guild_ids": [-1]}, "discord-secret-token", "guild_ids"),
        ({"project": 3}, "discord-secret-token", "project"),
        (
            {
                "t3code": {
                    "base_url": "ftp://x",
                    "project_id": "p",
                    "provider": "c",
                    "model": "m",
                }
            },
            "discord-secret-token",
            "base_url",
        ),
        (
            {
                "t3code": {
                    "base_url": "http://x",
                    "project_id": "p",
                    "provider": "c",
                    "model": "m",
                    "tags": ["a\nb"],
                }
            },
            "discord-secret-token",
            "tags",
        ),
        (
            {
                "t3code": {
                    "base_url": "http://x",
                    "project_id": "p",
                    "provider": "c",
                    "model": "m",
                    "tags": "x",
                }
            },
            "discord-secret-token",
            "tags",
        ),
        (
            {
                "t3code": {
                    "base_url": "http://x",
                    "project_id": "p",
                    "provider": "c",
                    "model": "m",
                    "tags": [1],
                }
            },
            "discord-secret-token",
            "tags",
        ),
        (
            {
                "t3code": {
                    "base_url": "http://x",
                    "project_id": "p",
                    "provider": "c",
                    "model": "m",
                    "tags": None,
                }
            },
            "discord-secret-token",
            "tags",
        ),
    ],
)
def test_cli_reports_config_errors_without_tokens(
    tmp_path: Path,
    sock_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: str | dict[str, Any] | None,
    token: str | None,
    message: str,
) -> None:
    _cli_env(monkeypatch, token=token)
    argv: list[str] = []
    if config is not None:
        data = (
            config if isinstance(config, str) else _config(tmp_path, sock_dir, **config)
        )
        argv = ["--config", str(_write(tmp_path, data))]
    assert cli_entrypoint(argv) == 2
    captured = capsys.readouterr()
    assert message in captured.err
    assert "secret-token" not in captured.out + captured.err


def test_cli_missing_config_file_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli_env(monkeypatch, token="discord-secret-token")
    monkeypatch.setenv(ENV_DISCORD_CONFIG, str(tmp_path / "missing.json"))
    assert cli_entrypoint([]) == 2
    assert "missing.json" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("t3_overrides", "runtime_mode"),
    [
        ({}, "approval-required"),
        ({"runtime_mode": "full-access", "tags": [" bot ", "bot"]}, "full-access"),
    ],
)
def test_cli_wires_core_bridge_and_adapter(
    tmp_path: Path,
    sock_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    t3_overrides: dict[str, Any],
    runtime_mode: str,
) -> None:
    _cli_env(monkeypatch, token="discord-secret-token")
    config = _config(
        tmp_path,
        sock_dir,
        project="team",
        guild_ids=[5],
        allowed_user_ids=[6],
        respond="mention",
        default_channel_id=77,
    )
    config["t3code"].update(t3_overrides)
    monkeypatch.setenv(ENV_DISCORD_CONFIG, str(_write(tmp_path, config)))
    seen: dict[str, Any] = {"watcher_states": [], "lifecycle": []}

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

    def make_adapter(**kwargs: Any) -> DiscordAdapter:
        seen["adapter_kwargs"] = kwargs
        return DiscordAdapter(**kwargs)

    def make_router(core: Core, **kwargs: Any) -> Router:
        seen["core"] = core
        seen["router_kwargs"] = kwargs
        router = Router(core, **kwargs)
        seen["router"] = router
        return router

    orig_bind = DiscordAdapter.bind

    def spy_bind(self: DiscordAdapter, router: Router) -> None:
        seen["lifecycle"].append("bind")
        seen["bound_router"] = router
        orig_bind(self, router)

    def fake_run(self: DiscordAdapter) -> None:
        _ = self
        seen["lifecycle"].append("run")
        seen["watching"] = list(seen["watcher_states"])
        seen["socket_live"] = Path(config["socket_path"]).is_socket()

    def bridge(router: Router, **kwargs: Any) -> T3Bridge:
        seen["bridge_kwargs"] = kwargs
        return T3Bridge(router, **kwargs)

    monkeypatch.setattr(discord_cli, "T3Runtime", make_runtime)
    monkeypatch.setattr(agentkit.chat.discord, "DiscordAdapter", make_adapter)
    monkeypatch.setattr(discord_cli, "Router", make_router)
    monkeypatch.setattr(DiscordAdapter, "bind", spy_bind)
    monkeypatch.setattr(DiscordAdapter, "run", fake_run)
    monkeypatch.setattr(discord_cli, "T3Bridge", bridge)
    monkeypatch.setattr(agentkit.chat.discord, "T3FailureWatcher", FakeWatcher)
    assert cli_entrypoint([]) == 0
    assert seen["lifecycle"] == ["bind", "run"]
    assert seen["bound_router"] is seen["router"]
    assert isinstance(seen["core"], Core)
    assert seen["router"].core is seen["core"]
    runtime = seen["runtime"]
    assert isinstance(runtime, T3Runtime)
    assert seen["router_kwargs"]["runtime"] is runtime
    assert seen["watcher_args"] == (seen["router"], runtime)
    assert seen["watching"] == ["entered"]
    assert seen["watcher_states"] == ["entered", "closed"]
    assert seen["runtime_kwargs"]["runtime_mode"] == runtime_mode
    assert seen["runtime_kwargs"].get("tags") == (
        [" bot ", "bot"] if "tags" in t3_overrides else None
    )
    base_prompt = t3_system_prompt(
        config["socket_path"], supports_reply=True, supports_files=True
    )
    plain_prompt = t3_system_prompt(config["socket_path"])
    hint = "In Discord, mention a user with `<@user_id>`"
    assert "--reply-to" not in plain_prompt
    assert "--file" not in plain_prompt
    assert "--reply-to" in base_prompt
    assert "--file" in base_prompt
    assert hint not in base_prompt
    sys_prompt = seen["runtime_kwargs"]["system_prompt"]
    assert sys_prompt.startswith(base_prompt)
    assert hint in sys_prompt
    assert seen["router_kwargs"]["system_prompt"] == sys_prompt
    assert seen["socket_live"]
    akw = seen["adapter_kwargs"]
    assert (akw["project"], akw["guild_ids"], akw["allowed_user_ids"]) == (
        "team",
        frozenset({5}),
        frozenset({6}),
    )
    assert akw["token"] == "discord-secret-token"
    assert akw["respond"] == "mention"
    assert akw["default_channel_id"] == 77
    assert seen["runtime_kwargs"]["reply_hint"] == t3_reply_hint(config["socket_path"])
    bridge_kwargs = seen["bridge_kwargs"]
    assert bridge_kwargs["validate_bind_session"] == runtime.validate_session
    resolve = bridge_kwargs["resolve_open_project"]
    with pytest.raises(ValueError, match="Invalid Discord channel id"):
        resolve("abc")
    # Both the default and an explicit channel reach the stopped adapter.
    for raw in (None, "12"):
        with pytest.raises(RuntimeError, match="not running"):
            resolve(raw)
    assert not Path(config["socket_path"]).exists()


def test_import_stays_free_of_discord() -> None:
    code = (
        "import sys, agentkit-chat\n"
        "print('discord' in sys.modules, 'agentkit.chat.discord' in sys.modules)\n"
        "import agentkit.chat.discord\n"
        "print('discord' in sys.modules)\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = _SRC_DIR
    result = subprocess.run(
        [sys.executable, "-c", code],
        text=True,
        capture_output=True,
        env=env,
        check=True,
    )
    assert result.stdout == "False False\nFalse\n"


def test_cli_wires_taskboard_config(
    tmp_path: Path, sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentkit.chat._discord_taskboard import TaskboardConfig

    _cli_env(monkeypatch, token="tok")
    cfg = _config(
        tmp_path,
        sock_dir,
        taskboard={
            "command": ["tb-cli", "--json"],
            "command_name": "board",
            "timeout": 4,
            "page_size": 5,
        },
    )
    monkeypatch.setenv(ENV_DISCORD_CONFIG, str(_write(tmp_path, cfg)))
    seen: dict[str, Any] = {}

    def make_adapter(**kwargs: Any) -> DiscordAdapter:
        seen["taskboard"] = kwargs["taskboard"]
        return DiscordAdapter(**kwargs)

    monkeypatch.setattr(agentkit.chat.discord, "DiscordAdapter", make_adapter)
    monkeypatch.setattr(DiscordAdapter, "run", lambda self: None)
    assert cli_entrypoint([]) == 0
    assert seen["taskboard"] == TaskboardConfig(
        command=("tb-cli", "--json"),
        command_name="board",
        timeout=4.0,
        page_size=5,
    )
    with pytest.raises(TypeError, match="TaskboardConfig"):
        DiscordAdapter(token="tok", guild_ids=[1], taskboard=123)
