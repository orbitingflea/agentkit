"""Tests for status options, `status_feed`/`autotitle` config, and `agentkit-chat-discord` wiring."""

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
from support.chat import chat
from support.cli import SRC_DIR

import agentkit.chat._status_feed as status_feed_mod
import agentkit.chat.discord as discord_mod
from agentkit.chat import MockAdapter, MockRuntime, autotitle
from agentkit.chat._discord_cli import load_config
from agentkit.chat.discord import (
    ENV_DISCORD_CONFIG,
    ENV_DISCORD_TOKEN,
    DiscordAdapter,
    cli_entrypoint,
)

_PROJECT = "discord-1-2"
_FEED_CMD = ["status-feed", "--watch"]


@pytest.fixture
def sock_dir() -> Iterator[Path]:
    # A short directory keeps AF_UNIX socket paths below the OS limit.
    path = Path(tempfile.mkdtemp(prefix="acds-"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _base_config(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "data_dir": str(tmp_path / "data"),
        "socket_path": str(tmp_path / "b.sock"),
        "guild_ids": [1],
        "t3code": {
            "base_url": "http://127.0.0.1:1",
            "project_id": "p",
            "provider": "codex",
            "model": "m",
        },
    }
    config.update(overrides)
    return config


def _write(tmp_path: Path, config: object) -> Path:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path


_FULL_FEED = {
    "command": _FEED_CMD,
    "startup_timeout": 5,
    "restart_delay": 0.5,
    "max_restart_delay": 15,
}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("omit", None),
        (None, None),
        (False, None),
        ({"command": _FEED_CMD}, {"command": _FEED_CMD}),
        (_FULL_FEED, _FULL_FEED),
    ],
)
def test_load_config_status_feed(
    tmp_path: Path, value: object, expected: object
) -> None:
    config = _base_config(tmp_path)
    if value != "omit":
        config["status_feed"] = value
    assert load_config(_write(tmp_path, config)).status_feed == expected


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (True, "must be an object"),
        ("yes", "must be an object"),
        (1, "must be an object"),
        ({}, "command"),
        ({"command": []}, "command"),
        ({"command": "feed"}, "command"),
        ({"command": ["feed", ""]}, "command"),
        ({"command": ["feed", "bad\x00arg"]}, "command"),
        ({"command": _FEED_CMD, "extra": 1}, "unknown keys: extra"),
        ({"command": _FEED_CMD, "startup_timeout": 0}, "startup_timeout"),
        ({"command": _FEED_CMD, "startup_timeout": -1}, "startup_timeout"),
        ({"command": _FEED_CMD, "startup_timeout": 10**400}, "startup_timeout"),
        ({"command": _FEED_CMD, "startup_timeout": True}, "startup_timeout"),
        ({"command": _FEED_CMD, "startup_timeout": "5"}, "startup_timeout"),
        ({"command": _FEED_CMD, "restart_delay": 0}, "restart_delay"),
        ({"command": _FEED_CMD, "restart_delay": True}, "restart_delay"),
        ({"command": _FEED_CMD, "max_restart_delay": 0}, "max_restart_delay"),
        ({"command": _FEED_CMD, "max_restart_delay": "30"}, "max_restart_delay"),
        (
            {"command": _FEED_CMD, "restart_delay": 10, "max_restart_delay": 5},
            "max_restart_delay must be >= restart_delay",
        ),
        (
            {"command": _FEED_CMD, "restart_delay": 45},
            "max_restart_delay must be >= restart_delay",
        ),
        (
            {"command": _FEED_CMD, "max_restart_delay": 0.5},
            "max_restart_delay must be >= restart_delay",
        ),
    ],
)
def test_load_config_rejects_invalid_status_feed(
    tmp_path: Path, value: object, message: str
) -> None:
    config = _base_config(tmp_path, status_feed=value)
    with pytest.raises((TypeError, ValueError), match=message):
        load_config(_write(tmp_path, config))


def test_load_config_rejects_removed_legacy_key(tmp_path: Path) -> None:
    config = _base_config(tmp_path, agentkit-task=True)
    with pytest.raises(ValueError, match="unknown keys: agentkit-task"):
        load_config(_write(tmp_path, config))


@pytest.mark.parametrize(
    ("value", "expected"), [("omit", 60.0), (0, 0.0), (45.5, 45.5)]
)
def test_load_config_status_unblock_delay(
    tmp_path: Path, value: object, expected: float
) -> None:
    config = _base_config(tmp_path)
    if value != "omit":
        config["status_unblock_delay"] = value
    assert load_config(_write(tmp_path, config)).status_unblock_delay == expected


@pytest.mark.parametrize("bad", [-1, True, "60", 10**400])
def test_load_config_rejects_invalid_status_unblock_delay(
    tmp_path: Path, bad: object
) -> None:
    config = _base_config(tmp_path, status_unblock_delay=bad)
    with pytest.raises(ValueError, match="status_unblock_delay"):
        load_config(_write(tmp_path, config))


def _cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: dict[str, Any]
) -> dict[str, Any]:
    monkeypatch.setenv(ENV_DISCORD_TOKEN, "discord-token")
    monkeypatch.setenv(ENV_DISCORD_CONFIG, str(_write(tmp_path, config)))
    seen: dict[str, Any] = {}

    def fake_run(self: DiscordAdapter) -> None:
        seen["reconcile"] = self._settings.reconcile_status
        seen["wants"] = {
            thread_id for thread_id in (333, 444) if self._names.wants(str(thread_id))
        }
        seen["prefixes"] = {
            thread_id: (
                None
                if (view := self.inspect_name(str(thread_id))) is None
                else view.badge
            )
            for thread_id in (333, 444)
        }

    monkeypatch.setattr(DiscordAdapter, "run", fake_run)
    seen["code"] = cli_entrypoint([])
    return seen


def test_cli_seeds_statuses_from_status_feed_before_run(
    tmp_path: Path, sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, runtime = MockAdapter(), MockRuntime()
    data_dir = str(tmp_path / "data")
    with chat(data_dir, adapter, runtime) as (_, router):
        router.on_message(_PROJECT, "333", "hi")
        router.on_message(_PROJECT, "444", "bye")
        s1 = router.session("sess-1")
        assert s1 is not None
        thread_id = s1.thread_id

    feed_script = tmp_path / "feed.py"
    feed_script.write_text(
        f"import json, time\n"
        f"print(json.dumps({{{thread_id!r}: 'in_progress'}}), flush=True)\n"
        f"time.sleep(60)\n",
        encoding="utf-8",
    )
    config = _base_config(
        tmp_path,
        socket_path=str(sock_dir / "b.sock"),
        status_feed={"command": [sys.executable, "-u", str(feed_script)]},
    )
    seen = _cli(tmp_path, monkeypatch, config)
    assert seen == {
        "reconcile": True,
        "wants": {333},
        "prefixes": {333: "⏩ ", 444: None},
        "code": 0,
    }


def test_cli_without_status_feed_skips_watcher(
    tmp_path: Path, sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_: Any, **__: Any) -> None:
        raise AssertionError("watcher must stay off")

    monkeypatch.setattr(status_feed_mod, "StatusFeedWatcher", boom)
    config = _base_config(
        tmp_path, socket_path=str(sock_dir / "b.sock"), status_feed=False
    )
    seen = _cli(tmp_path, monkeypatch, config)
    assert seen == {
        "reconcile": False,
        "wants": set(),
        "prefixes": {333: None, 444: None},
        "code": 0,
    }


def test_cli_reports_status_feed_startup_failure(
    tmp_path: Path,
    sock_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = _base_config(
        tmp_path,
        socket_path=str(sock_dir / "b.sock"),
        status_feed={
            "command": [sys.executable, "-c", "import sys; sys.exit(4)"],
            "startup_timeout": 5.0,
        },
    )
    seen = _cli(tmp_path, monkeypatch, config)
    assert seen == {"code": 2}
    assert "exited with code 4" in capsys.readouterr().err
    assert not (sock_dir / "b.sock").exists()


def test_discord_import_stays_free_of_status_feed_and_discord() -> None:
    code = (
        "import sys, agentkit-chat, agentkit.chat.discord\n"
        "print(sorted(m for m in sys.modules if m in {'agentkit.chat._status_feed', 'discord'}))\n"
    )
    env = {**os.environ, "PYTHONPATH": SRC_DIR}
    result = subprocess.run(
        [sys.executable, "-c", code],
        text=True,
        capture_output=True,
        env=env,
        check=True,
    )
    assert result.stdout == "[]\n"


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"status_delay": 0}, ValueError),
        ({"status_delay": float("inf")}, ValueError),
        ({"status_delay": True}, ValueError),
        ({"status_unblock_delay": -1}, ValueError),
        ({"status_unblock_delay": float("inf")}, ValueError),
        ({"status_unblock_delay": True}, ValueError),
        ({"status_cooldown_window": -1}, ValueError),
        ({"status_max_renames": 0}, ValueError),
        ({"status_max_renames": 1.5}, TypeError),
        ({"status_max_renames": True}, TypeError),
        ({"reconcile_status": 1}, TypeError),
    ],
)
def test_adapter_rejects_invalid_status_options(
    kwargs: dict[str, Any], error: type[Exception]
) -> None:
    with pytest.raises(error):
        DiscordAdapter(token="t", guild_ids=[1], **kwargs)


@pytest.mark.parametrize(("send_timeout", "limit"), [(5.0, 30.0), (90.0, 90.0)])
def test_real_client_raises_long_rate_limits(
    monkeypatch: pytest.MonkeyPatch, send_timeout: float, limit: float
) -> None:
    import discord

    seen: list[float | None] = []

    async def fake_start(self: discord.Client, _token: str) -> None:
        seen.append(self.http.max_ratelimit_timeout)

    monkeypatch.setattr(discord.Client, "start", fake_start)
    DiscordAdapter(token="t", guild_ids=[1], send_timeout=send_timeout).run()
    assert seen == [limit]


_CMD = ["title-gen", "--plain"]


_FULL = {
    "command": _CMD,
    "milestones": [1, 5],
    "quiet_seconds": 0,
    "interval": 0.5,
    "timeout": 60,
    "max_title_chars": 30,
}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("omit", None),
        (None, None),
        (False, None),
        ({"command": _CMD}, {"command": _CMD}),
        (_FULL, _FULL),
    ],
)
def test_load_config_autotitle(tmp_path: Path, value: Any, expected: Any) -> None:
    config = _base_config(tmp_path)
    if value != "omit":
        config["autotitle"] = value
    assert load_config(_write(tmp_path, config)).autotitle == expected


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (True, "must be an object"),
        ("yes", "must be an object"),
        (1, "must be an object"),
        ({}, "command"),
        ({"command": []}, "command"),
        ({"command": "title-gen"}, "command"),
        ({"command": ["title-gen", ""]}, "command"),
        ({"command": _CMD, "extra": 1}, "unknown keys: extra"),
        ({"command": _CMD, "milestones": []}, "milestones"),
        ({"command": _CMD, "milestones": [0]}, "milestones"),
        ({"command": _CMD, "milestones": [True]}, "milestones"),
        ({"command": _CMD, "milestones": [1.0]}, "milestones"),
        ({"command": _CMD, "quiet_seconds": -1}, "quiet_seconds"),
        ({"command": _CMD, "quiet_seconds": 10**400}, "quiet_seconds"),
        ({"command": _CMD, "interval": 0}, "interval"),
        ({"command": _CMD, "interval": 10**400}, "interval"),
        ({"command": _CMD, "interval": True}, "interval"),
        ({"command": _CMD, "timeout": 0}, "timeout"),
        ({"command": _CMD, "timeout": 10**400}, "timeout"),
        ({"command": _CMD, "timeout": "5"}, "timeout"),
        ({"command": _CMD, "max_title_chars": 0}, "max_title_chars"),
        ({"command": _CMD, "max_title_chars": -1}, "max_title_chars"),
        ({"command": _CMD, "max_title_chars": True}, "max_title_chars"),
        ({"command": _CMD, "max_title_chars": 24.0}, "max_title_chars"),
        ({"command": _CMD, "max_title_chars": "24"}, "max_title_chars"),
    ],
)
def test_load_config_rejects_invalid_autotitle(
    tmp_path: Path, value: object, message: str
) -> None:
    config = _base_config(tmp_path, autotitle=value)
    with pytest.raises((TypeError, ValueError), match=message):
        load_config(_write(tmp_path, config))


def test_discord_import_stays_free_of_autotitle() -> None:
    code = "import sys, agentkit-chat, agentkit.chat.discord\nprint('agentkit.chat.autotitle' in sys.modules)\n"
    env = {**os.environ, "PYTHONPATH": SRC_DIR}
    result = subprocess.run(
        [sys.executable, "-c", code],
        text=True,
        capture_output=True,
        env=env,
        check=True,
    )
    assert result.stdout == "False\n"


def test_cli_wires_autotitle_watcher(
    tmp_path: Path, sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[dict[str, Any]] = []
    real_gen = autotitle.CommandTitleGenerator
    gen_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    real_adapter = discord_mod.DiscordAdapter
    adapter_kwargs: list[dict[str, Any]] = []

    class FakeWatcher:
        def __init__(self, core: Any, data_dir: Any, **kwargs: Any) -> None:
            made.append({"data_dir": data_dir, **kwargs})

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            made.append({"closed": True})

    def spy_gen(*args: Any, **kwargs: Any) -> autotitle.CommandTitleGenerator:
        gen_calls.append((args, kwargs))
        return real_gen(*args, **kwargs)

    def spy_adapter(*args: Any, **kwargs: Any) -> DiscordAdapter:
        adapter_kwargs.append(kwargs)
        return real_adapter(*args, **kwargs)

    monkeypatch.setattr(autotitle, "AutoTitleWatcher", FakeWatcher)
    monkeypatch.setattr(autotitle, "CommandTitleGenerator", spy_gen)
    monkeypatch.setattr(discord_mod, "DiscordAdapter", spy_adapter)
    options = {
        "command": _CMD,
        "timeout": 9,
        "interval": 3,
        "max_title_chars": 12,
        "title_hold": 5,
    }
    config = _base_config(
        tmp_path, socket_path=str(sock_dir / "b.sock"), autotitle=options
    )
    assert _cli(tmp_path, monkeypatch, config)["code"] == 0
    first, closed = made
    generator = first.pop("generate")
    assert isinstance(generator, real_gen)
    assert gen_calls == [((_CMD,), {"timeout": 9, "max_title_chars": 12})]
    project_filter = first.pop("project_filter")
    assert project_filter("discord-1-2") is True
    assert project_filter("discord-9-2") is False
    assert project_filter("other-1-2") is False
    assert "on_first_attempt" not in first
    assert len(adapter_kwargs) == 1 and adapter_kwargs[0]["title_hold"] == 5
    assert first == {"data_dir": config["data_dir"], "interval": 3}
    assert closed == {"closed": True}


def test_cli_reports_autotitle_init_failure(
    tmp_path: Path,
    sock_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def broken(*_: Any, **__: Any) -> None:
        raise OSError("cannot scan data dir")

    monkeypatch.setattr(autotitle, "AutoTitleWatcher", broken)
    config = _base_config(
        tmp_path, socket_path=str(sock_dir / "b.sock"), autotitle={"command": _CMD}
    )
    assert _cli(tmp_path, monkeypatch, config) == {"code": 2}
    assert "cannot scan data dir" in capsys.readouterr().err
    assert not (sock_dir / "b.sock").exists()
