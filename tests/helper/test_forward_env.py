"""Tests for XDG_DATA_HOME and forward_env propagation across hook, worker, and MCP."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import Plugin, _cli


def test_spawn_forwards_xdg_data_home_and_extra_env_via_systemd_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "sess" / "light"
    root.mkdir(parents=True)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "custom-data"))
    monkeypatch.setenv("MY_STORE_ROOT", str(tmp_path / "custom-store"))
    monkeypatch.setenv("UNRELATED_SECRET", "do-not-forward")
    monkeypatch.delenv("UNSET_STORE_ROOT", raising=False)

    seen_systemd: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kw: Any) -> SimpleNamespace:
        seen_systemd["cmd"] = cmd
        seen_systemd["env"] = kw["env"]
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    _cli.spawn(
        root,
        extra_env=(
            "MY_STORE_ROOT",
            "UNSET_STORE_ROOT",
            "BAD=KEY",
            "",
            "BAD\x00KEY",
        ),
    )

    assert "--setenv=XDG_DATA_HOME" in seen_systemd["cmd"]
    assert "--setenv=MY_STORE_ROOT" in seen_systemd["cmd"]
    assert "--setenv=UNRELATED_SECRET" not in seen_systemd["cmd"]
    assert seen_systemd["env"]["XDG_DATA_HOME"] == str(tmp_path / "custom-data")
    assert seen_systemd["env"]["MY_STORE_ROOT"] == str(tmp_path / "custom-store")
    assert "UNRELATED_SECRET" not in seen_systemd["env"]
    assert "UNSET_STORE_ROOT" not in seen_systemd["env"]
    assert "BAD=KEY" not in seen_systemd["env"]

    # Fallback detached Popen receives the same forwarded env.
    seen_popen: dict[str, Any] = {}

    def fail_run(*_a: Any, **_kw: Any) -> Any:
        raise FileNotFoundError("no systemd-run")

    def fake_popen(cmd: list[str], **kw: Any) -> SimpleNamespace:
        seen_popen["cmd"] = cmd
        seen_popen["env"] = kw["env"]
        return SimpleNamespace(pid=12345)

    monkeypatch.setattr(subprocess, "run", fail_run)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    _cli.spawn(root, extra_env=("MY_STORE_ROOT",))

    assert seen_popen["env"]["XDG_DATA_HOME"] == str(tmp_path / "custom-data")
    assert seen_popen["env"]["MY_STORE_ROOT"] == str(tmp_path / "custom-store")
    assert "UNRELATED_SECRET" not in seen_popen["env"]


def test_spawn_forwards_launch_hook_env_vars_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "sess" / "light"
    root.mkdir(parents=True)
    primary = "/usr/local/bin/hook --primary"
    fallback = "/usr/local/bin/hook --fallback"
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", primary)
    monkeypatch.setenv("AGENT_LAUNCH_HOOK", fallback)

    seen_systemd: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kw: Any) -> SimpleNamespace:
        seen_systemd["cmd"] = cmd
        seen_systemd["env"] = kw["env"]
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    _cli.spawn(root)

    assert "--setenv=AGENTKIT_LAUNCH_HOOK" in seen_systemd["cmd"]
    assert "--setenv=AGENT_LAUNCH_HOOK" in seen_systemd["cmd"]
    assert seen_systemd["env"]["AGENTKIT_LAUNCH_HOOK"] == primary
    assert seen_systemd["env"]["AGENT_LAUNCH_HOOK"] == fallback

    seen_popen: dict[str, Any] = {}

    def fail_run(*_a: Any, **_kw: Any) -> Any:
        raise FileNotFoundError("no systemd-run")

    def fake_popen(cmd: list[str], **kw: Any) -> SimpleNamespace:
        seen_popen["cmd"] = cmd
        seen_popen["env"] = kw["env"]
        return SimpleNamespace(pid=12345)

    monkeypatch.setattr(subprocess, "run", fail_run)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    _cli.spawn(root)

    assert seen_popen["env"]["AGENTKIT_LAUNCH_HOOK"] == primary
    assert seen_popen["env"]["AGENT_LAUNCH_HOOK"] == fallback

    # When absent from caller env, neither path emits or injects them.
    monkeypatch.delenv("AGENTKIT_LAUNCH_HOOK", raising=False)
    monkeypatch.delenv("AGENT_LAUNCH_HOOK", raising=False)
    seen_systemd.clear()
    seen_popen.clear()

    monkeypatch.setattr(subprocess, "run", fake_run)
    _cli.spawn(root)
    assert "--setenv=AGENTKIT_LAUNCH_HOOK" not in seen_systemd["cmd"]
    assert "--setenv=AGENT_LAUNCH_HOOK" not in seen_systemd["cmd"]
    assert "AGENTKIT_LAUNCH_HOOK" not in seen_systemd["env"]
    assert "AGENT_LAUNCH_HOOK" not in seen_systemd["env"]

    monkeypatch.setattr(subprocess, "run", fail_run)
    _cli.spawn(root)
    assert "AGENTKIT_LAUNCH_HOOK" not in seen_popen["env"]
    assert "AGENT_LAUNCH_HOOK" not in seen_popen["env"]


def test_hook_and_sweep_forward_configured_forward_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_home = tmp_path / "cfg"
    state_home = tmp_path / "state"
    (cfg_home / "agentkit-helper").mkdir(parents=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_home))
    monkeypatch.setenv("XDG_STATE_HOME", str(state_home))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("MY_STORE_ROOT", str(tmp_path / "store"))
    monkeypatch.delenv("AGENTKIT_AUTOMATED", raising=False)

    (cfg_home / "agentkit-helper" / "config.toml").write_text(
        'forward_env = ["MY_STORE_ROOT", "BAD=NAME", "", 123]\n\n'
        "[helper.light]\n"
        'workspace = "empty"\n'
        'launch = { model = "m" }\n'
        'launches = ["interactive-cli"]\n'
        'when = [{ events = ["Stop"] }]\n\n'
        "[plugin.p]\n"
        'entry = "demo.plug"\n'
        'helper = "light"\n',
        encoding="utf-8",
    )

    seen_envs: list[dict[str, str]] = []

    def fake_run(cmd: list[str], **kw: Any) -> SimpleNamespace:
        seen_envs.append(dict(kw["env"]))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    ev = json.dumps(
        {"session_id": "sess-fwd", "event": "Stop", "launch": "interactive-cli"}
    )
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(read=lambda: ev))
    assert _cli.entrypoint(["hook"]) == 0
    assert len(seen_envs) == 1
    assert seen_envs[0]["XDG_DATA_HOME"] == str(tmp_path / "data")
    assert seen_envs[0]["MY_STORE_ROOT"] == str(tmp_path / "store")

    # Sweep also forwards configured forward_env.
    assert _cli.entrypoint(["sweep"]) == 0
    assert len(seen_envs) == 2
    assert seen_envs[1]["XDG_DATA_HOME"] == str(tmp_path / "data")
    assert seen_envs[1]["MY_STORE_ROOT"] == str(tmp_path / "store")


def test_run_does_not_post_sweep_or_leak_forward_env_to_other_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_home = tmp_path / "cfg"
    state_home = tmp_path / "state"
    (cfg_home / "agentkit-helper").mkdir(parents=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_home))
    monkeypatch.setenv("XDG_STATE_HOME", str(state_home))
    monkeypatch.setenv("MY_STORE_ROOT", "/session-a-store")

    (cfg_home / "agentkit-helper" / "config.toml").write_text(
        'forward_env = ["MY_STORE_ROOT"]\n\n'
        "[helper.light]\n"
        'workspace = "empty"\n'
        'launch = { model = "m" }\n'
        'launches = ["interactive-cli"]\n'
        'when = [{ events = ["Stop"] }]\n',
        encoding="utf-8",
    )

    state_root = state_home / "agentkit-helper"
    root_a = state_root / b"sess-a".hex() / "light"
    root_b = state_root / b"sess-b".hex() / "light"
    (root_a / "queue").mkdir(parents=True)
    (root_b / "queue").mkdir(parents=True)
    (root_b / "queue" / "1.1.bbbbbbbb.json").write_text(
        json.dumps(
            {"session_id": "sess-b", "event": "Stop", "launch": "interactive-cli"}
        ),
        encoding="utf-8",
    )

    spawned: list[tuple[Path, dict[str, str]]] = []

    def fake_run(cmd: list[str], **kw: Any) -> SimpleNamespace:
        spawned.append((Path(cmd[-1]), dict(kw["env"])))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    # `agentkit helper run` only drains root_a and never sweeps or leaks env to root_b.
    assert _cli.entrypoint(["run", str(root_a)]) == 0
    assert spawned == []

    # Legacy post-run sweep keyword parameters are removed.
    sweep_fn: Any = _cli.sweep
    with pytest.raises(TypeError):
        sweep_fn(state_root, skip=root_a)
    with pytest.raises(TypeError):
        sweep_fn(state_root, prune=False)

    # Explicit `agentkit helper sweep` spawns root_b under the sweeper's own environment.
    monkeypatch.setenv("MY_STORE_ROOT", "/sweeper-store")
    assert _cli.entrypoint(["sweep"]) == 0
    assert len(spawned) == 1
    assert spawned[0][0] == root_b
    assert spawned[0][1]["MY_STORE_ROOT"] == "/sweeper-store"


def test_batch_and_open_session_propagate_xdg_data_home_and_forward_env_to_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data-a"))
    monkeypatch.setenv("MY_STORE_ROOT", str(tmp_path / "store-a"))
    monkeypatch.setenv("UNSAFE_TEMPLATE", "${EXPAND_ME}")
    monkeypatch.setenv("UNLISTED_VAR", "skip-me")

    mcp_envs: list[dict[str, dict[str, str]]] = []
    resumed_ids: list[str | None] = []

    class FakeHostWorkspace:
        def __init__(self, cwd: Path, writable: bool) -> None:
            self.cwd = cwd
            self.writable = writable

    class FakeMcpServer:
        def __init__(self, command: list[str], env: dict[str, str]) -> None:
            self.command = command
            self.env = dict(env)

    class FakeAllowlistTools:
        def __init__(self, servers: dict[str, Any], tools: Any, readonly: bool) -> None:
            self.servers = servers
            self.tools = tools
            self.readonly = readonly

    class FakeLaunchConfig:
        def __init__(self, **kw: Any) -> None:
            self.kw = kw

    class FakeSession:
        def __init__(
            self, lc: Any, w: Any, allow: Any, *, resume_id: Any = None, **_kw: Any
        ) -> None:
            mcp_envs.append({k: dict(v.env) for k, v in allow.servers.items()})
            resumed_ids.append(resume_id)
            self.session_id = resume_id or f"sid-{len(resumed_ids)}"

        def turn(self, _prompt: str) -> SimpleNamespace:
            usage = SimpleNamespace(context_tokens=10, cache_read_tokens=0)
            return SimpleNamespace(
                record=SimpleNamespace(status="ok", reply="ok", usage=usage)
            )

    fake_aa: Any = types.ModuleType("agentkit.agent")
    fake_aa.HostWorkspace = FakeHostWorkspace
    fake_aa.McpServer = FakeMcpServer
    fake_aa.AllowlistTools = FakeAllowlistTools
    fake_aa.LaunchConfig = FakeLaunchConfig
    fake_aa.Session = FakeSession
    monkeypatch.setattr("agentkit.agent", fake_aa, raising=False)

    mod = ModuleType("fake_fwd_plug")
    mod.PLUGIN = Plugin(  # type: ignore[attr-defined]
        lambda ctx: "pre", lambda ctx: "go", lambda ctx, rec: ()
    )
    monkeypatch.setitem(sys.modules, "fake_fwd_plug", mod)

    conf: dict[str, Any] = {
        "forward_env": ["MY_STORE_ROOT", "UNSAFE_TEMPLATE"],
        "helper": {
            "light": {
                "workspace": "empty",
                "launch": {"model": "m"},
                "launches": ["interactive-cli"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "mcp": {
            "tracker": {"command": ["my-tracker", "mcp"]},
            "pinned": {
                "command": ["my-tracker", "mcp"],
                "env": {
                    "XDG_DATA_HOME": "/explicit/data",
                    "MY_STORE_ROOT": "/explicit/store",
                },
            },
        },
        "plugin": {"p": {"entry": "fake_fwd_plug", "helper": "light"}},
    }

    root = tmp_path / "state" / "agentkit-helper" / b"s1".hex() / "light"
    (root / "queue").mkdir(parents=True)
    (root / "queue" / "1.1.aaaa.json").write_text(
        json.dumps({"session_id": "s1", "event": "Stop", "launch": "interactive-cli"}),
        encoding="utf-8",
    )
    assert _cli.batch(root, conf) is True

    first = mcp_envs[0]
    assert first["tracker"]["XDG_DATA_HOME"] == str(tmp_path / "data-a")
    assert first["tracker"]["MY_STORE_ROOT"] == str(tmp_path / "store-a")
    assert "UNSAFE_TEMPLATE" not in first["tracker"]
    assert "UNLISTED_VAR" not in first["tracker"]
    assert first["pinned"]["XDG_DATA_HOME"] == "/explicit/data"
    assert first["pinned"]["MY_STORE_ROOT"] == "/explicit/store"
    assert resumed_ids == [None]

    # Changing MY_STORE_ROOT rotates stateful talk instead of reusing stale MCP env.
    monkeypatch.setenv("MY_STORE_ROOT", str(tmp_path / "store-b"))
    (root / "queue" / "2.1.bbbb.json").write_text(
        json.dumps({"session_id": "s1", "event": "Stop", "launch": "interactive-cli"}),
        encoding="utf-8",
    )
    assert _cli.batch(root, conf) is True
    assert mcp_envs[1]["tracker"]["MY_STORE_ROOT"] == str(tmp_path / "store-b")
    assert resumed_ids == [None, None]
    assert os.environ["MY_STORE_ROOT"] == str(tmp_path / "store-b")
