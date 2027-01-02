from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import pytest
from fakes import hook_prelude, kill_pid, wait_dead

from agentkit.agent import (
    FULL_TOOLS,
    AllowlistTools,
    HostWorkspace,
    LaunchConfig,
    McpServer,
    Session,
    _builtin,
    _host,
    _proc,
    run,
)

_SINGLE_GEMINI_HOOK = (
    hook_prelude("MOCK_HOOK_ROOT", "root", "shutil, ")
    + """if cmd == "prepare":
    provider = req["provider"]
    cfg_sub = {"claude": ".claude", "codex": ".codex", "agy": ".gemini"}[provider]
    by_native_file = root / "by_native.json"
    by_native = json.loads(by_native_file.read_text("utf-8")) if by_native_file.exists() else {}
    resume_id = req.get("resume_id")
    if resume_id and resume_id in by_native:
        cdir = Path(by_native[resume_id])
    else:
        cdir = root / "containers" / req["session_id"] / cfg_sub
        cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "cred.txt").write_text(f"token-for-{req['session_id']}", encoding="utf-8")
    target_home = req.get("target_home") or os.environ["MOCK_HOST_HOME"]
    rw = os.environ.get("MOCK_MOUNT_RW", "1") == "1"
    mounts = [{"src": str(cdir), "dst": str(Path(target_home) / cfg_sub), "rw": rw}]
    if os.environ.get("MOCK_EXTRA_MOUNT") == "1":
        extra = root / "extra"
        extra.mkdir(parents=True, exist_ok=True)
        mounts.append({"src": str(extra), "dst": str(extra), "rw": False})
    env = {
        "AGY_CLI_FORCE_FILE_TOKEN_STORAGE": "1",
        "DBUS_SESSION_BUS_ADDRESS": "",
    }
    meta = root / "leases" / f"lease-{req['session_id']}.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps({"cdir": str(cdir), "ephemeral": req["ephemeral"]}), encoding="utf-8")
    sys.stdout.write(json.dumps({
        "v": 1,
        "lease_id": f"lease-{req['session_id']}",
        "lease_epoch": 1,
        "host_config_dir": str(cdir),
        "mounts": mounts,
        "env": env,
        "extra_args": [],
    }))
elif cmd == "release":
    meta = root / "leases" / f"{req['lease_id']}.json"
    if meta.exists():
        info = json.loads(meta.read_text("utf-8"))
        cdir = Path(info["cdir"])
        if req.get("native_session_id") and not info["ephemeral"]:
            by_native_file = root / "by_native.json"
            by_native = json.loads(by_native_file.read_text("utf-8")) if by_native_file.exists() else {}
            by_native[req["native_session_id"]] = str(cdir)
            by_native_file.write_text(json.dumps(by_native), encoding="utf-8")
        if info["ephemeral"] and cdir.parent.exists():
            shutil.rmtree(cdir.parent)
    sys.stdout.write(json.dumps({"ok": True}))
"""
)

_OVERLAY_AGY_CLI = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

prompt = sys.stdin.read().strip()
home = Path(os.environ["HOME"])
cfg_dir = home / ".gemini"
state_file = cfg_dir / "antigravity-cli" / "history.json"
prior = json.loads(state_file.read_text("utf-8")) if state_file.exists() else []
if "--resume" in sys.argv:
    conv_id = sys.argv[sys.argv.index("--resume") + 1]
else:
    conv_id = f"agy-conv-{len(prior) + 1}"
updated = [*prior, prompt]
if (cfg_dir / "antigravity-cli").exists():
    state_file.write_text(json.dumps(updated), encoding="utf-8")
info = {
    "home": str(home),
    "prior": prior,
    "history": updated,
    "dbus": os.environ.get("DBUS_SESSION_BUS_ADDRESS"),
    "agy_file_tok": os.environ.get("AGY_CLI_FORCE_FILE_TOKEN_STORAGE"),
    "agy_cli_target": (
        os.readlink(cfg_dir / "antigravity-cli")
        if (cfg_dir / "antigravity-cli").is_symlink()
        else None
    ),
    "fake_bwrap": os.environ.get("FAKE_BWRAP_USED"),
}
mcp_path = cfg_dir / "config" / "mcp_config.json"
if mcp_path.is_file():
    info["mcp_cfg"] = json.loads(mcp_path.read_text("utf-8"))
print(json.dumps({"event": "result", "result": {"conversation_id": conv_id, "status": "SUCCESS", "response": json.dumps(info)}}))
"""

_FAKE_USABLE_BWRAP = """#!/usr/bin/env python3
import os, sys

argv = sys.argv[1:]
if "--dev-bind" in argv:
    sys.exit(0)
sep = argv.index("--")
args_idx = argv.index("--args")
fd = int(argv[args_idx + 1])
raw = os.read(fd, 1024 * 1024).decode("utf-8", "surrogateescape").split("\\0")
env = dict(os.environ)
env["FAKE_BWRAP_USED"] = "1"
i = 0
while i < len(raw):
    if raw[i] == "--setenv" and i + 2 < len(raw):
        env[raw[i + 1]] = raw[i + 2]
        i += 3
    elif raw[i] == "--unsetenv" and i + 1 < len(raw):
        env.pop(raw[i + 1], None)
        i += 2
    else:
        i += 1
cmd = argv[sep + 1 :]
os.execvpe(cmd[0], cmd, env)
"""


def _configure_bwrap_mode(
    mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> Path | None:
    if mode == "missing":
        orig_which = shutil.which
        monkeypatch.setattr(
            shutil,
            "which",
            lambda cmd, *args, **kwargs: (
                None if cmd == "bwrap" else orig_which(cmd, *args, **kwargs)
            ),
        )
        return None
    fake_bin = tmp_path / "blocked-bwrap-bin"
    invocations = tmp_path / "bwrap-invocations.log"
    write_exe(
        fake_bin / "bwrap",
        "#!/bin/sh\n"
        f'printf "%s\\n" "$*" >> "{invocations}"\n'
        "echo 'bwrap: No permissions to create new namespace, likely because the kernel does not allow non-privileged user namespaces.' >&2\n"
        "exit 1\n",
    )
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    return invocations


@pytest.mark.parametrize("bwrap_mode", ["missing", "userns_blocked"])
def test_agy_allowlist_single_gemini_mount_runs_without_usable_bwrap(
    bwrap_mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    fake_home = tmp_path / "home"
    (fake_home / ".gemini").mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    hook_root = tmp_path / "hook-state"
    hook = write_exe(tmp_path / "hook.py", _SINGLE_GEMINI_HOOK)
    cli = write_exe(tmp_path / "bin" / "agy", _OVERLAY_AGY_CLI)
    _configure_bwrap_mode(bwrap_mode, tmp_path, monkeypatch, write_exe)

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_ROOT", str(hook_root))
    monkeypatch.setenv("MOCK_HOST_HOME", str(fake_home))

    tools = AllowlistTools(
        mcp_servers={"demo": McpServer(["echo", "ok"])},
        allowed_mcp_tools=["demo/ping"],
    )
    cfg = LaunchConfig(runner="agy", model="m", binary_path=cli)
    sess = Session(cfg, HostWorkspace(work), tools=tools, ledger_path=None)
    rec = sess.turn("turn-one").record
    assert rec.ok, rec.error_message
    data = json.loads(rec.reply or "")
    assert data["home"] != str(fake_home)
    assert data["agy_file_tok"] == "1"
    assert data["dbus"] == ""
    assert data["prior"] == []
    assert data["history"] == ["turn-one"]
    assert data["mcp_cfg"]["mcpServers"]["demo"]["env"]["HOME"] == str(fake_home)
    assert not (fake_home / ".gemini" / "antigravity-cli").exists()

    resumed = Session(
        cfg,
        HostWorkspace(work),
        tools=tools,
        resume_id=sess.session_id,
        ledger_path=None,
    )
    rec2 = resumed.turn("turn-two").record
    assert rec2.ok, rec2.error_message
    data2 = json.loads(rec2.reply or "")
    assert data2["home"] == data["home"]
    assert data2["agy_cli_target"] == data["agy_cli_target"]
    assert data2["prior"] == ["turn-one"]
    assert data2["history"] == ["turn-one", "turn-two"]
    assert not Path(data2["home"]).exists()
    assert not (fake_home / ".gemini" / "antigravity-cli").exists()


def test_agy_allowlist_single_gemini_mount_prefers_usable_bwrap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    fake_home = tmp_path / "home"
    (fake_home / ".gemini").mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    hook_root = tmp_path / "hook-state"
    hook = write_exe(tmp_path / "hook.py", _SINGLE_GEMINI_HOOK)
    cli = write_exe(tmp_path / "bin" / "agy", _OVERLAY_AGY_CLI)
    fake_bin = tmp_path / "usable-bwrap-bin"
    write_exe(fake_bin / "bwrap", _FAKE_USABLE_BWRAP)

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_ROOT", str(hook_root))
    monkeypatch.setenv("MOCK_HOST_HOME", str(fake_home))

    tools = AllowlistTools(
        mcp_servers={"demo": McpServer(["echo", "ok"])},
        allowed_mcp_tools=["demo/ping"],
    )
    cfg = LaunchConfig(runner="agy", model="m", binary_path=cli)
    rec = run(
        "check",
        config=cfg,
        workspace=HostWorkspace(work),
        tools=tools,
        ledger_path=None,
    ).record
    assert rec.ok, rec.error_message
    data = json.loads(rec.reply or "")
    assert data["fake_bwrap"] == "1"
    assert data["agy_cli_target"] == str(fake_home / ".gemini" / "antigravity-cli")


@pytest.mark.parametrize("bwrap_mode", ["missing", "userns_blocked"])
@pytest.mark.parametrize(
    ("runner", "use_allowlist", "extra_mount", "rw"),
    [
        ("claude", False, False, True),
        ("agy", False, False, True),
        ("agy", True, True, True),
        ("agy", True, False, False),
    ],
)
def test_non_fallback_host_mounts_preserve_bwrap_requirement_and_error_kind(
    bwrap_mode: str,
    runner: Literal["claude", "agy"],
    use_allowlist: bool,
    extra_mount: bool,
    rw: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    hook_root = tmp_path / "hook-state"
    hook = write_exe(tmp_path / "hook.py", _SINGLE_GEMINI_HOOK)
    cli = write_exe(tmp_path / "bin" / runner, _OVERLAY_AGY_CLI)
    invocations = _configure_bwrap_mode(bwrap_mode, tmp_path, monkeypatch, write_exe)

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_ROOT", str(hook_root))
    monkeypatch.setenv("MOCK_HOST_HOME", str(fake_home))
    monkeypatch.setenv("MOCK_EXTRA_MOUNT", "1" if extra_mount else "0")
    monkeypatch.setenv("MOCK_MOUNT_RW", "1" if rw else "0")

    cfg = LaunchConfig(runner=runner, model="m", binary_path=cli)
    tools = AllowlistTools() if use_allowlist else FULL_TOOLS
    rec = run(
        "hi", config=cfg, workspace=HostWorkspace(work), tools=tools, ledger_path=None
    ).record
    if bwrap_mode == "missing":
        assert rec.error_kind == "setup_failed"
        assert "bwrap not found" in rec.error_message
    else:
        assert rec.error_kind == "sandbox_failed"
        assert "namespace" in rec.error_message
        assert invocations is not None
        lines = invocations.read_text("utf-8").splitlines()
        assert len(lines) == 1
        assert "--args" in lines[0]


def test_windows_rejects_host_mounts_before_creating_hook_cli_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    hook_root = tmp_path / "hook-state"
    hook = write_exe(tmp_path / "hook.py", _SINGLE_GEMINI_HOOK)
    cli = write_exe(tmp_path / "bin" / "agy", _OVERLAY_AGY_CLI)

    monkeypatch.setattr(_host, "IS_WINDOWS", True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_ROOT", str(hook_root))
    monkeypatch.setenv("MOCK_HOST_HOME", str(fake_home))

    cfg = LaunchConfig(runner="agy", model="m", binary_path=cli)
    sess = Session(cfg, HostWorkspace(work), tools=AllowlistTools(), ledger_path=None)
    rec = sess.turn("hi").record
    assert rec.error_kind == "setup_failed"
    assert "Windows" in rec.error_message
    assert list((hook_root / "containers").rglob("antigravity-cli")) == []


def test_bwrap_usable_timeout_and_exec_error_fall_back_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    monkeypatch.setattr(_builtin, "_BWRAP_PROBE_TIMEOUT_S", 0.8)
    monkeypatch.setattr(_proc, "KILL_GRACE_SECONDS", 0.2)

    pid_file = tmp_path / "probe-gc.pid"
    hanging_bwrap = write_exe(
        tmp_path / "hanging-bwrap",
        "#!/usr/bin/env python3\n"
        "import os, signal, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"pid_file = Path({str(pid_file)!r})\n"
        "child_code = (\n"
        "    'import os, signal, time; '\n"
        "    'signal.signal(signal.SIGTERM, signal.SIG_IGN); '\n"
        '    f\'open({str(pid_file)!r}, "w", encoding="utf-8").write(str(os.getpid())); \'\n'
        "    'time.sleep(30)'\n"
        ")\n"
        "subprocess.Popen([sys.executable, '-c', child_code])\n"
        "deadline = time.monotonic() + 2.0\n"
        "while not pid_file.exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.01)\n"
        "time.sleep(30)\n",
    )
    gc_pid: int | None = None
    try:
        assert not _builtin.bwrap_usable(str(hanging_bwrap), dict(os.environ))
        assert pid_file.exists()
        gc_pid = int(pid_file.read_text("utf-8").strip())
        assert wait_dead(gc_pid), f"bwrap probe grandchild {gc_pid} survived timeout"
    finally:
        kill_pid(gc_pid)

    broken_bwrap = write_exe(
        tmp_path / "broken-bwrap",
        "#!/nonexistent-agentkit-interpreter\n",
    )
    assert not _builtin.bwrap_usable(str(broken_bwrap), dict(os.environ))
