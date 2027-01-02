from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fakes import hook_prelude

from agentkit.agent import (
    AllowlistTools,
    HostWorkspace,
    LaunchConfig,
    McpServer,
    Session,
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

_ = sys.stdin.read()
home = Path(os.environ["HOME"])
cfg_dir = home / ".gemini"
info = {
    "home": str(home),
    "cred": (cfg_dir / "cred.txt").read_text("utf-8") if (cfg_dir / "cred.txt").exists() else None,
    "gitconfig": (home / ".gitconfig").read_text("utf-8") if (home / ".gitconfig").exists() else None,
    "keep_note": (home / "keepdir" / "note.txt").read_text("utf-8") if (home / "keepdir" / "note.txt").exists() else None,
    "dbus": os.environ.get("DBUS_SESSION_BUS_ADDRESS"),
    "agy_file_tok": os.environ.get("AGY_CLI_FORCE_FILE_TOKEN_STORAGE"),
}
if (cfg_dir / "antigravity-cli").exists():
    (cfg_dir / "antigravity-cli" / "written.txt").write_text("inside-container", encoding="utf-8")
    info["agy_cli_link"] = os.readlink(cfg_dir / "antigravity-cli") if (cfg_dir / "antigravity-cli").is_symlink() else None
mcp_path = cfg_dir / "config" / "mcp_config.json"
if mcp_path.is_file():
    info["mcp_cfg"] = json.loads(mcp_path.read_text("utf-8"))
print(json.dumps({"event": "result", "result": {"conversation_id": "agy-s1", "status": "SUCCESS", "response": json.dumps(info)}}))
"""


def _configure_bwrap_mode(
    mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    if mode == "missing":
        orig_which = shutil.which
        monkeypatch.setattr(
            shutil,
            "which",
            lambda cmd, *args, **kwargs: (
                None if cmd == "bwrap" else orig_which(cmd, *args, **kwargs)
            ),
        )
        return
    fake_bin = tmp_path / "blocked-bwrap-bin"
    write_exe(
        fake_bin / "bwrap",
        "#!/bin/sh\n"
        "echo 'bwrap: No permissions to create new namespace, likely because the kernel does not allow non-privileged user namespaces.' >&2\n"
        "exit 1\n",
    )
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")


@pytest.mark.parametrize("bwrap_mode", ["missing", "userns_blocked"])
def test_agy_allowlist_single_gemini_mount_runs_without_bwrap(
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
    rec = sess.turn("check").record
    assert rec.ok, rec.error_message
    data = json.loads(rec.reply or "")
    assert data["home"] != str(fake_home)
    assert data["agy_file_tok"] == "1"
    assert data["dbus"] == ""
    assert data["mcp_cfg"]["mcpServers"]["demo"]["env"]["HOME"] == str(fake_home)
    assert not (fake_home / ".gemini" / "antigravity-cli").exists()
    written = list((hook_root / "containers").rglob("antigravity-cli/written.txt"))
    assert len(written) == 1
    assert written[0].read_text("utf-8") == "inside-container"

    resumed = Session(
        cfg,
        HostWorkspace(work),
        tools=tools,
        resume_id=sess.session_id,
        ledger_path=None,
    )
    rec2 = resumed.turn("continue").record
    assert rec2.ok, rec2.error_message
    data2 = json.loads(rec2.reply or "")
    assert data2["home"] == data["home"]
    assert not Path(data2["home"]).exists()
    assert not (fake_home / ".gemini" / "antigravity-cli").exists()


@pytest.mark.parametrize("bwrap_mode", ["missing", "userns_blocked"])
def test_agy_full_tools_single_gemini_mount_falls_back_without_usable_bwrap(
    bwrap_mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
    fake_memrun: Callable[..., Path],
) -> None:
    fake_home = tmp_path / "home"
    (fake_home / ".gemini").mkdir(parents=True)
    (fake_home / ".gemini" / "cred.txt").write_text("host-secret", encoding="utf-8")
    (fake_home / ".gitconfig").write_text("[user]\nname=test\n", encoding="utf-8")
    (fake_home / "keepdir").mkdir()
    (fake_home / "keepdir" / "note.txt").write_text("keep-me", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    hook_root = tmp_path / "hook-state"
    hook = write_exe(tmp_path / "hook.py", _SINGLE_GEMINI_HOOK)
    cli = write_exe(tmp_path / "bin" / "agy", _OVERLAY_AGY_CLI)
    mem_bin = tmp_path / "membin"
    fake_memrun(mem_bin / "memrun", default_peak_bytes=16 * 1024 * 1024)
    mem_record = tmp_path / "memrun.json"

    _configure_bwrap_mode(bwrap_mode, tmp_path, monkeypatch, write_exe)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus")
    monkeypatch.setenv("PATH", f"{mem_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("FAKE_MEMRUN_LOG", str(mem_record))
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_ROOT", str(hook_root))
    monkeypatch.setenv("MOCK_HOST_HOME", str(fake_home))

    cfg = LaunchConfig(runner="agy", model="m", binary_path=cli)
    ws = HostWorkspace(work, memory_limit_mb=64)
    rec = run("hello", config=cfg, workspace=ws, ledger_path=None).record
    assert rec.ok, rec.error_message
    data = json.loads(rec.reply or "")
    assert data["home"] != str(fake_home)
    assert data["cred"].startswith("token-for-")
    assert data["gitconfig"] == "[user]\nname=test\n"
    assert data["keep_note"] == "keep-me"
    assert data["dbus"] == ""
    assert data["agy_file_tok"] == "1"
    assert not Path(data["home"]).exists()
    assert (fake_home / ".gemini" / "cred.txt").read_text("utf-8") == "host-secret"
    assert (fake_home / "keepdir" / "note.txt").read_text("utf-8") == "keep-me"
    assert list((hook_root / "containers").iterdir()) == []
    mem_info: dict[str, Any] = json.loads(mem_record.read_text("utf-8"))
    assert mem_info["memrun_dbus"] == "unix:path=/run/user/1000/bus"


@pytest.mark.parametrize("bwrap_mode", ["missing", "userns_blocked"])
@pytest.mark.parametrize(
    ("runner", "extra_mount", "rw"),
    [
        ("claude", False, True),
        ("agy", True, True),
        ("agy", False, False),
    ],
)
def test_non_overlay_host_mounts_fail_loud_without_usable_bwrap(
    bwrap_mode: str,
    runner: Any,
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
    _configure_bwrap_mode(bwrap_mode, tmp_path, monkeypatch, write_exe)

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_ROOT", str(hook_root))
    monkeypatch.setenv("MOCK_HOST_HOME", str(fake_home))
    monkeypatch.setenv("MOCK_EXTRA_MOUNT", "1" if extra_mount else "0")
    monkeypatch.setenv("MOCK_MOUNT_RW", "1" if rw else "0")

    cfg = LaunchConfig(runner=runner, model="m", binary_path=cli)
    rec = run("hi", config=cfg, workspace=HostWorkspace(work), ledger_path=None).record
    assert rec.error_kind == "setup_failed"
    if bwrap_mode == "missing":
        assert "bwrap not found" in rec.error_message
    else:
        assert "namespace" in rec.error_message
