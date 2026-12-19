from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import (
    AllowlistTools,
    HostWorkspace,
    LaunchConfig,
    McpServer,
    SandboxWorkspace,
    Session,
    run,
)

_CONTAINER_HOOK = """#!/usr/bin/env python3
import json, os, shutil, sys
from pathlib import Path

cmd = sys.argv[1]
req = json.loads(sys.stdin.read())
root = Path(os.environ["MOCK_HOOK_ROOT"])
root.mkdir(parents=True, exist_ok=True)
log_path = root / "events.jsonl"
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({"cmd": cmd, "req": req}) + "\\n")

if cmd == "prepare":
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
        legacy_dir = Path(os.environ["MOCK_HOST_HOME"]) / cfg_sub
        if resume_id and (legacy_dir / f"{resume_id}.transcript").exists():
            shutil.copy2(legacy_dir / f"{resume_id}.transcript", cdir / f"{resume_id}.transcript")
    (cdir / "cred.txt").write_text(f"token-for-{req['session_id']}", encoding="utf-8")
    tmpl = root / "templates" / "shared.txt"
    tmpl.parent.mkdir(parents=True, exist_ok=True)
    tmpl.write_text("from-ro-template", encoding="utf-8")
    link = cdir / "shared.txt"
    if not link.exists() and not link.is_symlink():
        os.symlink(tmpl, link)
    target_home = req.get("target_home") or os.environ["MOCK_HOST_HOME"]
    mounts = [
        {"src": str(cdir), "dst": str(Path(target_home) / cfg_sub), "rw": True},
        {"src": str(tmpl), "dst": str(tmpl), "rw": False},
    ]
    env = {"HOOK_CONTAINER": str(cdir)}
    if provider == "agy":
        env["AGY_CLI_FORCE_FILE_TOKEN_STORAGE"] = "1"
        env["DBUS_SESSION_BUS_ADDRESS"] = ""
    elif provider == "claude":
        env["CLAUDE_CONFIG_DIR"] = str(Path(target_home) / ".claude")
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

_BWRAP_CLI = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

runner = sys.argv[0].rsplit("/", 1)[-1]
_ = sys.stdin.read()
home = Path(os.environ["HOME"])
cfg_sub = {"claude": ".claude", "codex": ".codex", "agy": ".gemini"}[runner]
cfg_dir = home / cfg_sub
info = {
    "home": str(home),
    "cred": (cfg_dir / "cred.txt").read_text("utf-8") if (cfg_dir / "cred.txt").exists() else None,
    "shared": (cfg_dir / "shared.txt").read_text("utf-8") if (cfg_dir / "shared.txt").exists() else None,
    "dbus": os.environ.get("DBUS_SESSION_BUS_ADDRESS"),
    "claude_cfg_dir": os.environ.get("CLAUDE_CONFIG_DIR"),
    "agy_file_tok": os.environ.get("AGY_CLI_FORCE_FILE_TOKEN_STORAGE"),
}
if runner == "agy" and (cfg_dir / "antigravity-cli").exists():
    marker = cfg_dir / "antigravity-cli" / "written.txt"
    marker.write_text("inside-agy-container", encoding="utf-8")
    info["agy_cli_link"] = os.readlink(cfg_dir / "antigravity-cli") if (cfg_dir / "antigravity-cli").is_symlink() else None
    info["agy_container_cred"] = (cfg_dir / "antigravity-cli").parent.name
if "--resume" in sys.argv:
    rid = sys.argv[sys.argv.index("--resume") + 1]
    tfile = cfg_dir / f"{rid}.transcript"
    info["legacy"] = tfile.read_text("utf-8") if tfile.exists() else None
    tfile.write_text("updated-in-container", encoding="utf-8")
if runner == "claude":
    (cfg_dir / "turn.txt").write_text("wrote-in-bwrap", encoding="utf-8")
    print(json.dumps({
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": json.dumps(info),
        "session_id": "claude-s1",
        "num_turns": 1,
    }))
elif runner == "agy":
    if "--output-format" in sys.argv and sys.argv[sys.argv.index("--output-format") + 1] == "json":
        print(json.dumps({"conversation_id": "agy-s1", "status": "SUCCESS", "response": json.dumps(info)}))
    else:
        print(json.dumps({"event": "result", "result": {"conversation_id": "agy-s1", "status": "SUCCESS", "response": json.dumps(info)}}))
"""


@pytest.mark.usefixtures("require_bwrap")
def test_host_bwrap_inside_memrun_and_ephemeral_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
    fake_memrun: Callable[..., Path],
) -> None:
    fake_home = tmp_path / "home"
    (fake_home / ".gemini").mkdir(parents=True)
    (fake_home / ".gemini" / "cred.txt").write_text("host-secret", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    hook_root = tmp_path / "hook-state"
    hook = write_exe(tmp_path / "hook.py", _CONTAINER_HOOK)
    cli = write_exe(tmp_path / "bin" / "agy", _BWRAP_CLI)
    mem_bin = tmp_path / "membin"
    fake_memrun(mem_bin / "memrun", default_peak_bytes=16 * 1024 * 1024)
    mem_record = tmp_path / "memrun.json"

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus")
    monkeypatch.setenv("PATH", f"{mem_bin}:{os.environ.get('PATH', '')}")
    monkeypatch.setenv("FAKE_MEMRUN_LOG", str(mem_record))
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_ROOT", str(hook_root))
    monkeypatch.setenv("MOCK_HOST_HOME", str(fake_home))

    cfg = LaunchConfig(runner="agy", model="m", binary_path=cli)
    ws = HostWorkspace(work, memory_limit_mb=64)
    rec = run("hello", config=cfg, workspace=ws, ledger_path=None).record
    assert rec.ok, rec.error_message
    data = json.loads(rec.reply or "")
    assert data["cred"].startswith("token-for-")
    assert data["shared"] == "from-ro-template"
    assert data["dbus"] == ""
    assert data["agy_file_tok"] == "1"

    mem_info: dict[str, Any] = json.loads(mem_record.read_text("utf-8"))
    assert mem_info["inner_cmd0"] == "bwrap"
    assert mem_info["inner_has_args_fd"] is True
    assert "--pass-fd" in mem_info["mem_args"]
    # memrun keeps the host D-Bus address while inner CLI gets DBUS="".
    assert mem_info["memrun_dbus"] == "unix:path=/run/user/1000/bus"
    # Host default dir untouched; ephemeral container deleted on release.
    assert (fake_home / ".gemini" / "cred.txt").read_text("utf-8") == "host-secret"
    assert list((hook_root / "containers").iterdir()) == []


@pytest.mark.usefixtures("require_bwrap")
def test_legacy_resume_readonly_copy_leaves_host_default_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_exe: Callable[..., Path]
) -> None:
    fake_home = tmp_path / "home"
    (fake_home / ".claude").mkdir(parents=True)
    legacy = fake_home / ".claude" / "legacy-1.transcript"
    legacy.write_text("original-legacy-transcript", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    hook_root = tmp_path / "hook-state"
    hook = write_exe(tmp_path / "hook.py", _CONTAINER_HOOK)
    cli = write_exe(tmp_path / "bin" / "claude", _BWRAP_CLI)

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_ROOT", str(hook_root))
    monkeypatch.setenv("MOCK_HOST_HOME", str(fake_home))

    cfg = LaunchConfig(runner="claude", model="m", binary_path=cli)
    s = Session(cfg, HostWorkspace(work), resume_id="legacy-1", ledger_path=None)
    rec = s.turn("continue").record
    assert rec.ok, rec.error_message
    data = json.loads(rec.reply or "")
    assert data["legacy"] == "original-legacy-transcript"
    assert data["claude_cfg_dir"] == str(fake_home / ".claude")

    # Host legacy file was never overwritten.
    assert legacy.read_text("utf-8") == "original-legacy-transcript"
    assert not (fake_home / ".claude" / "turn.txt").exists()


@pytest.mark.usefixtures("require_bwrap")
def test_sandbox_workspace_merges_hook_mounts_into_single_bwrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_exe: Callable[..., Path]
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    hook_root = tmp_path / "hook-state"
    hook = write_exe(tmp_path / "hook.py", _CONTAINER_HOOK)
    cli = write_exe(tmp_path / "tool" / "bin" / "claude", _BWRAP_CLI)

    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_ROOT", str(hook_root))
    monkeypatch.setenv("MOCK_HOST_HOME", str(tmp_path / "unused-home"))

    cfg = LaunchConfig(runner="claude", model="m", binary_path=cli)
    ws = SandboxWorkspace({}, scratch_dir=tmp_path / "scratch")
    rec = run("hello", config=cfg, workspace=ws, ledger_path=None).record
    assert rec.ok, rec.error_message
    data = json.loads(rec.reply or "")
    assert data["home"] == "/tmp/sandbox-home"
    assert data["claude_cfg_dir"] == "/tmp/sandbox-home/.claude"
    assert data["cred"].startswith("token-for-")
    assert data["shared"] == "from-ro-template"
    assert list((hook_root / "containers").iterdir()) == []

    events = [
        json.loads(line)
        for line in (hook_root / "events.jsonl").read_text("utf-8").splitlines()
    ]
    assert [e["cmd"] for e in events] == ["prepare", "release"]
    assert events[0]["req"]["mode"] == "sandbox"
    assert events[0]["req"]["target_home"] == "/tmp/sandbox-home"
    assert events[0]["req"]["ephemeral"] is True


@pytest.mark.usefixtures("require_bwrap")
def test_agy_allowlist_preserves_gemini_mount_without_touching_host_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_exe: Callable[..., Path]
) -> None:
    fake_home = tmp_path / "home"
    (fake_home / ".gemini").mkdir(parents=True)
    # Note: fake_home/.gemini/antigravity-cli does NOT exist on host!
    work = tmp_path / "work"
    work.mkdir()
    hook_root = tmp_path / "hook-state"
    hook = write_exe(tmp_path / "hook.py", _CONTAINER_HOOK)
    cli = write_exe(tmp_path / "bin" / "agy", _BWRAP_CLI)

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
    rec = sess.turn("check allowlist").record
    assert rec.ok, rec.error_message
    data = json.loads(rec.reply or "")
    assert data["home"] != str(fake_home)
    assert data["agy_cli_link"] == str(fake_home / ".gemini" / "antigravity-cli")
    assert data["agy_file_tok"] == "1"
    assert data["dbus"] == ""

    # Host ~/.gemini/antigravity-cli was never created; container got the write.
    assert not (fake_home / ".gemini" / "antigravity-cli").exists()
    written = list((hook_root / "containers").rglob("antigravity-cli/written.txt"))
    assert len(written) == 1
    assert written[0].read_text("utf-8") == "inside-agy-container"

    resumed = Session(
        cfg,
        HostWorkspace(work),
        tools=tools,
        resume_id=sess.session_id,
        ledger_path=None,
    )
    rec2 = resumed.turn("continue allowlist").record
    assert rec2.ok, rec2.error_message
    data2 = json.loads(rec2.reply or "")
    assert data2["home"] == data["home"]
    assert not Path(data2["home"]).exists()
    assert not (fake_home / ".gemini" / "antigravity-cli").exists()
