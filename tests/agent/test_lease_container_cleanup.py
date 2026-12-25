from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from agentkit.agent import HostWorkspace, LaunchConfig, RunnerResult, Session
from agentkit.agent._env_hook import (
    HookLane,
    mark_container_ephemeral,
    remove_hook_container,
)
from agentkit.agent._lease import launch_lease

_PROVIDER_CONTAINER_HOOK = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

cmd = sys.argv[1]
req = json.loads(sys.stdin.read())
root = Path(os.environ["MOCK_HOOK_STATE"])
root.mkdir(parents=True, exist_ok=True)
with (root / "events.jsonl").open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({"cmd": cmd, "req": req}) + "\\n")

by_native_path = root / "by_native.json"
if cmd == "prepare":
    by_native = (
        json.loads(by_native_path.read_text("utf-8"))
        if by_native_path.exists()
        else {}
    )
    rid = req.get("resume_id")
    if rid and rid in by_native:
        cdir = Path(by_native[rid])
    else:
        cdir = root / "containers" / req["session_id"]
    cfg_dir = cdir / "claude"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    marker = cdir / ".ephemeral"
    if req.get("ephemeral"):
        marker.touch()
    elif marker.exists():
        marker.unlink()
    meta = root / "leases" / f"{req['session_id']}.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps({"cdir": str(cdir)}), encoding="utf-8")
    sys.stdout.write(json.dumps({
        "v": 1,
        "lease_id": req["session_id"],
        "lease_epoch": 1,
        "host_config_dir": str(cfg_dir),
        "mounts": [],
        "env": {"MOCK_CONTAINER": str(cfg_dir)},
        "extra_args": [],
    }))
elif cmd == "release":
    meta = root / "leases" / f"{req['lease_id']}.json"
    if meta.exists() and req.get("native_session_id"):
        cdir = json.loads(meta.read_text("utf-8"))["cdir"]
        by_native = (
            json.loads(by_native_path.read_text("utf-8"))
            if by_native_path.exists()
            else {}
        )
        by_native[req["native_session_id"]] = cdir
        by_native_path.write_text(json.dumps(by_native), encoding="utf-8")
    sys.stdout.write(json.dumps({"ok": True}))
"""

_OBSERVING_RESUMABLE_CLI = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

_ = sys.stdin.read()
cfg_dir = Path(os.environ["MOCK_CONTAINER"])
marker_present = (cfg_dir.parent / ".ephemeral").is_file()
if "--resume" in sys.argv:
    rid = sys.argv[sys.argv.index("--resume") + 1]
    tfile = cfg_dir / f"{rid}.json"
    if not tfile.exists():
        sys.stderr.write(f"No conversation found with session ID: {rid}\\n")
        sys.exit(1)
    history = json.loads(tfile.read_text("utf-8"))
    history.append({"turn": "resumed", "ephemeral_during_turn": marker_present})
    tfile.write_text(json.dumps(history), encoding="utf-8")
    sid = rid
else:
    sid = "claude-native-1"
    (cfg_dir / f"{sid}.json").write_text(
        json.dumps([{"turn": "created", "ephemeral_during_turn": marker_present}]),
        encoding="utf-8",
    )
print(json.dumps({
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "result": f"ok:{sid}",
    "session_id": sid,
    "num_turns": 1,
}))
"""


def test_short_lane_session_marks_container_ephemeral_across_resumed_turns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    state = tmp_path / "state"
    hook = write_exe(tmp_path / "hook.py", _PROVIDER_CONTAINER_HOOK)
    cli = write_exe(tmp_path / "bin" / "claude", _OBSERVING_RESUMABLE_CLI)
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_STATE", str(state))

    cfg = LaunchConfig(runner="claude", model="opus", binary_path=cli, lane="short")
    sess = Session(cfg, HostWorkspace(work), ledger_path=None)

    r1 = sess.turn("turn 1").record
    assert r1.ok, r1.error_message
    containers = list((state / "containers").iterdir())
    assert len(containers) == 1
    cdir = containers[0]
    marker = cdir / ".ephemeral"
    assert marker.is_file()

    old_ts = time.time() - 3600
    os.utime(marker, (old_ts, old_ts))

    r2 = sess.turn("turn 2").record
    assert r2.ok, r2.error_message
    assert list((state / "containers").iterdir()) == [cdir]
    assert marker.is_file()
    assert marker.stat().st_mtime > old_ts + 100
    history = json.loads((cdir / "claude" / "claude-native-1.json").read_text("utf-8"))
    assert history == [
        {"turn": "created", "ephemeral_during_turn": True},
        {"turn": "resumed", "ephemeral_during_turn": True},
    ]


def test_long_lane_session_keeps_container_without_ephemeral_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    state = tmp_path / "state"
    hook = write_exe(tmp_path / "hook.py", _PROVIDER_CONTAINER_HOOK)
    cli = write_exe(tmp_path / "bin" / "claude", _OBSERVING_RESUMABLE_CLI)
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_STATE", str(state))

    cfg = LaunchConfig(runner="claude", model="opus", binary_path=cli)
    sess = Session(cfg, HostWorkspace(work), ledger_path=None)

    assert sess.turn("turn 1").record.ok
    assert sess.turn("turn 2").record.ok
    containers = list((state / "containers").iterdir())
    assert len(containers) == 1
    cdir = containers[0]
    assert not (cdir / ".ephemeral").exists()
    history = json.loads((cdir / "claude" / "claude-native-1.json").read_text("utf-8"))
    assert history == [
        {"turn": "created", "ephemeral_during_turn": False},
        {"turn": "resumed", "ephemeral_during_turn": False},
    ]


@pytest.mark.parametrize("lane", ["short", "long"])
def test_failed_first_turn_removes_unreachable_container(
    tmp_path: Path,
    write_exe: Callable[..., Path],
    lane: HookLane,
) -> None:
    state = tmp_path / "state"
    hook = write_exe(tmp_path / "hook.py", _PROVIDER_CONTAINER_HOOK)
    env = {
        "AGENTKIT_LAUNCH_HOOK": f"{sys.executable} {hook}",
        "MOCK_HOOK_STATE": str(state),
    }

    with launch_lease(
        session_id="dead-turn-1",
        provider="claude",
        lane=lane,
        model="opus",
        cwd=str(tmp_path),
        mode="host",
        ephemeral=False,
        env=env,
    ) as lease:
        assert lease.prepared is not None
        cdir = Path(lease.prepared.host_config_dir).parent
        assert cdir.is_dir()
        lease.result = RunnerResult(error_kind="quota_exhausted", error_message="limit")

    assert not cdir.exists()


def test_session_invalid_resume_does_not_delete_existing_container(
    tmp_path: Path,
    write_exe: Callable[..., Path],
) -> None:
    state = tmp_path / "state"
    hook = write_exe(tmp_path / "hook.py", _PROVIDER_CONTAINER_HOOK)
    env = {
        "AGENTKIT_LAUNCH_HOOK": f"{sys.executable} {hook}",
        "MOCK_HOOK_STATE": str(state),
    }

    with launch_lease(
        session_id="orig-sess",
        provider="claude",
        lane="long",
        model="opus",
        cwd=str(tmp_path),
        mode="host",
        ephemeral=False,
        env=env,
    ) as lease:
        assert lease.prepared is not None
        cdir = Path(lease.prepared.host_config_dir).parent
        lease.result = RunnerResult(reply="ok", native_session_id="native-existing")

    with launch_lease(
        session_id="resume-turn",
        provider="claude",
        lane="long",
        model="opus",
        cwd=str(tmp_path),
        mode="host",
        ephemeral=False,
        resume_id="native-existing",
        env=env,
    ) as lease:
        assert lease.prepared is not None
        assert Path(lease.prepared.host_config_dir).parent == cdir
        lease.result = RunnerResult(
            error_kind="session_invalid",
            error_message="not found",
            native_session_id="native-existing",
        )

    assert cdir.is_dir()
    assert not (cdir / ".ephemeral").exists()


def test_container_helpers_reject_non_container_and_symlink_paths(
    tmp_path: Path,
) -> None:
    fake_home = tmp_path / "home"
    (fake_home / "claude").mkdir(parents=True)
    env = {"HOME": str(fake_home)}

    non_provider = tmp_path / "cfg" / "lease-1"
    non_provider.mkdir(parents=True)
    assert not mark_container_ephemeral(str(non_provider), env=env)
    assert not remove_hook_container(
        str(non_provider), expected_names=("cfg", "lease-1"), env=env
    )
    assert non_provider.is_dir()

    assert not mark_container_ephemeral(str(fake_home / "claude"), env=env)
    assert not remove_hook_container(
        str(fake_home / "claude"), expected_names=(fake_home.name,), env=env
    )
    assert fake_home.is_dir()

    underscore = tmp_path / "_templates" / "claude"
    underscore.mkdir(parents=True)
    assert not mark_container_ephemeral(str(underscore), env=env)
    assert not remove_hook_container(
        str(underscore), expected_names=("_templates",), env=env
    )
    assert underscore.is_dir()

    real_target = tmp_path / "real-target"
    (real_target / "claude").mkdir(parents=True)
    symlink_dir = tmp_path / "link-container"
    symlink_dir.symlink_to(real_target)
    assert not mark_container_ephemeral(str(symlink_dir / "claude"), env=env)
    assert not remove_hook_container(
        str(symlink_dir / "claude"), expected_names=("link-container",), env=env
    )
    assert real_target.is_dir()

    valid = tmp_path / "abc123"
    (valid / "claude").mkdir(parents=True)
    assert not remove_hook_container(
        str(valid / "claude"), expected_names=("other-name",), env=env
    )
    assert valid.is_dir()

    outside = tmp_path / "outside.txt"
    outside.write_text("keep", encoding="utf-8")
    (valid / ".ephemeral").symlink_to(outside)
    assert not mark_container_ephemeral(str(valid / "claude"), env=env)
    assert outside.read_text("utf-8") == "keep"
