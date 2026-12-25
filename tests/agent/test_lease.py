from __future__ import annotations

import ast
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import (
    HostWorkspace,
    LaunchConfig,
    LaunchLane,
    RunnerResult,
    Session,
)
from agentkit.agent._env_hook import LaunchHookError
from agentkit.agent._lease import LaunchLease, launch_lease

_ROTATING_LEASE_HOOK = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

cmd = sys.argv[1]
req = json.loads(sys.stdin.read())
state_dir = Path(os.environ["MOCK_HOOK_STATE"])
state_dir.mkdir(parents=True, exist_ok=True)
with (state_dir / "events.jsonl").open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({"cmd": cmd, "req": req}) + "\\n")

if cmd == "prepare":
    count_file = state_dir / "count.txt"
    n = int(count_file.read_text("utf-8")) + 1 if count_file.exists() else 1
    count_file.write_text(str(n), encoding="utf-8")
    fail_on = os.environ.get("MOCK_HOOK_FAIL_ON", "")
    if fail_on and str(n) in fail_on.split(","):
        sys.stderr.write(json.dumps({"error": "no_available_account", "retry_after_s": 5}))
        sys.exit(75)
    lease_id = f"lease-{n}"
    resp = {
        "v": 1,
        "lease_id": lease_id,
        "lease_epoch": n,
        "host_config_dir": str(state_dir / "cfg" / lease_id),
        "mounts": [],
        "env": {
            "MOCK_LEASE": lease_id,
            "MOCK_ACCOUNT": lease_id,
            "MOCK_EPOCH": str(n),
        },
        "extra_args": [],
    }
    sys.stdout.write(json.dumps(resp))
elif cmd == "release":
    sys.stdout.write(json.dumps({"ok": True}))
"""

_RELEASE_INDEX_HOOK = """#!/usr/bin/env python3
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
        cdir = root / "containers" / req["session_id"] / "claude"
        cdir.mkdir(parents=True, exist_ok=True)
    meta = root / "leases" / f"lease-{req['session_id']}.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps({"cdir": str(cdir)}), encoding="utf-8")
    sys.stdout.write(json.dumps({
        "v": 1,
        "lease_id": f"lease-{req['session_id']}",
        "lease_epoch": 1,
        "host_config_dir": str(cdir),
        "mounts": [],
        "env": {"MOCK_CONTAINER": str(cdir)},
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

_CONTAINER_RESUMABLE_CLI = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

_ = sys.stdin.read()
cdir = Path(os.environ["MOCK_CONTAINER"])
if "--resume" in sys.argv:
    rid = sys.argv[sys.argv.index("--resume") + 1]
    tfile = cdir / f"{rid}.json"
    if not tfile.exists():
        sys.stderr.write(f"No conversation found with session ID: {rid}\\n")
        sys.exit(1)
    history = json.loads(tfile.read_text("utf-8"))
    history.append("resumed")
    tfile.write_text(json.dumps(history), encoding="utf-8")
    sid = rid
else:
    sid = "claude-native-1"
    (cdir / f"{sid}.json").write_text(json.dumps(["created"]), encoding="utf-8")
print(json.dumps({
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "result": f"ok:{sid}",
    "session_id": sid,
    "num_turns": 1,
}))
"""


def _read_events(state_dir: Path) -> list[dict[str, Any]]:
    log_path = state_dir / "events.jsonl"
    if not log_path.exists():
        return []
    return [json.loads(line) for line in log_path.read_text("utf-8").splitlines()]


def _hook_env(
    tmp_path: Path,
    write_exe: Callable[..., Path],
    *,
    fail_on: str = "",
) -> tuple[Path, dict[str, str]]:
    state = tmp_path / "state"
    hook = write_exe(tmp_path / "hook.py", _ROTATING_LEASE_HOOK)
    env = {
        "AGENTKIT_LAUNCH_HOOK": f"{sys.executable} {hook}",
        "MOCK_HOOK_STATE": str(state),
    }
    if fail_on:
        env["MOCK_HOOK_FAIL_ON"] = fail_on
    return state, env


def test_only_lease_module_imports_launch_hook_lifecycle() -> None:
    src_root = Path(__file__).resolve().parents[2] / "src" / "agentkit" / "agent"
    restricted = frozenset(
        {
            "LaunchWatch",
            "prepare_launch",
            "maybe_prepare_launch",
            "release_launch",
            "release_result",
            "watch_launch",
        }
    )
    offenders: dict[str, list[str]] = {}
    for path in sorted(src_root.rglob("*.py")):
        if path.name == "_lease.py":
            continue
        tree = ast.parse(path.read_bytes(), filename=str(path))
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in restricted:
                        found.add(alias.name)
            elif isinstance(node, ast.Attribute) and node.attr in restricted:
                found.add(node.attr)
        if found:
            offenders[path.relative_to(src_root).as_posix()] = sorted(found)
    assert not offenders, (
        "Direct launch-hook prepare/release access must go through "
        f"agentkit.agent._lease.launch_lease: {offenders}"
    )


@pytest.mark.parametrize("lane", ["call", "short", "long"])
@pytest.mark.parametrize("expire_idle", [False, True])
def test_session_expire_idle_reaches_every_prepare_whatever_the_lane(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
    lane: LaunchLane,
    expire_idle: bool,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    state = tmp_path / "state"
    hook = write_exe(tmp_path / "hook.py", _RELEASE_INDEX_HOOK)
    cli = write_exe(tmp_path / "bin" / "claude", _CONTAINER_RESUMABLE_CLI)
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_STATE", str(state))

    cfg = LaunchConfig(runner="claude", model="opus", binary_path=cli)
    sess = Session(
        cfg, HostWorkspace(work), ledger_path=None, lane=lane, expire_idle=expire_idle
    )
    for prompt in ("turn 1", "turn 2"):
        rec = sess.turn(prompt).record
        assert rec.ok, rec.error_message

    preps = [e["req"] for e in _read_events(state) if e["cmd"] == "prepare"]
    assert [p["lane"] for p in preps] == [lane, lane]
    assert [p["ephemeral"] for p in preps] == [False, False]
    assert [p.get("expire_idle", False) for p in preps] == [expire_idle] * 2
    assert preps[1]["resume_id"] == "claude-native-1"
    # The container belongs to the hook: agentkit adds no file of its own.
    (container,) = (state / "containers").iterdir()
    assert [p.name for p in container.iterdir()] == ["claude"]


def test_dropped_session_releases_every_turn_without_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
    fake_cli: Callable[..., Path],
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    state, env = _hook_env(tmp_path, write_exe)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    cli = fake_cli(tmp_path / "bin" / "claude", claude_sid="claude-native-1")
    cfg = LaunchConfig(runner="claude", model="opus", binary_path=cli)

    sess = Session(cfg, HostWorkspace(work), ledger_path=None)
    for i in range(3):
        rec = sess.turn(f"turn {i + 1}").record
        assert rec.ok, rec.error_message
    del sess

    events = _read_events(state)
    assert [e["cmd"] for e in events] == ["prepare", "release"] * 3
    preps = [events[i]["req"] for i in (0, 2, 4)]
    rels = [events[i]["req"] for i in (1, 3, 5)]
    assert len({p["session_id"] for p in preps}) == 3
    assert all(p["lane"] == "long" and p["ephemeral"] is False for p in preps)
    assert "resume_id" not in preps[0]
    assert preps[1]["resume_id"] == "claude-native-1"
    assert preps[2]["resume_id"] == "claude-native-1"
    for idx, rel in enumerate(rels, start=1):
        assert rel["lease_id"] == f"lease-{idx}"
        assert rel["lease_epoch"] == idx
        assert rel["reason"] == "completed"
        assert rel["native_session_id"] == "claude-native-1"


def test_cross_session_resume_works_without_closing_first_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    state = tmp_path / "state"
    hook = write_exe(tmp_path / "hook.py", _RELEASE_INDEX_HOOK)
    cli = write_exe(tmp_path / "bin" / "claude", _CONTAINER_RESUMABLE_CLI)
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("MOCK_HOOK_STATE", str(state))

    cfg = LaunchConfig(runner="claude", model="opus", binary_path=cli)
    s1 = Session(cfg, HostWorkspace(work), ledger_path=None)
    r1 = s1.turn("first").record
    assert r1.ok, r1.error_message
    native_id = s1.session_id
    assert native_id == "claude-native-1"
    del s1

    s2 = Session(cfg, HostWorkspace(work), resume_id=native_id, ledger_path=None)
    r2 = s2.turn("second").record
    assert r2.ok, r2.error_message
    assert r2.reply == "ok:claude-native-1"

    events = _read_events(state)
    assert [e["cmd"] for e in events] == ["prepare", "release", "prepare", "release"]
    assert events[0]["req"]["session_id"] != events[2]["req"]["session_id"]
    assert events[1]["req"]["native_session_id"] == native_id
    assert events[2]["req"]["resume_id"] == native_id
    assert events[3]["req"]["native_session_id"] == native_id


def test_session_quota_error_releases_and_next_turn_prepares_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
    fake_cli: Callable[..., Path],
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    state, env = _hook_env(tmp_path, write_exe)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    cli = fake_cli(
        tmp_path / "bin" / "claude",
        claude_sid="claude-native-1",
        env_fields={"account": "MOCK_LEASE"},
        quota_account="lease-2",
    )
    cfg = LaunchConfig(runner="claude", model="opus", binary_path=cli)

    sess = Session(cfg, HostWorkspace(work), ledger_path=None)
    r1 = sess.turn("turn 1").record
    assert r1.ok, r1.error_message
    r2 = sess.turn("QUOTA turn 2").record
    assert not r2.ok and r2.error_kind == "quota_exhausted"
    r3 = sess.turn("turn 3").record
    assert r3.ok, r3.error_message
    assert json.loads(r3.reply or "")["account"] == "lease-3"

    events = _read_events(state)
    assert [e["cmd"] for e in events] == ["prepare", "release"] * 3
    rel1, rel2, rel3 = (events[i]["req"] for i in (1, 3, 5))
    assert rel1["lease_id"] == "lease-1" and rel1["reason"] == "completed"
    assert rel2["lease_id"] == "lease-2" and rel2["reason"] == "error"
    assert rel2["report"] == {"error_kind": "quota_exhausted", "rate_limit": True}
    assert rel3["lease_id"] == "lease-3" and rel3["reason"] == "completed"
    assert rel3["native_session_id"] == "claude-native-1"


def test_session_prepare_failure_skips_release_and_subsequent_turn_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
    fake_cli: Callable[..., Path],
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    state, env = _hook_env(tmp_path, write_exe, fail_on="2")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    cli = fake_cli(tmp_path / "bin" / "claude", claude_sid="claude-native-1")
    cfg = LaunchConfig(runner="claude", model="opus", binary_path=cli)

    sess = Session(cfg, HostWorkspace(work), ledger_path=None)
    assert sess.turn("turn 1").record.ok
    r2 = sess.turn("turn 2").record
    assert not r2.ok and r2.error_kind == "model_busy"
    assert sess.turn("turn 3").record.ok

    events = _read_events(state)
    assert [e["cmd"] for e in events] == [
        "prepare",
        "release",
        "prepare",
        "prepare",
        "release",
    ]
    assert events[1]["req"]["lease_id"] == "lease-1"
    assert events[4]["req"]["lease_id"] == "lease-3"


def test_launch_lease_releases_on_result_error_and_exception(
    tmp_path: Path, write_exe: Callable[..., Path]
) -> None:
    state, env = _hook_env(tmp_path, write_exe)

    with launch_lease(
        session_id="c1",
        provider="claude",
        lane="call",
        model="sonnet",
        cwd=str(tmp_path),
        mode="host",
        ephemeral=True,
        env=env,
    ) as lease:
        assert isinstance(lease, LaunchLease)
        assert lease.prepared is not None and lease.prepared.lease_id == "lease-1"
        lease.result = RunnerResult(reply="ok", native_session_id="native-1")

    with launch_lease(
        session_id="c2",
        provider="claude",
        lane="call",
        model="sonnet",
        cwd=str(tmp_path),
        mode="sandbox",
        target_home="/tmp/sandbox-home",
        ephemeral=True,
        env=env,
    ) as lease:
        assert lease.prepared is not None and lease.prepared.lease_id == "lease-2"
        lease.result = RunnerResult(error_kind="quota_exhausted", error_message="limit")

    with launch_lease(
        session_id="c3",
        provider="claude",
        lane="long",
        model="sonnet",
        cwd=str(tmp_path),
        mode="host",
        ephemeral=False,
        resume_id="stale-sid",
        env=env,
    ) as lease:
        assert lease.prepared is not None and lease.prepared.lease_id == "lease-3"
        lease.result = RunnerResult(
            error_kind="session_invalid",
            error_message="not found",
            native_session_id="stale-sid",
        )

    with (
        pytest.raises(RuntimeError, match="boom"),
        launch_lease(
            session_id="c4",
            provider="claude",
            lane="call",
            model="sonnet",
            cwd=str(tmp_path),
            mode="host",
            ephemeral=True,
            env=env,
        ) as lease,
    ):
        assert lease.prepared is not None and lease.prepared.lease_id == "lease-4"
        raise RuntimeError("boom")

    events = _read_events(state)
    assert [e["cmd"] for e in events] == ["prepare", "release"] * 4
    r1, r2, r3, r4 = (events[i]["req"] for i in (1, 3, 5, 7))
    assert r1["lease_id"] == "lease-1" and r1["reason"] == "completed"
    assert r1["native_session_id"] == "native-1" and "report" not in r1
    assert r2["lease_id"] == "lease-2" and r2["reason"] == "error"
    assert r2["report"] == {"error_kind": "quota_exhausted", "rate_limit": True}
    assert r3["lease_id"] == "lease-3" and r3["reason"] == "error"
    assert "native_session_id" not in r3
    assert r3["report"] == {"error_kind": "session_invalid"}
    assert r4["lease_id"] == "lease-4" and r4["reason"] == "error"
    assert r4["report"] == {"error_kind": "setup_failed"}


def test_launch_lease_unset_and_prepare_error(
    tmp_path: Path, write_exe: Callable[..., Path]
) -> None:
    state, env = _hook_env(tmp_path, write_exe, fail_on="1")

    with launch_lease(
        session_id="unset",
        provider="claude",
        lane="call",
        model="sonnet",
        cwd=str(tmp_path),
        mode="host",
        ephemeral=True,
        env={},
    ) as lease:
        assert lease.prepared is None

    assert _read_events(state) == []

    with (
        pytest.raises(LaunchHookError) as exc,
        launch_lease(
            session_id="fail",
            provider="claude",
            lane="call",
            model="sonnet",
            cwd=str(tmp_path),
            mode="host",
            ephemeral=True,
            env=env,
        ),
    ):
        pytest.fail("body must not run when prepare fails")
    assert exc.value.error_kind == "model_busy"
    assert [e["cmd"] for e in _read_events(state)] == ["prepare"]
