"""End-to-end CLI tests for agentkit doctor."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agentkit._doctor import DoctorReport, run_doctor
from agentkit._doctor._cli import format_report
from agentkit._doctor._env import resolve_hooks_runner_source
from agentkit._doctor._state import check_subscriptions, check_sync_and_hooks
from agentkit.agent._platform import home_env
from agentkit.agent._sub_state import (
    SUBSCRIPTIONS_SCHEMA_VERSION,
    ReadTracker,
    SubscriptionState,
)
from agentkit.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"

_CLEAN_ENV_DROP = (
    "AGENTKIT_LAUNCH_HOOK",
    "AGENT_LAUNCH_HOOK",
    "T3CODE_BASE_DIR",
    "T3CODE_HOME",
    "T3CODE_SESSION",
    "T3CODE_THREAD_ID",
    "AGENTKIT_CLAUDE_BIN",
    "AGENTKIT_CODEX_BIN",
    "AGENTKIT_AGY_BIN",
    "AGENTKIT_SESSION_READER_BIN",
    "AGENTKIT_STORE_CORE_BIN",
    "AGENTKIT_DELIVERY_CORE_BIN",
    "MXC_BIN_DIR",
)


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _CLEAN_ENV_DROP}
    env["PYTHONPATH"] = str(SRC)
    if extra:
        env.update(extra)
    return env


def _run_cli(
    home: Path, *args: str, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = _clean_env({**home_env(str(home)), **(extra_env or {})})
    return subprocess.run(
        [sys.executable, "-m", "agentkit", *args],
        stdin=subprocess.DEVNULL,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def test_cli_lazy_help_readonly_and_broken_config(tmp_path: Path) -> None:
    probe = """
import contextlib, io, json, sys
from agentkit.cli import main

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    try:
        rc = main(["--help"])
    except SystemExit as exc:
        rc = exc.code
assert rc == 0
print(json.dumps({"help": buf.getvalue(), "loaded": sorted(sys.modules)}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        stdin=subprocess.DEVNULL,
        env=_clean_env(home_env(str(tmp_path))),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    data = json.loads(proc.stdout)
    assert "    doctor " in data["help"]
    assert not any(mod.startswith("agentkit._doctor") for mod in data["loaded"])

    help_proc = _run_cli(tmp_path, "doctor", "--help")
    assert help_proc.returncode == 0
    assert "usage: agentkit doctor" in help_proc.stdout

    bad_arg = _run_cli(tmp_path, "doctor", "--home", "")
    assert bad_arg.returncode == 2

    empty_home = tmp_path / "readonly-home"
    empty_home.mkdir()
    ro = _run_cli(tmp_path, "doctor", "--home", str(empty_home), "--json")
    assert ro.returncode in (0, 1)
    assert list(empty_home.iterdir()) == []

    missing_home = tmp_path / "no-such-home"
    missing_proc = _run_cli(tmp_path, "doctor", "--home", str(missing_home), "--json")
    assert missing_proc.returncode == 1
    missing_data = json.loads(missing_proc.stdout)
    assert any(
        c["section"] == "config" and c["name"] == "home" and c["status"] == "error"
        for c in missing_data["checks"]
    )

    broken_home = tmp_path / "broken-home"
    (broken_home / ".agentkit").mkdir(parents=True)
    (broken_home / ".agentkit" / "config.json").write_text("{broken", encoding="utf-8")
    broken_proc = _run_cli(broken_home, "doctor", "--json")
    assert broken_proc.returncode == 1
    parsed = json.loads(broken_proc.stdout)
    assert parsed["ok"] is False
    cfg_entry = next(
        c
        for c in parsed["checks"]
        if c["section"] == "config" and c["name"] == "config.json"
    )
    assert cfg_entry["status"] == "error"
    assert "invalid JSON" in cfg_entry["summary"]


@pytest.mark.skipif(
    sys.platform == "win32"
    or shutil.which("node") is None
    or resolve_hooks_runner_source()[0] is None,
    reason="requires POSIX, node, and agentkit-hooks-runner",
)
def test_e2e_synced_home_and_project(tmp_path: Path) -> None:
    real_parent = tmp_path / "real"
    target_home = real_parent / "home"
    target_home.mkdir(parents=True)
    if sys.platform != "win32":
        alias = tmp_path / "alias"
        alias.symlink_to(real_parent / "sub")
        (real_parent / "sub").mkdir()
        resolved_report = run_doctor(home=alias / ".." / "home")
        assert resolved_report.home == str(target_home.resolve())

    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    (home / ".agents" / "skills" / "demo").mkdir(parents=True)
    (home / ".agents" / "skills" / "demo" / "SKILL.md").write_text(
        "# Demo\n", encoding="utf-8"
    )
    (home / ".agents" / "AGENTS.md").write_text("# Instructions\n", encoding="utf-8")

    before = _run_cli(home, "doctor", "--home", str(home), "--json")
    assert before.returncode == 1
    before_json = json.loads(before.stdout)
    sync_before = next(
        c
        for c in before_json["checks"]
        if c["section"] == "sync" and c["name"] == "global"
    )
    assert sync_before["status"] == "error"
    assert sync_before["hint"] == "run: agentkit sync global"

    synced = _run_cli(home, "sync", "global", "--home", str(home))
    assert synced.returncode == 0, synced.stdout + synced.stderr

    project = tmp_path / "proj"
    project.mkdir()
    (project / "AGENTS.md").write_text("# Project\n", encoding="utf-8")
    (project / ".agentkit" / "hooks").mkdir(parents=True)
    (project / ".agentkit" / "hooks" / "sample.json").write_text(
        json.dumps({"events": ["Stop"], "command": ["/bin/true"]}), encoding="utf-8"
    )

    proj_before = _run_cli(
        home, "doctor", "--home", str(home), "--project", str(project), "--json"
    )
    assert proj_before.returncode == 1
    proj_before_json = json.loads(proj_before.stdout)
    proj_check = next(
        c
        for c in proj_before_json["checks"]
        if c["section"] == "sync" and c["name"] == "project"
    )
    assert proj_check["status"] == "error"
    assert "agentkit sync project" in proj_check["hint"]

    sync_proj = _run_cli(home, "sync", "project", str(project), "--home", str(home))
    assert sync_proj.returncode == 0, sync_proj.stdout + sync_proj.stderr

    after = _run_cli(
        home, "doctor", "--home", str(home), "--project", str(project), "--json"
    )
    after_json = json.loads(after.stdout)
    sync_after = next(
        c
        for c in after_json["checks"]
        if c["section"] == "sync" and c["name"] == "global"
    )
    proj_after = next(
        c
        for c in after_json["checks"]
        if c["section"] == "sync" and c["name"] == "project"
    )
    rules_after = next(
        c
        for c in after_json["checks"]
        if c["section"] == "hooks" and c["name"] == "rules"
    )
    assert sync_after["status"] == "ok"
    assert proj_after["status"] == "ok"
    assert rules_after["status"] == "ok"
    assert "1 project rule(s)" in rules_after["summary"]

    text_proc = _run_cli(home, "doctor", "--home", str(home), "--project", str(project))
    assert text_proc.returncode == after.returncode
    assert "agentkit doctor " in text_proc.stdout
    assert "[sync]" in text_proc.stdout
    assert "Summary:" in text_proc.stdout

    missing_proj = _run_cli(
        home,
        "doctor",
        "--home",
        str(home),
        "--project",
        str(tmp_path / "no-proj"),
        "--json",
    )
    assert missing_proj.returncode == 1
    missing_check = next(
        c
        for c in json.loads(missing_proj.stdout)["checks"]
        if c["section"] == "sync" and c["name"] == "project"
    )
    assert missing_check["status"] == "error"

    report = run_doctor(home=home, project=project)
    assert isinstance(report, DoctorReport)
    formatted = format_report(report)
    assert f"project: {project}" in formatted
    assert (
        cli_main(["doctor", "--home", str(home), "--project", str(project)])
        == after.returncode
    )


def _make_exec(path: Path, body: str = "#!/bin/sh\nexit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def test_subscriptions_valid_corrupt_and_stale_sentinels(tmp_path: Path) -> None:
    assert check_subscriptions(tmp_path, is_windows=True) == []
    empty = check_subscriptions(tmp_path, is_windows=False)
    assert empty[0].status == "ok" and "no active scopes" in empty[0].summary

    subs_dir = tmp_path / ".agentkit" / "state" / "subscriptions"
    subs_dir.mkdir(parents=True)
    doc = tmp_path / "rule.md"
    doc.write_text("hello\n", encoding="utf-8")
    state = SubscriptionState(
        version=SUBSCRIPTIONS_SCHEMA_VERSION,
        entries=(str(doc),),
        read_tracker=ReadTracker(pending=(str(doc),)),
    )
    (subs_dir / "s-ok.json").write_text(json.dumps(state.to_dict()), encoding="utf-8")
    pending_dir = subs_dir / ".pending"
    pending_dir.mkdir()
    (pending_dir / "s-ok").write_bytes(b"")
    ok = check_subscriptions(tmp_path, is_windows=False)
    assert ok[0].status == "ok" and "1 active scope(s)" in ok[0].summary

    (pending_dir / "s-orphan").write_bytes(b"")
    stale = check_subscriptions(tmp_path, is_windows=False)
    assert stale[0].status == "warn"
    assert "1 stale .pending sentinel(s)" in stale[0].summary

    (subs_dir / "s-broken.json").write_text("{bad", encoding="utf-8")
    corrupt = check_subscriptions(tmp_path, is_windows=False)
    assert corrupt[0].status == "error"
    assert any("s-broken.json" in line for line in corrupt[0].detail)

    if sys.platform != "win32":
        other_home = tmp_path / "symlink-home"
        (other_home / ".agentkit").mkdir(parents=True)
        target_dir = tmp_path / "real-state"
        target_dir.mkdir()
        (other_home / ".agentkit" / "state").symlink_to(target_dir)
        sym = check_subscriptions(other_home, is_windows=False)
        assert sym[0].status == "error"
        assert "not a directory" in sym[0].summary


@pytest.mark.skipif(sys.platform == "win32", reason="uses POSIX shell script fixtures")
def test_recent_failures_and_hook_rules_via_fake_runner(tmp_path: Path) -> None:
    errors_file = tmp_path / ".agentkit" / "state" / "errors.jsonl"
    errors_file.parent.mkdir(parents=True)
    lines = [
        json.dumps(
            {
                "time": f"2027-01-01T00:00:0{i}Z",
                "hook": "demo-hook",
                "event": "PostTool",
                "agent": "claude",
                "problem": f"err-{i}",
            }
        )
        for i in range(7)
    ]
    lines.append("plain-text failure")
    errors_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    inspect_payload = {
        "config": {
            "path": str(tmp_path / ".agentkit" / "config.json"),
            "sources": [],
            "disabledHooks": ["unused_hook"],
            "problems": [],
        },
        "user": {
            "rules": [{"name": "a", "dir": "/h", "project": None, "rule": {}}],
            "problems": [],
            "conflicts": [],
            "allNames": ["a"],
        },
        "projects": [],
        "recentFailures": [],
    }
    fake_runner = _make_exec(
        tmp_path / "fake-runner",
        f"#!/bin/sh\ncat <<'EOF'\n{json.dumps(inspect_payload)}\nEOF\n",
    )

    checks = check_sync_and_hooks(
        tmp_path,
        None,
        node_path=None,
        runner_path=str(fake_runner),
        is_windows=False,
    )
    by_name = {(c.section, c.name): c for c in checks}
    assert by_name[("sync", "global")].status == "warn"
    assert "requires Node.js" in by_name[("sync", "global")].summary
    assert by_name[("hooks", "rules")].status == "warn"
    assert "unused disabledHooks" in by_name[("hooks", "rules")].summary
    rf = by_name[("hooks", "recent failures")]
    assert rf.status == "warn"
    assert len(rf.detail) == 5
    assert "demo-hook (PostTool/claude): err-6" in rf.detail[-2]
    assert rf.detail[-1] == "plain-text failure"

    for bad_body in ("[]", "{}"):
        bad_runner = _make_exec(
            tmp_path / f"bad-{len(bad_body)}", f"#!/bin/sh\necho '{bad_body}'\n"
        )
        bad_checks = check_sync_and_hooks(
            tmp_path,
            None,
            node_path=None,
            runner_path=str(bad_runner),
            is_windows=False,
        )
        rules_check = next(c for c in bad_checks if c.name == "rules")
        assert rules_check.status == "error"
        assert "invalid inspect output" in rules_check.summary

    fake_node_conflict = _make_exec(
        tmp_path / "fake-node",
        "#!/bin/sh\necho 'conflict: /x (diverged)'\nexit 1\n",
    )
    win_sync = check_sync_and_hooks(
        tmp_path,
        None,
        node_path=str(fake_node_conflict),
        runner_path=None,
        is_windows=True,
    )
    assert win_sync[0].status == "error"
    assert "hooks setup" not in (win_sync[0].hint or "")

    weird_proj = tmp_path / "proj with spaces;echo pwn"
    weird_proj.mkdir()
    fake_node_fix = _make_exec(
        tmp_path / "fake-node-fix",
        "#!/bin/sh\necho 'fix: /x (missing)'\nexit 1\n",
    )
    quoted_checks = check_sync_and_hooks(
        tmp_path,
        weird_proj,
        node_path=str(fake_node_fix),
        runner_path=str(fake_runner),
        is_windows=False,
        default_home=tmp_path / "other-default",
    )
    by_sync = {c.name: c for c in quoted_checks if c.section == "sync"}
    assert "--home" in (by_sync["global"].hint or "")
    assert f"'{weird_proj}'" in (by_sync["project"].hint or "")
