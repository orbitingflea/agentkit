"""Tests for agentkit doctor."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from agentkit import _doctor as doctor
from agentkit import cli as agentkit_cli
from agentkit.agent import _platform as platform_mod
from agentkit.agent._platform import find_command, home_env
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
)


def _clean_env(home: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _CLEAN_ENV_DROP}
    env["PYTHONPATH"] = str(SRC)
    env.update(home_env(str(home)))
    return env


def _run_cli(home: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "agentkit", *args],
        stdin=subprocess.DEVNULL,
        env=_clean_env(home),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _make_exec(path: Path, body: str = "#!/bin/sh\nexit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def _make_cmd_echo(path: Path, text: str) -> Path:
    body = (
        f"@echo off\r\necho {text}\r\n"
        if sys.platform == "win32"
        else f"#!/bin/sh\necho {text}\n"
    )
    return _make_exec(path, body)


def _has_hooks_runner() -> bool:
    return bool(
        os.environ.get("AGENTKIT_HOOKS_RUNNER_BIN", "").strip()
        or shutil.which("agentkit-hooks-runner")
        or (
            REPO_ROOT / "hooks-rs" / "target" / "release" / "agentkit-hooks-runner"
        ).is_file()
    )


def test_config_and_sync_skipped(tmp_path: Path) -> None:
    missing = doctor.check_config(tmp_path / "absent-home", is_windows=False)
    assert len(missing) == 1 and missing[0].status == "error"

    defaults = doctor.check_config(tmp_path, is_windows=False)
    assert len(defaults) == 1 and defaults[0].status == "ok"
    assert "all " in defaults[0].summary

    cfg = tmp_path / ".agentkit" / "config.json"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("{broken", encoding="utf-8")
    broken = doctor.check_config(tmp_path, is_windows=False)
    assert len(broken) == 1 and broken[0].status == "error"

    cfg.write_text(json.dumps({"modules": {"bogus": True}}), encoding="utf-8")
    invalid = doctor.check_config(tmp_path, is_windows=False)
    assert len(invalid) == 1 and invalid[0].status == "error"

    cfg.write_text(json.dumps({"modules": {"issue": False}}), encoding="utf-8")
    win = doctor.check_config(tmp_path, is_windows=True)
    assert len(win) == 1 and win[0].status == "ok"
    assert "1/2 Windows-supported enabled (review)" in win[0].summary

    skipped = doctor.check_sync(tmp_path, node_path=None)
    assert skipped[0].status == "warn" and "Node.js" in skipped[0].summary
    missing_sync = doctor.check_sync(
        tmp_path / "absent-home", node_path="/usr/bin/node"
    )
    assert (
        missing_sync[0].status == "warn" and "does not exist" in missing_sync[0].summary
    )

    project_missing = doctor.check_sync(
        tmp_path, node_path="/usr/bin/node", project=tmp_path / "no-such-project"
    )
    assert len(project_missing) == 2
    assert project_missing[1].name == "project"
    assert project_missing[1].status == "error"
    assert "does not exist" in project_missing[1].summary

    project_file = tmp_path / "not-a-dir"
    project_file.write_text("x", encoding="utf-8")
    project_not_dir = doctor.check_sync(
        tmp_path, node_path="/usr/bin/node", project=project_file
    )
    assert project_not_dir[1].status == "error"
    assert "not a directory" in project_not_dir[1].summary


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX path resolution")
def test_posix_dotdot_with_missing_parent_not_collapsed(tmp_path: Path) -> None:
    existing_proj = tmp_path / "real-project"
    existing_proj.mkdir()
    missing_dotdot = tmp_path / "no-such-parent" / ".." / "real-project"
    collapsed_check = doctor.check_sync(
        tmp_path, node_path="/usr/bin/node", project=missing_dotdot
    )
    assert collapsed_check[1].status == "error"
    assert "does not exist" in collapsed_check[1].summary

    existing_home = tmp_path / "real-home"
    existing_home.mkdir()
    missing_home = tmp_path / "no-such-parent" / ".." / "real-home"
    proc = _run_cli(missing_home, "doctor", "--json")
    assert proc.returncode == 1
    parsed = json.loads(proc.stdout)
    assert parsed["home"] == str(missing_home)
    cfg_check = next(c for c in parsed["checks"] if c["section"] == "config")
    assert cfg_check["status"] == "error"
    assert "does not exist" in cfg_check["summary"]


def test_run_doctor_default_home_skips_second_expanduser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for key, value in home_env(str(tmp_path / "env-home")).items():
        monkeypatch.setenv(key, value)
    literal_home = Path("~/literal-home")
    monkeypatch.setattr(Path, "home", staticmethod(lambda: literal_home))
    monkeypatch.setattr(doctor, "check_runtimes", lambda: ([], None))
    monkeypatch.setattr(doctor, "check_helpers", lambda *_a, **_kw: [])
    monkeypatch.setattr(doctor, "check_agents", lambda *_a, **_kw: [])
    monkeypatch.setattr(doctor, "check_subscriptions", lambda *_a, **_kw: [])
    monkeypatch.setattr(doctor, "check_sync", lambda *_a, **_kw: [])

    report = doctor.run_doctor()
    assert report.home == str(tmp_path / "~/literal-home")

    explicit = doctor.run_doctor(home=Path("~/explicit-home"))
    assert explicit.home == str(tmp_path / "env-home" / "explicit-home")


def test_windows_path_parity_skips_cwd_and_accepts_cmd_wrappers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd_dir = tmp_path / "untrusted-cwd"
    cwd_dir.mkdir()
    decoy_node = _make_exec(cwd_dir / "node.exe", "decoy")
    _make_cmd_echo(cwd_dir / "node.cmd", "v99.0.0")

    good_bin = tmp_path / "good-bin"
    good_node_cmd = _make_cmd_echo(good_bin / "node.cmd", "v22.20.0")
    good_git_exe = _make_exec(good_bin / "git.exe", "git")

    monkeypatch.chdir(cwd_dir)
    monkeypatch.setenv("PATHEXT", ".COM;.EXE;.BAT;.CMD")

    assert find_command("node", path="", is_windows=True) is None
    assert find_command("node", path=".;relative-bin", is_windows=True) is None

    resolved_node = find_command("node", path=f".;{good_bin}", is_windows=True)
    assert resolved_node == str(good_node_cmd)
    assert resolved_node != str(decoy_node)
    assert find_command("node", path=f'"{good_bin}"', is_windows=True) == str(
        good_node_cmd
    )

    checks, usable_node = doctor.check_runtimes(is_windows=True, path=f".;{good_bin}")
    assert usable_node == str(good_node_cmd)
    by_name = {c.name: c for c in checks}
    assert by_name["node"].status == "ok"
    assert str(good_node_cmd) in by_name["node"].summary
    assert by_name["git"].status == "ok"
    assert by_name["git"].summary == str(good_git_exe)

    runtime_envs: list[dict[str, str]] = []
    real_run = subprocess.run

    def _capture_runtime_run(
        cmd: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        env = kwargs.get("env")
        assert isinstance(env, dict)
        runtime_envs.append(dict(env))
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", _capture_runtime_run)
    _, usable_node_hardened = doctor.check_runtimes(
        is_windows=True, path=f".;relative-bin;{good_bin}"
    )
    assert usable_node_hardened == str(good_node_cmd)
    assert len(runtime_envs) == 1
    assert runtime_envs[0]["PATH"] == str(good_bin)
    assert runtime_envs[0]["NoDefaultCurrentDirectoryInExePath"] == "1"
    monkeypatch.setattr(subprocess, "run", real_run)

    monkeypatch.setattr(platform_mod, "IS_WINDOWS", True)
    monkeypatch.setenv("PATH", f".;relative-bin;{good_bin}")
    captured_cmds: list[list[str]] = []
    captured_envs: list[dict[str, str]] = []

    def _fake_call(cmd: list[str], *, env: dict[str, str]) -> int:
        captured_cmds.append(list(cmd))
        captured_envs.append(dict(env))
        return 0

    monkeypatch.setattr(subprocess, "call", _fake_call)
    assert agentkit_cli._settings("check", ["global"]) == 0
    assert captured_cmds and captured_cmds[0][0] == str(good_node_cmd)
    assert captured_envs[0]["PATH"] == str(good_bin)
    assert captured_envs[0]["NoDefaultCurrentDirectoryInExePath"] == "1"

    sync_envs: list[dict[str, str]] = []

    def _fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        env = kwargs.get("env")
        assert isinstance(env, dict)
        sync_envs.append(dict(env))
        return subprocess.CompletedProcess(cmd, 0, stdout="In sync.\n", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    proj = tmp_path / "proj"
    proj.mkdir()
    sync_checks = doctor.check_sync(
        tmp_path, node_path=str(good_node_cmd), project=proj, is_windows=True
    )
    assert [c.status for c in sync_checks] == ["ok", "ok"]
    assert len(sync_envs) == 2
    for env in sync_envs:
        assert env["PATH"] == str(good_bin)
        assert env["NoDefaultCurrentDirectoryInExePath"] == "1"

    monkeypatch.setenv("PATH", ".")
    with pytest.raises(ValueError, match="install Node.js"):
        agentkit_cli._settings("check", ["global"])

    git_wrapper_dir = tmp_path / "git-wrapper-bin"
    _make_cmd_echo(git_wrapper_dir / "node.cmd", "v22.20.0")
    _make_exec(git_wrapper_dir / "git.cmd", "@echo off\r\n")
    wrapper_checks, _ = doctor.check_runtimes(
        is_windows=True, path=str(git_wrapper_dir)
    )
    wrapper_by_name = {c.name: c for c in wrapper_checks}
    assert wrapper_by_name["git"].status == "error"
    assert "git.exe" in wrapper_by_name["git"].summary

    monkeypatch.setenv("PATHEXT", ".CMD;.BAT")
    no_exe_pathext_checks, _ = doctor.check_runtimes(
        is_windows=True, path=str(good_bin)
    )
    no_exe_by_name = {c.name: c for c in no_exe_pathext_checks}
    assert no_exe_by_name["git"].status == "ok"
    assert no_exe_by_name["git"].summary == str(good_git_exe)


def test_check_helpers_and_agents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "AGENTKIT_HOOKS_RUNNER_BIN",
        "AGENTKIT_CLAUDE_BIN",
        "AGENTKIT_CODEX_BIN",
        "AGENTKIT_AGY_BIN",
    ):
        monkeypatch.delenv(var, raising=False)

    home = tmp_path / "home"
    home.mkdir()
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    fake_repo = tmp_path / "repo"

    win_helpers = doctor.check_helpers(
        home, is_windows=True, path=str(empty_bin), repo_root=fake_repo
    )
    assert len(win_helpers) == 1 and win_helpers[0].status == "ok"

    win_wrapper_dir = tmp_path / "win-wrappers"
    win_exe_dir = tmp_path / "win-exes"
    _make_exec(win_wrapper_dir / "claude.cmd")
    claude_exe = _make_exec(win_exe_dir / "claude.exe")
    _make_exec(win_wrapper_dir / "codex.cmd")
    monkeypatch.setenv("PATHEXT", ".CMD;.BAT")
    win_agents = {
        c.name: c
        for c in doctor.check_agents(
            is_windows=True, path=f"{win_wrapper_dir};{win_exe_dir}"
        )
    }
    assert win_agents["claude"].status == "ok"
    assert win_agents["claude"].summary == str(claude_exe)
    assert win_agents["codex"].status == "warn"
    assert "AGENTKIT_CODEX_BIN" in win_agents["codex"].summary
    assert win_agents["agy"].status == "warn"

    bad_win_override = _make_exec(tmp_path / "bad-codex.cmd")
    monkeypatch.setenv("AGENTKIT_CODEX_BIN", str(bad_win_override))
    override_agents = {
        c.name: c for c in doctor.check_agents(is_windows=True, path=str(win_exe_dir))
    }
    assert override_agents["codex"].status == "error"
    assert "requires .exe" in override_agents["codex"].summary
    monkeypatch.setenv("AGENTKIT_CODEX_BIN", f"{claude_exe} ")
    trailing_ws_win = {
        c.name: c for c in doctor.check_agents(is_windows=True, path=str(win_exe_dir))
    }
    assert trailing_ws_win["codex"].status == "error"
    monkeypatch.delenv("AGENTKIT_CODEX_BIN")

    if sys.platform == "win32":
        return

    missing_helpers = doctor.check_helpers(
        home, is_windows=False, path=str(empty_bin), repo_root=fake_repo
    )
    assert [c.name for c in missing_helpers] == [
        "agentkit-hooks-runner",
        "agentkit-t3-command-check",
    ]
    assert all(c.status == "warn" for c in missing_helpers)

    installed_runner = _make_exec(
        home / ".agentkit" / "hooks-runner" / "agentkit-hooks-runner"
    )
    checkout_t3 = _make_exec(
        fake_repo / "hooks-rs" / "target" / "release" / "agentkit-t3-command-check"
    )
    found_helpers = {
        c.name: c
        for c in doctor.check_helpers(
            home, is_windows=False, path=str(empty_bin), repo_root=fake_repo
        )
    }
    assert found_helpers["agentkit-hooks-runner"].status == "warn"
    assert str(installed_runner) in found_helpers["agentkit-hooks-runner"].summary
    assert found_helpers["agentkit-t3-command-check"].status == "ok"
    assert str(checkout_t3) in found_helpers["agentkit-t3-command-check"].summary

    path_runner = _make_exec(empty_bin / "agentkit-hooks-runner")
    on_path_helpers = {
        c.name: c
        for c in doctor.check_helpers(
            home, is_windows=False, path=str(empty_bin), repo_root=fake_repo
        )
    }
    assert on_path_helpers["agentkit-hooks-runner"].status == "ok"
    assert on_path_helpers["agentkit-hooks-runner"].summary == str(path_runner)

    monkeypatch.setenv("AGENTKIT_HOOKS_RUNNER_BIN", str(tmp_path / "missing-runner"))
    broken_override = {
        c.name: c
        for c in doctor.check_helpers(
            home, is_windows=False, path=str(empty_bin), repo_root=fake_repo
        )
    }
    assert broken_override["agentkit-hooks-runner"].status == "error"

    agent_bin = tmp_path / "agent-bin"
    claude_bin = _make_exec(agent_bin / "claude")
    codex_override = _make_exec(tmp_path / "custom-codex")
    monkeypatch.setenv("AGENTKIT_CODEX_BIN", str(codex_override))
    monkeypatch.setenv("AGENTKIT_AGY_BIN", str(tmp_path / "missing-agy"))

    agent_checks = {
        c.name: c for c in doctor.check_agents(is_windows=False, path=str(agent_bin))
    }
    assert agent_checks["claude"].status == "ok"
    assert agent_checks["claude"].summary == str(claude_bin)
    assert agent_checks["codex"].status == "warn"
    assert "not found on PATH for host runs" in agent_checks["codex"].summary
    assert agent_checks["agy"].status == "error"

    codex_path_bin = _make_exec(agent_bin / "codex")
    both_checks = {
        c.name: c for c in doctor.check_agents(is_windows=False, path=str(agent_bin))
    }
    assert both_checks["codex"].status == "ok"
    assert str(codex_path_bin) in both_checks["codex"].summary
    assert "AGENTKIT_CODEX_BIN" in both_checks["codex"].summary

    monkeypatch.setenv("AGENTKIT_CODEX_BIN", f"{codex_override} ")
    monkeypatch.setenv("AGENTKIT_CLAUDE_BIN", "   ")
    ws_checks = {
        c.name: c for c in doctor.check_agents(is_windows=False, path=str(agent_bin))
    }
    assert ws_checks["codex"].status == "error"
    assert ws_checks["claude"].status == "error"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX subscription store checks")
def test_check_subscriptions_readonly_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()

    assert doctor.check_subscriptions(home, is_windows=True)[0].status == "ok"
    assert (
        doctor.check_subscriptions(tmp_path / "absent", is_windows=False)[0].status
        == "warn"
    )

    clean = doctor.check_subscriptions(home, is_windows=False)
    assert clean[0].status == "ok" and clean[0].summary == "no saved scopes"
    assert list(home.iterdir()) == []

    subs_dir = home / ".agentkit" / "state" / "subscriptions"
    subs_dir.mkdir(parents=True)
    rule_file = home / "rule.md"
    rule_file.write_text("# Rule\n", encoding="utf-8")
    scope_file = subs_dir / "sid-a.json"
    scope_file.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": [str(rule_file)],
                "last_session_id": "sid-a",
                "updated_at": "2027-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    old_ts = 1_700_000_000
    os.utime(scope_file, (old_ts, old_ts))

    valid = doctor.check_subscriptions(home, is_windows=False)
    assert valid[0].status == "ok"
    assert "1 scope(s), 1 subscribed file(s)" == valid[0].summary
    st = scope_file.stat()
    assert stat.S_ISREG(st.st_mode) and int(st.st_mtime) == old_ts

    rule_file.unlink()
    missing_entry = doctor.check_subscriptions(home, is_windows=False)
    assert missing_entry[0].status == "warn"
    assert "1 missing subscribed file(s)" in missing_entry[0].summary
    assert str(rule_file) in missing_entry[0].detail

    (subs_dir / "broken.json").write_text("{bad json", encoding="utf-8")
    corrupt = doctor.check_subscriptions(home, is_windows=False)
    assert corrupt[0].status == "error"
    assert "1 corrupt scope file(s)" in corrupt[0].summary
    assert any("broken.json" in line for line in corrupt[0].detail)

    (subs_dir / "broken.json").unlink()
    link_target = tmp_path / "outside.json"
    link_target.write_text("{}", encoding="utf-8")
    (subs_dir / "sym.json").symlink_to(link_target)
    sym_check = doctor.check_subscriptions(home, is_windows=False)
    assert sym_check[0].status == "error"
    assert any("sym.json" in line for line in sym_check[0].detail)

    link_target.unlink()
    dangling_check = doctor.check_subscriptions(home, is_windows=False)
    assert dangling_check[0].status == "error"
    assert any("sym.json" in line for line in dangling_check[0].detail)
    (subs_dir / "sym.json").unlink()

    vanishing = subs_dir / "sid-vanish.json"
    vanishing.write_text("{}", encoding="utf-8")
    rule_file.write_text("# Rule\n", encoding="utf-8")
    orig_read = doctor._read_subscription_file

    def _racing_read(path: Path) -> bytes:
        if path == vanishing:
            vanishing.unlink()
        return orig_read(path)

    monkeypatch.setattr(doctor, "_read_subscription_file", _racing_read)
    raced = doctor.check_subscriptions(home, is_windows=False)
    assert raced[0].status == "ok"
    assert raced[0].summary == "1 scope(s), 1 subscribed file(s)"


def test_cli_lazy_readonly_and_broken_config(tmp_path: Path) -> None:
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
        env=_clean_env(tmp_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    data = json.loads(proc.stdout)
    assert "    doctor " in data["help"]
    assert "agentkit._doctor" not in data["loaded"]

    assert _run_cli(tmp_path, "doctor", "--help").returncode == 0
    assert _run_cli(tmp_path, "doctor", "--home", "").returncode == 2
    assert _run_cli(tmp_path, "doctor", "--project", "").returncode == 2

    empty_home = tmp_path / "readonly"
    empty_home.mkdir()
    ro = _run_cli(empty_home, "doctor", "--home", str(empty_home), "--json")
    assert ro.returncode in (0, 1)
    assert list(empty_home.iterdir()) == []

    broken_home = tmp_path / "broken"
    (broken_home / ".agentkit").mkdir(parents=True)
    (broken_home / ".agentkit" / "config.json").write_text("{broken", encoding="utf-8")
    broken_proc = _run_cli(broken_home, "doctor", "--json")
    assert broken_proc.returncode == 1
    parsed = json.loads(broken_proc.stdout)
    assert parsed["ok"] is False
    assert any(
        c["section"] == "config" and c["name"] == "modules" and c["status"] == "error"
        for c in parsed["checks"]
    )


@pytest.mark.skipif(
    sys.platform == "win32"
    or doctor.check_runtimes()[1] is None
    or not _has_hooks_runner(),
    reason="requires POSIX, node >= 22.18, and agentkit-hooks-runner",
)
def test_e2e_synced_home_and_project(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    (home / ".agents" / "skills" / "demo").mkdir(parents=True)
    (home / ".agents" / "skills" / "demo" / "SKILL.md").write_text(
        "# Demo\n", encoding="utf-8"
    )
    (home / ".agents" / "AGENTS.md").write_text("# Instructions\n", encoding="utf-8")

    project = tmp_path / "project"
    (project / ".agents" / "skills" / "proj-skill").mkdir(parents=True)
    (project / ".agents" / "skills" / "proj-skill" / "SKILL.md").write_text(
        "# Project Skill\n", encoding="utf-8"
    )
    (project / "AGENTS.md").write_text("# Project Rules\n", encoding="utf-8")

    before = _run_cli(home, "doctor", "--home", str(home), "--json")
    assert before.returncode == 1
    before_sync = next(
        c for c in json.loads(before.stdout)["checks"] if c["section"] == "sync"
    )
    assert before_sync["status"] == "error"
    assert before_sync["summary"] == "out of sync"

    synced = _run_cli(home, "sync", "global", "--home", str(home))
    assert synced.returncode == 0, synced.stdout + synced.stderr

    after = _run_cli(home, "doctor", "--home", str(home), "--json")
    after_data = json.loads(after.stdout)
    after_sync = next(c for c in after_data["checks"] if c["section"] == "sync")
    assert after_sync["status"] == "ok"
    sections = {c["section"] for c in after_data["checks"]}
    assert {
        "config",
        "runtimes",
        "helpers",
        "agents",
        "subscriptions",
        "sync",
    } <= sections

    proj_before = _run_cli(
        home, "doctor", "--home", str(home), "--project", str(project), "--json"
    )
    assert proj_before.returncode == 1
    proj_before_data = json.loads(proj_before.stdout)
    assert proj_before_data["project"] == str(project.resolve())
    proj_before_checks = {
        c["name"]: c for c in proj_before_data["checks"] if c["section"] == "sync"
    }
    assert proj_before_checks["global"]["status"] == "ok"
    assert proj_before_checks["project"]["status"] == "error"
    assert proj_before_checks["project"]["summary"] == "out of sync"

    synced_proj = _run_cli(home, "sync", "project", str(project), "--home", str(home))
    assert synced_proj.returncode == 0, synced_proj.stdout + synced_proj.stderr

    proj_after = _run_cli(
        home, "doctor", "--home", str(home), "--project", str(project), "--json"
    )
    proj_after_checks = {
        c["name"]: c
        for c in json.loads(proj_after.stdout)["checks"]
        if c["section"] == "sync"
    }
    assert proj_after_checks["global"]["status"] == "ok"
    assert proj_after_checks["project"]["status"] == "ok"

    text = _run_cli(home, "doctor", "--home", str(home), "--project", str(project))
    assert text.returncode == proj_after.returncode
    assert "project:" in text.stdout
    assert "[helpers]" in text.stdout and "[agents]" in text.stdout
    assert "[subscriptions]" in text.stdout and "[sync]" in text.stdout
    assert "Summary:" in text.stdout
    assert cli_main(["doctor", "--home", str(home)]) == after.returncode
