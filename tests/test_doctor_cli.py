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
    env = _clean_env({"HOME": str(home), **(extra_env or {})})
    return subprocess.run(
        [sys.executable, "-m", "agentkit", *args],
        stdin=subprocess.DEVNULL,
        env=env,
        capture_output=True,
        text=True,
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
        env=_clean_env({"HOME": str(tmp_path)}),
        capture_output=True,
        text=True,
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
    shutil.which("node") is None or resolve_hooks_runner_source()[0] is None,
    reason="requires node and agentkit-hooks-runner",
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
