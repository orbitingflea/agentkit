"""Tests for agentkit doctor."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agentkit import _doctor as doctor
from agentkit.agent._platform import home_env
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

    skipped = doctor.check_sync(tmp_path, default_home=tmp_path, node_path=None)
    assert skipped[0].status == "warn" and "Node.js" in skipped[0].summary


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
def test_e2e_synced_home(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    (home / ".agents" / "skills" / "demo").mkdir(parents=True)
    (home / ".agents" / "skills" / "demo" / "SKILL.md").write_text(
        "# Demo\n", encoding="utf-8"
    )
    (home / ".agents" / "AGENTS.md").write_text("# Instructions\n", encoding="utf-8")

    before = _run_cli(home, "doctor", "--home", str(home), "--json")
    assert before.returncode == 1
    before_sync = next(
        c for c in json.loads(before.stdout)["checks"] if c["section"] == "sync"
    )
    assert before_sync["status"] == "error"
    assert before_sync["hint"] == "run: agentkit sync global"

    other = _run_cli(tmp_path, "doctor", "--home", str(home), "--json")
    other_sync = next(
        c for c in json.loads(other.stdout)["checks"] if c["section"] == "sync"
    )
    assert "--home" in (other_sync["hint"] or "")

    synced = _run_cli(home, "sync", "global", "--home", str(home))
    assert synced.returncode == 0, synced.stdout + synced.stderr

    after = _run_cli(home, "doctor", "--home", str(home), "--json")
    after_sync = next(
        c for c in json.loads(after.stdout)["checks"] if c["section"] == "sync"
    )
    assert after_sync["status"] == "ok"

    text = _run_cli(home, "doctor", "--home", str(home))
    assert text.returncode == after.returncode
    assert "[sync]" in text.stdout and "Summary:" in text.stdout
    assert cli_main(["doctor", "--home", str(home)]) == after.returncode
