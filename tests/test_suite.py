from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agentkit.modules import MODULES, enabled, helper_config, is_background_command


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    for name in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".agentkit").mkdir()
    return tmp_path


def switch(home: Path, **values: object) -> None:
    (home / ".agentkit/config.json").write_text(json.dumps({"modules": values}))


def cli(*args: str, code: int = 0) -> str:
    result = subprocess.run(
        [sys.executable, "-m", "agentkit", *args],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == code, result.stdout + result.stderr
    return result.stdout + result.stderr


def test_task_round_trip(home: Path) -> None:
    task = cli("task", "create", "--title", "Sample", "--overview", "Example").strip()
    assert cli("task", "list").strip() == f"{task}  todo  Sample"
    skill = cli("task", "render-skill", "--local", "Local")
    assert "`agentkit task --help`" in skill
    switch(home, task=False)
    assert "task is disabled" in cli("task", "list", code=2)
    switch(home, task=True)
    assert "Example" in cli("task", "show", task)


def test_module_switches(home: Path) -> None:
    help_text = cli("--help")
    for module in MODULES:
        assert f"    {module} " in help_text
        assert "usage:" in cli(module, "--help").lower()
    switch(home, **dict.fromkeys(MODULES, False))
    minimal = cli("--help")
    for module in MODULES:
        assert f"    {module} " not in minimal
        assert "disabled" in cli(module, "--help", code=2)
    assert "agentkit run" in cli("run", "--help")


@pytest.mark.parametrize("values", [{"task": "false"}, {"typo": False}])
def test_bad_switches(home: Path, values: dict[str, object]) -> None:
    switch(home, **values)
    assert "invalid module switch" in cli("task", "list", code=2)
    if os.environ.get("AGENTKIT_HOOKS_RUNNER_BIN") and shutil.which("node"):
        assert "invalid module switch" in cli("sync", code=1)
        assert "invalid module switch" in cli("hooks", "check", code=1)
    assert not (home / ".agents").exists()


def test_settings_link_to_nothing(home: Path) -> None:
    (home / ".agentkit/config.json").symlink_to(home / "gone.json")
    assert "a link to nothing" in cli("task", "list", code=2)


def test_disabled_background_work_is_idle(home: Path) -> None:
    switch(home, helper=False, memory=False, doc=False)
    assert cli("helper", "sweep") == ""
    assert cli("helper", "run", str(home / "root")) == ""
    assert cli("doc", "patrol", "incremental") == ""
    assert cli("doc", "patrol", "refresh") == ""
    assert cli("doc", "sync") == ""
    cfg = home / "doc.toml"
    state = home / "state"
    assert (
        cli(
            "doc",
            "--config",
            str(cfg),
            "--state-dir",
            str(state),
            "patrol",
            "incremental",
        )
        == ""
    )
    assert cli("doc", f"--config={cfg}", f"--state-dir={state}", "sync") == ""
    assert cli("memory", "drain", "--all") == ""
    assert cli("memory", "drain", "--state-dir", str(state), "--all") == ""
    assert (
        cli("memory", "compact", "--pool=local", "--mode=auto", "--enforce-min-gap")
        == ""
    )
    assert cli("memory", "hook", "agentkit") == ""
    env = {**os.environ, "HOME": str(home)}
    for cmd in (
        [
            sys.executable,
            "-m",
            "agentkit.doc",
            "patrol",
            "incremental",
            "--state-dir",
            str(state),
        ],
        [sys.executable, "-m", "agentkit", "helper", "run", str(home / "root")],
    ):
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0 and proc.stdout == "" and proc.stderr == ""
    assert not state.exists()
    assert not (home / ".local").exists()
    assert "helper is disabled" in cli("helper", "--help", code=2)
    assert "doc is disabled" in cli("doc", "status", code=2)
    assert "doc is disabled" in cli("doc", "--config", "sync", "status", code=2)
    assert "doc is disabled" in cli(
        "doc", "--config", str(cfg), "patrol", "--help", code=2
    )
    assert "doc is disabled" in cli("doc", "patrol", "--help", code=2)
    assert is_background_command("doc", ["--config"]) is False
    assert is_background_command("doc", ["--state-dir", str(state), "sync"]) is True
    assert is_background_command("doc", ["--config", "patrol", "status"]) is False
    assert is_background_command("helper", ["--config", str(cfg), "sweep"]) is False
    assert "memory is disabled" in cli("memory", "list", code=2)
    assert "memory is disabled" in cli("memory", "drain", "--help", code=2)


def test_helpers_follow_the_module_switch(home: Path) -> None:
    config = {
        "plugin": {
            "local": {"entry": "local.helper_plugin"},
            "tracker": {"entry": "agentkit.task.helper_plugin"},
            "notes": {"entry": "agentkit.memory.helper_plugin"},
        },
        "mcp": {
            "tracker": {"command": ["agentkit", "task", "state-mcp"]},
            "absolute": {"command": ["/opt/bin/agentkit", "task", "state-mcp"]},
            "local": {"command": ["my-agentkit", "task"]},
        },
    }
    switch(home, task=False)
    filtered = helper_config(config, enabled(home))
    assert set(filtered["plugin"]) == {"local", "notes"}
    assert set(filtered["mcp"]) == {"local"}
    switch(home, task=True)
    assert helper_config(config, enabled(home)) == config


@pytest.mark.skipif(
    not os.environ.get("AGENTKIT_HOOKS_RUNNER_BIN") or not shutil.which("node"),
    reason="requires native runner and Node",
)
@pytest.mark.parametrize(
    "flag",
    [
        ["--home", "alias/../target"],
        ["--home=~/alias/../target"],
    ],
)
def test_settings_and_hooks_resolve_the_same_home(
    home: Path, monkeypatch: pytest.MonkeyPatch, flag: list[str]
) -> None:
    monkeypatch.chdir(home)
    physical = home / "homes/target"
    other = home / "target"
    for folder in (physical, other):
        (folder / ".claude").mkdir(parents=True)
        (folder / ".agents").mkdir()
        (folder / ".agentkit").mkdir()
        (folder / ".agents/AGENTS.md").write_text("shared")
    (home / "homes/work").mkdir()
    (home / "alias").symlink_to(home / "homes/work")
    switch(physical, memory=False, helper=False)
    switch(other, task=False)
    before = set(other.rglob("*"))
    cli("sync", *flag)
    assert "In sync" in cli("check", *flag)
    assert "No problem found" in cli("hooks", *flag, "check")
    assert "Nothing to change" in cli("hooks", *flag, "setup")
    assert set(other.rglob("*")) == before
    assert (physical / ".agents/skills/agentkit-task/SKILL.md").is_file()
    assert not (physical / ".agents/skills/agentkit-memory").exists()
    runner = physical / ".agentkit/hooks-runner/agentkit-hooks-runner"
    raw = subprocess.check_output([runner, *flag, "inspect", "--json", "--user"])
    assert not json.loads(raw)["user"]["rules"]
    cli("hooks", *flag, "teardown")
    assert set(other.rglob("*")) == before


@pytest.mark.skipif(
    not os.environ.get("AGENTKIT_HOOKS_RUNNER_BIN") or not shutil.which("node"),
    reason="requires native runner and Node",
)
def test_settings_round_trip(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(home)
    bin_dir = Path(os.environ["AGENTKIT_HOOKS_RUNNER_BIN"]).parent
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    assert "Usage: agentkit <sync|check>" in cli("sync", "--help")
    assert "--home is given twice" in cli("sync", "--home", "a", "--home", "b", code=2)
    target = home / "--demo"
    (target / ".claude").mkdir(parents=True)
    (target / ".agents").mkdir()
    (target / ".agents/AGENTS.md").write_text("isolated instructions")
    cli("sync", "--home", "./--demo")
    assert "In sync" in cli("check", "--home=./--demo")
    assert (target / ".claude/CLAUDE.md").is_file()
    assert not (home / ".agents").exists()

    for folder in (".claude", ".codex", ".gemini"):
        (home / folder).mkdir()
    skills = home / ".agents/skills"
    personal = skills / "local/SKILL.md"
    personal.parent.mkdir(parents=True)
    personal.write_text("own skill")
    (home / ".agents/AGENTS.md").write_text("own instructions")
    runner = home / ".agentkit/hooks-runner/agentkit-hooks-runner"

    def hook_names() -> set[str]:
        raw = subprocess.check_output(
            [runner, "--home", home, "inspect", "--json", "--user"]
        )
        return {r["name"] for r in json.loads(raw)["user"]["rules"]}

    cli("sync")
    original = hook_names()
    assert {
        "agentkit-helper",
        "agentkit-memory-lifecycle",
        "agentkit-memory-write-guard",
    } <= original
    for module in ("task", "memory", "doc"):
        assert (skills / f"agentkit-{module}/SKILL.md").is_file()
    switch(home, task=False, memory=False, helper=False, doc=False)
    cli("check", "--home=~", code=1)
    assert not hook_names()
    cli("sync", "--home", "~")
    assert not hook_names()
    assert {p.name for p in skills.iterdir()} == {"local", "unify-agent-config"}
    assert personal.read_text() == "own skill"
    switch(home)
    cli("sync")
    assert hook_names() == original
    assert "Nothing to change" in cli("sync")
    assert "In sync" in cli("check")
