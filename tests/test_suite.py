from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agentkit.modules import MODULES, enabled, helper_config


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
    assert "invalid module switch" in cli("sync", code=2)
    assert not (home / ".agents").exists()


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
def test_settings_round_trip(home: Path) -> None:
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
    for module in ("task", "memory"):
        assert (skills / f"agentkit-{module}/SKILL.md").is_file()
    switch(home, task=False, memory=False, helper=False)
    cli("check", code=1)
    assert hook_names() == original
    cli("sync")
    assert not hook_names()
    assert {p.name for p in skills.iterdir()} == {"local", "unify-agent-config"}
    assert personal.read_text() == "own skill"
    switch(home)
    cli("sync")
    assert hook_names() == original
    assert "Nothing to change" in cli("sync")
    assert "In sync" in cli("check")
