"""Lazy-import regressions for agentkit.task and agentkit task CLI."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"


def _probe(home: Path, code: str, *args: str) -> None:
    env = {
        **os.environ,
        "HOME": str(home),
        "USERPROFILE": str(home),
        "XDG_DATA_HOME": str(home / "data"),
        "XDG_CONFIG_HOME": str(home / "config"),
        "PYTHONPATH": str(SRC),
    }
    env.pop("AGENT_LAUNCH_HOOK", None)
    env.pop("AGENTKIT_LAUNCH_HOOK", None)
    result = subprocess.run(
        [sys.executable, "-c", code, *args],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_task_exports_and_submodules_are_lazy_and_cached(tmp_path: Path) -> None:
    _probe(
        tmp_path,
        """
import sys
import agentkit.task as task_pkg

expected_all = [
    'MAX_ASK_CHARS',
    'MAX_BODY_CHARS',
    'MAX_OVERVIEW_CHARS',
    'MAX_STATUS_CHARS',
    'MAX_TITLE_CHARS',
    'STATUS_PRIORITY',
    'AgentKitTaskError',
    'ConflictError',
    'Task',
    'TaskEvent',
    'TaskNotFoundError',
    'TaskStore',
    'TaskWatcher',
    'ValidationError',
    'default_root',
    'rollup_thread_statuses',
    'should_notify',
    'watch_tasks',
    'watch_thread_rollup',
]
expected_submodules = [
    '_cli',
    '_format',
    '_fs',
    '_mcp',
    '_skill',
    '_store',
    '_types',
    '_watch',
    'helper_plugin',
]

assert task_pkg.__all__ == expected_all
assert set(expected_all) <= set(dir(task_pkg))
assert set(expected_submodules) <= set(dir(task_pkg))
assert not any(name.startswith('agentkit.task.') for name in sys.modules)
for mod_name in (
    'dataclasses',
    'secrets',
    'threading',
    'importlib.resources',
    'agentkit._mcp',
    'agentkit._markdown',
):
    assert mod_name not in sys.modules, mod_name
assert not hasattr(task_pkg, 'no_such_symbol')

namespace = {}
for name in task_pkg.__all__:
    exec(f'from agentkit.task import {name}', namespace)
    assert namespace[name] is vars(task_pkg)[name] is getattr(task_pkg, name)

for submod in expected_submodules:
    mod = getattr(task_pkg, submod)
    assert mod is sys.modules[f'agentkit.task.{submod}']
    assert vars(task_pkg)[submod] is mod
""",
    )


def test_task_cli_routine_commands_skip_heavy_imports(tmp_path: Path) -> None:
    task_root = tmp_path / "tasks"
    task_root.mkdir()
    (task_root / "t-1.md").write_text(
        "---\n"
        "id: t-1\n"
        "title: Sample\n"
        "overview: Overview.\n"
        "state: todo\n"
        'created_at: "2026-12-01T00:00:00.000000Z"\n'
        'updated_at: "2026-12-01T00:00:00.000000Z"\n'
        "revision: 1\n"
        "---\n"
        "Body.\n",
        encoding="utf-8",
    )
    _probe(
        tmp_path,
        """
import sys
from agentkit.cli import main

root = sys.argv[1]
never_for_routine = {
    'agentkit.task._watch',
    'agentkit.task._mcp',
    'agentkit.task._skill',
    'agentkit.task.helper_plugin',
    'agentkit._mcp',
    'threading',
    'secrets',
    'importlib.resources',
}
never_for_help = never_for_routine | {
    'agentkit.task._types',
    'agentkit.task._store',
    'agentkit.task._format',
    'agentkit.task._fs',
    'agentkit._markdown',
    'dataclasses',
    'fcntl',
}

try:
    main(['task', '--help'])
except SystemExit as exc:
    assert exc.code == 0
assert not never_for_help.intersection(sys.modules), (
    never_for_help.intersection(sys.modules)
)

assert main(['task', '--root', root, 'list']) == 0
assert main(['task', '--root', root, 'show', 't-1', '--json']) == 0
for forbidden in never_for_routine | {'agentkit._markdown', 'fcntl'}:
    assert forbidden not in sys.modules, forbidden

assert main(['task', '--root', root, 'show', 't-1']) == 0
assert not (never_for_routine | {'fcntl'}).intersection(sys.modules), (
    (never_for_routine | {'fcntl'}).intersection(sys.modules)
)

assert (
    main(
        [
            'task',
            '--root',
            root,
            'create',
            '--title',
            'Second',
            '--overview',
            'Two.',
        ]
    )
    == 0
)
assert main(['task', '--root', root, 'update', 't-2', '--status', 'active']) == 0
assert main(['task', '--root', root, 'delete', 't-2']) == 0
assert not never_for_routine.intersection(sys.modules), (
    never_for_routine.intersection(sys.modules)
)
""",
        str(task_root),
    )


def test_cli_states_match_types_states() -> None:
    from agentkit.task._cli import _STATES
    from agentkit.task._types import STATES

    assert _STATES == STATES


def test_cli_serve_state_mcp_monkeypatch_is_lazy(tmp_path: Path) -> None:
    _probe(
        tmp_path,
        """
import sys
from pathlib import Path
import pytest
from agentkit.task._cli import main

root = Path(sys.argv[1])
seen = []

def fake_serve(path: Path) -> None:
    seen.append(path)
    raise KeyboardInterrupt

mp = pytest.MonkeyPatch()
try:
    mp.setattr('agentkit.task._cli.serve_state_mcp', fake_serve)
    assert main(['state-mcp', '--root', str(root)]) == 0
    assert seen == [root]
    assert 'agentkit.task._mcp' not in sys.modules
    assert 'agentkit._mcp' not in sys.modules
finally:
    mp.undo()
""",
        str(tmp_path / "tasks"),
    )


@pytest.mark.skipif(shutil.which("pyrefly") is None, reason="pyrefly not installed")
def test_unknown_exports_are_static_errors(tmp_path: Path) -> None:
    bad = tmp_path / "bad_task_attr.py"
    bad.write_text(
        "import agentkit.task\nx = agentkit.task.no_such_symbol\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            "pyrefly",
            "check",
            "--preset",
            "default",
            "--python-interpreter-path",
            sys.executable,
            "--search-path",
            str(SRC),
            str(bad),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "missing-attribute" in result.stdout + result.stderr
