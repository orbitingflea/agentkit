"""Lazy-import regressions for agentkit._issue_tracker and agentkit.issue."""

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


def test_issue_tracker_exports_and_submodules_are_lazy_and_cached(
    tmp_path: Path,
) -> None:
    _probe(
        tmp_path,
        """
import sys
import agentkit._issue_tracker as tracker

expected_all = [
    'Issue',
    'IssueError',
    'IssueFolder',
    'IssueNotFoundError',
    'IssueServer',
    'IssueState',
    'IssueTracker',
    'ValidationError',
    'default_root',
    'format_issue',
    'open_tracker',
    'owner_url',
    'tracker_key',
]
expected_submodules = ['_client', '_folder', '_open', '_server', '_types']

assert tracker.__all__ == expected_all
assert set(expected_all) <= set(dir(tracker))
assert set(expected_submodules) <= set(dir(tracker))
assert not any(name.startswith('agentkit._issue_tracker.') for name in sys.modules)
assert not any(name.startswith('agentkit._store_access') for name in sys.modules)
assert 'http.server' not in sys.modules
assert 'http.client' not in sys.modules
assert not hasattr(tracker, 'no_such_symbol')

namespace = {}
for name in tracker.__all__:
    exec(f'from agentkit._issue_tracker import {name}', namespace)
    assert namespace[name] is vars(tracker)[name] is getattr(tracker, name)

for submod in expected_submodules:
    mod = getattr(tracker, submod)
    assert mod is sys.modules[f'agentkit._issue_tracker.{submod}']
    assert vars(tracker)[submod] is mod
""",
    )


def test_issue_cli_local_commands_skip_network_and_server_imports(
    tmp_path: Path,
) -> None:
    _probe(
        tmp_path,
        """
import sys
from agentkit.cli import main

heavy_network_and_server = {
    'agentkit._issue_tracker._client',
    'agentkit._issue_tracker._server',
    'agentkit._store_access',
    'agentkit._store_access._client',
    'agentkit._store_access._delta',
    'agentkit._store_access._http',
    'http.client',
    'http.server',
    'ssl',
    'email',
    'tomllib',
    'urllib.parse',
}

try:
    main(['issue', '--help'])
except SystemExit as exc:
    assert exc.code == 0
assert not heavy_network_and_server.intersection(sys.modules), (
    heavy_network_and_server.intersection(sys.modules)
)
assert not any(name.startswith('agentkit._issue_tracker') for name in sys.modules)

assert main(['issue', 'list']) == 0
assert not heavy_network_and_server.intersection(sys.modules), (
    heavy_network_and_server.intersection(sys.modules)
)
assert 'agentkit.agent' not in sys.modules
assert 'agentkit.agent._file_lock' not in sys.modules

assert (
    main(
        [
            'issue',
            'create',
            '--repo',
            'acme/app',
            '--title',
            'Slow startup',
            '--body',
            'Details',
        ]
    )
    == 0
)
assert main(['issue', 'show', 'i-1']) == 0
assert main(['issue', 'update', 'i-1', '--title', 'Fast startup']) == 0
assert main(['issue', 'close', 'i-1']) == 0
assert main(['issue', 'list', '--state', 'all']) == 0
assert not heavy_network_and_server.intersection(sys.modules), (
    heavy_network_and_server.intersection(sys.modules)
)
""",
    )


def test_tracker_key_and_monkeypatch_open_base_dir_work_lazily(
    tmp_path: Path,
) -> None:
    _probe(
        tmp_path,
        """
import sys
from pathlib import Path
import pytest
import agentkit._issue_tracker as tracker

target = Path(sys.argv[1])
assert 'agentkit._issue_tracker._open' not in sys.modules

mp = pytest.MonkeyPatch()
try:
    mp.setattr('agentkit._issue_tracker._open._base_dir', lambda *_: target)
    active = tracker.open_tracker()
    assert isinstance(active, tracker.IssueFolder)
    assert active.root == target
    assert tracker.tracker_key(active) == target.resolve().as_uri()
    assert 'agentkit._issue_tracker._client' not in sys.modules
    assert 'agentkit._issue_tracker._server' not in sys.modules
    assert 'http.client' not in sys.modules
    assert 'http.server' not in sys.modules
finally:
    mp.undo()
""",
        str(tmp_path / "custom-issues"),
    )


def test_remote_tracker_init_defers_http_client_until_request(tmp_path: Path) -> None:
    _probe(
        tmp_path,
        """
import sys
from agentkit._issue_tracker import tracker_key
from agentkit._issue_tracker._client import RemoteTracker

remote = RemoteTracker('http://owner.invalid:8767')
assert tracker_key(remote) == 'http://owner.invalid:8767'
assert 'http.client' not in sys.modules
assert 'http.server' not in sys.modules
assert 'ssl' not in sys.modules
assert 'agentkit._store_access._client' not in sys.modules
assert 'agentkit._store_access._delta' not in sys.modules
""",
    )


@pytest.mark.skipif(shutil.which("pyrefly") is None, reason="pyrefly not installed")
def test_unknown_exports_are_static_errors(tmp_path: Path) -> None:
    bad = tmp_path / "bad_issue_attr.py"
    bad.write_text(
        "import agentkit._issue_tracker\nx = agentkit._issue_tracker.no_such_symbol\n",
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
