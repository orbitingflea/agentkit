"""Public imports and CLI startup in fresh interpreters."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import get_type_hints

import pytest

from agentkit.agent import RunnerKind
from agentkit.doc import PatrolConfig
from tests.doc.conftest import commit, init_repo

SRC = Path(__file__).resolve().parents[2] / "src"


def _probe(home: Path, code: str, *args: str) -> None:
    env = {**os.environ, "HOME": str(home), "PYTHONPATH": str(SRC)}
    env.pop("AGENT_LAUNCH_HOOK", None)
    result = subprocess.run(
        [sys.executable, "-c", code, *args],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_public_exports_are_discoverable_and_cached(tmp_path: Path) -> None:
    _probe(
        tmp_path,
        """
import sys
import agentkit.doc as doc

assert doc.__all__ == '''
ENV_CONFIG ENV_STATE_DIR ORGANIZER_ENV_VAR CheckIssue CommitSummary ConfigError
DocConfig DocError DocState InitResult PatrolConfig PatrolRunResult RepoCheckResult
RepoConfig RepoState RepoStatus SyncResult build_incremental_prompt build_refresh_prompt
check_page check_repo collect_unconfirmed_diff default_config_path default_state_dir
discover_folders ensure_private_remote init_repo inspect_repo_status
list_folder_markdown_files list_markdown_files load_config load_state normalize_folder
record_folder_visit run_patrol_incremental run_patrol_refresh select_global_oldest_unvisited
select_oldest_unvisited set_checkpoint set_checkpoints sync_repo
'''.split()
assert set(doc.__all__) <= set(dir(doc))
assert not any(name.startswith('agentkit.doc.') for name in sys.modules)
assert not hasattr(doc, 'no_such_symbol')
namespace = {}
for name in doc.__all__:
    exec(f'from agentkit.doc import {name}', namespace)
    assert namespace[name] is vars(doc)[name] is getattr(doc, name)
""",
    )


def test_patrol_runner_type_is_available_at_runtime() -> None:
    assert get_type_hints(PatrolConfig)["runner"] is RunnerKind


@pytest.mark.skipif(shutil.which("pyrefly") is None, reason="pyrefly not installed")
def test_unknown_export_is_a_static_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad_attr.py"
    bad.write_text("import agentkit.doc\nx = agentkit.doc.no_such_symbol\n")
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


@pytest.mark.parametrize("cmd", ["--help", "status", "check", "sync"])
def test_local_commands_skip_unneeded_imports(tmp_path: Path, cmd: str) -> None:
    repo = tmp_path / "docs"
    init_repo(repo)
    commit(repo, "index.md", "", "Add index")
    config = tmp_path / "config.toml"
    config.write_text(f'[repos.docs]\npath = "{repo}"\n')
    _probe(
        tmp_path,
        """
import sys
from agentkit.cli import main

cmd = sys.argv[1]
try:
    raise SystemExit(main(['doc', *sys.argv[1:]]))
finally:
    skipped = {'agentkit.doc._patrol', 'agentkit.agent._launch', 'agentkit.doc._init',
               'urllib.request', 'http.client'}
    if cmd == '--help':
        skipped.update({'agentkit.doc._config', 'agentkit.doc._git', 'agentkit.doc._state'})
    if cmd != 'check':
        skipped.add('agentkit.doc._check')
    if cmd != 'sync':
        skipped.add('agentkit.doc._sync')
    assert not skipped.intersection(sys.modules), skipped.intersection(sys.modules)
""",
        cmd,
        "--config",
        str(config),
        "--state-dir",
        str(tmp_path / "state"),
    )


def test_patrol_incremental_skips_heavy_imports(tmp_path: Path) -> None:
    repo = tmp_path / "docs"
    init_repo(repo)
    sha = commit(repo, "index.md", "# Docs\n", "Add index")
    config = tmp_path / "config.toml"
    config.write_text(f'[repos.docs]\npath = "{repo}"\n')
    idle_state = tmp_path / "state_idle"
    idle_state.mkdir()
    (idle_state / "state.json").write_text(
        f'{{"version": 1, "repos": {{"docs": {{"checkpoint": "{sha}", "folder_visits": {{}}}}}}}}',
        encoding="utf-8",
    )

    _probe(
        tmp_path,
        """
import sys
from agentkit.cli import main

rc = main(['doc', 'patrol', 'incremental', '--config', sys.argv[1], '--state-dir', sys.argv[2]])
assert rc == 0
skipped = {
    'agentkit.agent._launch',
    'agentkit.agent._host',
    'agentkit.agent._sandbox',
    'agentkit._markdown',
    'importlib.resources',
    'http.client',
    'http.server',
}
assert not skipped.intersection(sys.modules), skipped.intersection(sys.modules)
""",
        str(config),
        str(idle_state),
    )

    _probe(
        tmp_path,
        """
import sys
from agentkit.cli import main

rc = main(['doc', 'patrol', 'incremental', '--dry-run', '--config', sys.argv[1], '--state-dir', sys.argv[2]])
assert rc == 0
skipped = {
    'agentkit.agent._launch',
    'agentkit.agent._host',
    'agentkit.agent._sandbox',
    'http.client',
    'http.server',
}
assert not skipped.intersection(sys.modules), skipped.intersection(sys.modules)
""",
        str(config),
        str(tmp_path / "state_empty"),
    )
