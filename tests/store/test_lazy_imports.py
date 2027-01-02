"""Lazy-import regressions for agentkit.store, agentkit._store_access, and store CLI."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agentkit.agent import SESSION_VIEWS
from agentkit.store import _cli as store_cli

SRC = Path(__file__).resolve().parents[2] / "src"


def _probe(home: Path, code: str, *args: str) -> None:
    env = {**os.environ, "HOME": str(home), "PYTHONPATH": str(SRC)}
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


def test_store_exports_and_private_submodules_are_lazy_and_cached(
    tmp_path: Path,
) -> None:
    _probe(
        tmp_path,
        """
import sys
import agentkit.store as store

expected_all = '''
JSONL_TRANSCRIPT_CONTENT_TYPE T3_ARCHIVE_CONTENT_TYPE T3_TRANSCRIPT_CONTENT_TYPE
AliasConflictError Artifact ArtifactNotFoundError ArtifactOwnershipError
LocalStore ResticArchive StoreClient StoreError StoreHttpError StoreServer
StoreValidationError SyncResult authenticate decode_stored_transcript
default_client_config_path fetch_session_excerpt fetch_transcript_view
issue_token list_tokens load_client_config private_file_lock
resolve_client_config revoke_token serve upload_session validate_alias
write_client_config write_private_json
'''.split()
expected_submodules = ['_archive', '_export', '_server', '_storage', '_sync']

assert store.__all__ == expected_all
assert set(expected_all) <= set(dir(store))
assert set(expected_submodules) <= set(dir(store))
assert not any(name.startswith('agentkit.store.') for name in sys.modules)
assert not any(name.startswith('agentkit._store_access') for name in sys.modules)
assert 'agentkit.agent' not in sys.modules
assert not hasattr(store, 'no_such_symbol')

namespace = {}
for name in store.__all__:
    exec(f'from agentkit.store import {name}', namespace)
    assert namespace[name] is vars(store)[name] is getattr(store, name)

for submod in expected_submodules:
    mod = getattr(store, submod)
    assert mod is sys.modules[f'agentkit.store.{submod}']
    assert vars(store)[submod] is mod
""",
    )


def test_store_access_exports_and_private_submodules_are_lazy_and_cached(
    tmp_path: Path,
) -> None:
    _probe(
        tmp_path,
        """
import sys
import agentkit._store_access as store_access

expected_all = [
    'StoreClient',
    'StoreError',
    'StoreHttpError',
    'StoreValidationError',
    'TokenHTTPServer',
    'TokenRequestHandler',
    'resolve_client_config',
    'validate_client_url',
]
expected_submodules = [
    '_client',
    '_core',
    '_delta',
    '_http',
    '_sessions',
    '_tokens',
    '_transcript',
    '_types',
]

assert store_access.__all__ == expected_all
assert set(expected_all) <= set(dir(store_access))
assert set(expected_submodules) <= set(dir(store_access))
assert not any(name.startswith('agentkit._store_access.') for name in sys.modules)
assert 'agentkit.agent' not in sys.modules
assert not hasattr(store_access, 'no_such_symbol')

namespace = {}
for name in store_access.__all__:
    exec(f'from agentkit._store_access import {name}', namespace)
    assert namespace[name] is vars(store_access)[name] is getattr(store_access, name)

for submod in expected_submodules:
    mod = getattr(store_access, submod)
    assert mod is sys.modules[f'agentkit._store_access.{submod}']
    assert vars(store_access)[submod] is mod
""",
    )


def test_store_cli_help_and_token_commands_skip_heavy_imports(tmp_path: Path) -> None:
    tokens = tmp_path / "tokens.json"
    _probe(
        tmp_path,
        """
import sys
from agentkit.cli import main

tokens_path = sys.argv[1]
heavy = {
    'agentkit.agent',
    'agentkit._store_access._client',
    'agentkit._store_access._http',
    'agentkit._store_access._sessions',
    'agentkit._store_access._transcript',
    'agentkit.store._archive',
    'agentkit.store._server',
    'agentkit.store._storage',
    'http.server',
    'http.client',
    'sqlite3',
    'ssl',
    'concurrent.futures',
}

try:
    main(['store', '--help'])
except SystemExit as exc:
    assert exc.code == 0
assert not heavy.intersection(sys.modules), heavy.intersection(sys.modules)
assert 'agentkit._store_access._tokens' not in sys.modules
assert 'agentkit._store_access._types' not in sys.modules

assert main(['store', 'token', 'issue', 'alice', '--tokens', tokens_path]) == 0
assert main(['store', 'token', 'list', '--tokens', tokens_path]) == 0
assert not heavy.intersection(sys.modules), heavy.intersection(sys.modules)
""",
        str(tokens),
    )


def test_cli_session_views_match_agent_constant() -> None:
    assert set(store_cli._SESSION_VIEWS) == set(SESSION_VIEWS)


def test_store_access_sessions_import_skips_http_server(tmp_path: Path) -> None:
    _probe(
        tmp_path,
        """
import sys
from agentkit._store_access import _sessions
from agentkit.store import _cli

assert _sessions is sys.modules['agentkit._store_access._sessions']
assert _cli is sys.modules['agentkit.store._cli']
assert 'http.server' not in sys.modules
assert 'agentkit._store_access._http' not in sys.modules
""",
    )


def test_cli_view_catches_agent_error_and_returns_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from agentkit._store_access import _client, _transcript
    from agentkit.agent import AgentKitAgentError

    monkeypatch.setattr(_client.StoreClient, "from_config", lambda _cfg: object())

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise AgentKitAgentError("bad transcript")

    monkeypatch.setattr(_transcript, "fetch_transcript_view", _boom)

    code = store_cli.main(["view", "--alias", "t3:thr-1"])
    assert code == 1
    assert "agentkit store: bad transcript" in capsys.readouterr().err


def test_cli_serve_defaults_and_preserves_zero_max_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from agentkit.store import _server

    seen: list[int] = []

    class _DummyServer:
        def serve_until_stopped(self) -> None:
            pass

    def _fake_serve(**kwargs: object) -> _DummyServer:
        assert isinstance(kwargs["max_bytes"], int)
        seen.append(kwargs["max_bytes"])
        return _DummyServer()

    monkeypatch.setattr(_server, "serve", _fake_serve)
    base = ["serve", "--data-dir", str(tmp_path), "--tokens", str(tmp_path / "t.json")]
    assert store_cli.main(base) == 0
    assert store_cli.main([*base, "--max-bytes", "0"]) == 0
    assert seen == [_server.DEFAULT_MAX_BYTES, 0]


@pytest.mark.skipif(shutil.which("pyrefly") is None, reason="pyrefly not installed")
def test_unknown_exports_are_static_errors(tmp_path: Path) -> None:
    bad = tmp_path / "bad_store_attr.py"
    bad.write_text(
        "import agentkit.store\n"
        "import agentkit._store_access\n"
        "x = agentkit.store.no_such_symbol\n"
        "y = agentkit._store_access.no_such_symbol\n",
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
