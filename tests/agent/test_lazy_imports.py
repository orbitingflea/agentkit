"""Regression tests for lazy `agentkit.agent` re-exports and fast CLI startup paths."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fakes import REPO_ROOT
from fakes import sub_ev as _ev

import agentkit.agent

SRC = REPO_ROOT / "src"

_FORBIDDEN_FAST_MODULES = (
    "agentkit.agent._launch",
    "agentkit.agent._host",
    "agentkit.agent._sandbox",
    "agentkit.agent._store",
    "agentkit.agent._session_export",
    "agentkit.agent._view",
    "agentkit.agent._view_archive",
    "agentkit.agent._view_decode",
    "agentkit.agent._sub_nudge",
    "sqlite3",
    "subprocess",
)


def _run_cli(
    home: Path, *args: str, stdin: str | None = None
) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "HOME": str(home),
        "PYTHONPATH": str(SRC),
    }
    env.pop("AGENT_LAUNCH_HOOK", None)
    return subprocess.run(
        [sys.executable, "-m", "agentkit", *args],
        input=stdin,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _run_probe(code: str, *, home: Path, stdin: str | None = None) -> list[str]:
    env = {
        **os.environ,
        "HOME": str(home),
        "PYTHONPATH": str(SRC),
    }
    env.pop("AGENT_LAUNCH_HOOK", None)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        input=stdin,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads(proc.stdout)


def test_agent_public_exports_dir_and_from_import(tmp_path: Path) -> None:
    expected = set(agentkit.agent.__all__)
    assert expected <= set(dir(agentkit.agent))
    missing = "nonexistent_public_symbol_for_test"
    with pytest.raises(AttributeError):
        getattr(agentkit.agent, missing)

    probe = """
import json
import agentkit.agent as pkg

all_names = list(pkg.__all__)
dir_names = set(dir(pkg))
assert set(all_names) <= dir_names
ns = {}
for name in all_names:
    exec(f"from agentkit.agent import {name}", ns)
    assert ns[name] is getattr(pkg, name)
print(json.dumps(sorted(all_names)))
"""
    resolved = _run_probe(probe, home=tmp_path)
    assert resolved == sorted(agentkit.agent.__all__)


@pytest.mark.skipif(shutil.which("pyrefly") is None, reason="pyrefly not installed")
def test_agent_lazy_exports_reject_unknown_attribute_statically(tmp_path: Path) -> None:
    bad = tmp_path / "bad_attr.py"
    bad.write_text(
        "import agentkit.agent\nx = agentkit.agent.no_such_symbol\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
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
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "missing-attribute" in proc.stdout + proc.stderr


def test_restoration_prompt_submit_skips_heavy_imports(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    ev = json.dumps(_ev("claude", "fast-sid-1", tmp_path, event="PromptSubmit"))
    probe = """
import io, json, sys
from agentkit.cli import main

sys.stdin = io.StringIO(sys.stdin.read())
rc = main(["restoration"])
assert rc == 0
print(json.dumps(sorted(sys.modules)))
"""
    loaded = set(_run_probe(probe, home=home, stdin=ev))
    unexpected = sorted(mod for mod in _FORBIDDEN_FAST_MODULES if mod in loaded)
    assert not unexpected, unexpected


@pytest.mark.parametrize(
    "argv",
    [
        ["--help"],
        ["subscriptions", "--of", "sid-lazy-check"],
    ],
)
def test_help_and_subscriptions_skip_heavy_imports(
    tmp_path: Path, argv: list[str]
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    probe = f"""
import contextlib, io, json, sys
from agentkit.cli import main

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    try:
        rc = main({argv!r})
    except SystemExit as exc:
        rc = exc.code
assert rc == 0
print(json.dumps(sorted(sys.modules)))
"""
    loaded = set(_run_probe(probe, home=home))
    unexpected = sorted(mod for mod in _FORBIDDEN_FAST_MODULES if mod in loaded)
    assert not unexpected, unexpected


def test_session_stream_and_transcript_roots_skip_heavy_imports(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    transcript = tmp_path / "session.jsonl"
    transcript.write_text('{"type":"user","message":"hi"}\n', encoding="utf-8")
    probe = f"""
import json, sys
from agentkit.agent import (
    FileSessionTarget,
    SessionTarget,
    T3SessionTarget,
    default_transcript_roots,
    parse_session_target,
)

assert SessionTarget is not None
assert default_transcript_roots()
ft = FileSessionTarget(path={str(transcript)!r})
t3 = T3SessionTarget(thread_id="thr-lazy-1")
assert parse_session_target(ft.to_dict()) == ft
assert parse_session_target(t3.to_dict()) == t3
print(json.dumps(sorted(sys.modules)))
"""
    loaded = set(_run_probe(probe, home=home))
    forbidden = (
        *_FORBIDDEN_FAST_MODULES,
        "agentkit.agent._limits",
        "agentkit.agent._mounts",
        "agentkit.agent._platform",
        "agentkit.agent._proc",
        "agentkit.agent._session_reader",
        "agentkit.agent._sub_restore",
        "agentkit.agent._sub_scope",
        "agentkit.agent._types",
        "agentkit.agent._view_archive_config",
        "agentkit.agent._view_archive_t3",
        "agentkit.agent._view_render",
        "agentkit.agent._view_types",
        "logging",
    )
    unexpected = sorted(mod for mod in forbidden if mod in loaded)
    assert not unexpected, unexpected


def test_cli_help_unknown_and_subscription_round_trip(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    doc = home / "rules.md"
    doc.write_text("Rule 1\n", encoding="utf-8")

    help_proc = _run_cli(home, "--help")
    assert help_proc.returncode == 0
    for cmd in (
        "calls",
        "show",
        "prune",
        "run",
        "view",
        "subscribe",
        "unsubscribe",
        "subscriptions",
        "restoration",
    ):
        assert f"    {cmd} " in help_proc.stdout

    restore_help = _run_cli(home, "restoration", "--help")
    assert restore_help.returncode == 0
    assert "usage: agentkit restoration" in restore_help.stdout
    assert "--max-nudges" in restore_help.stdout

    bad = _run_cli(home, "unknown-subcommand")
    assert bad.returncode == 2
    assert "invalid choice: 'unknown-subcommand'" in bad.stderr

    empty = _run_cli(home)
    assert empty.returncode == 2
    assert "required: command" in empty.stderr

    sub = _run_cli(home, "subscribe", "--to", "sid-rt", str(doc))
    assert sub.returncode == 0, sub.stderr
    assert sub.stdout.strip() == str(doc)

    listed = _run_cli(home, "subscriptions", "--of", "sid-rt")
    assert listed.returncode == 0, listed.stderr
    assert listed.stdout.strip() == str(doc)

    unsub = _run_cli(home, "unsubscribe", "--to", "sid-rt", str(doc))
    assert unsub.returncode == 0, unsub.stderr
    assert unsub.stdout.strip() == ""

    post_ev = json.dumps(
        _ev(
            "claude",
            "sid-rt",
            tmp_path,
            event="PostTool",
            tool_class="shell",
            command="ls",
        )
    )
    post = _run_cli(home, "restoration", stdin=post_ev)
    assert post.returncode == 0, post.stderr
    assert post.stdout == ""

    flag_before_help = _run_cli(home, "--json", "run", "--help")
    assert flag_before_help.returncode == 0
    assert "--runner" in flag_before_help.stdout
    assert "--model" in flag_before_help.stdout
