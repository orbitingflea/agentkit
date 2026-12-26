from __future__ import annotations

import datetime
import hashlib
import json
import os
import subprocess
import sys
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import (
    AgentKitAgentError,
    CallRecord,
    CallResult,
    FullTools,
    HostWorkspace,
    LaunchConfig,
    TokenUsage,
)
from agentkit.doc import (
    ORGANIZER_ENV_VAR,
    ConfigError,
    DocConfig,
    DocError,
    PatrolConfig,
    RepoConfig,
    run_patrol_incremental,
    run_patrol_refresh,
    set_checkpoint,
)
from agentkit.doc._cli import main as doc_main
from agentkit.doc._git import head_sha
from agentkit.doc._state import record_folder_visit

_INCREMENTAL_SHA256 = "e7ed517e4afa682752f0449f7e3b2f1755cbf1414f5463fbde7823f8970e0da1"
_REFRESH_SHA256 = "5effeb80cded097677dc468a0561b8fcb08a5159311fb274211f58e59ee88eb0"
_SKILL_PATH = files("agentkit").joinpath("assets/doc/skills/agentkit-doc/SKILL.md")


def _git(cwd: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        stdin=subprocess.DEVNULL,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _init_repo(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q")
    _git(path, "config", "user.name", "Test")
    _git(path, "config", "user.email", "test@example.com")


def _commit(path: Path, rel: str, content: str, msg: str) -> str:
    target = path / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    _git(path, "add", rel)
    _git(path, "commit", "-q", "-m", msg)
    sha = head_sha(path)
    assert sha is not None
    return sha


def test_patrol_templates_match_locked_sha256() -> None:
    tpl_dir = files("agentkit").joinpath("templates/doc")
    inc_bytes = tpl_dir.joinpath("patrol_incremental.md").read_bytes()
    ref_bytes = tpl_dir.joinpath("patrol_refresh.md").read_bytes()
    assert hashlib.sha256(inc_bytes).hexdigest() == _INCREMENTAL_SHA256
    assert hashlib.sha256(ref_bytes).hexdigest() == _REFRESH_SHA256


def test_incremental_idle_and_dynamic_fence_with_commit_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = tmp_path / "wiki"
    _init_repo(repo_dir)
    c1 = _commit(repo_dir, "index.md", "Root page\n", "init")
    state_dir = tmp_path / "state"
    set_checkpoint(state_dir, "wiki", c1)

    calls: list[object] = []

    def fail_if_called(*args: Any, **kwargs: Any) -> CallResult:
        calls.append((args, kwargs))
        raise AssertionError("agent_run must not run when idle")

    monkeypatch.setattr("agentkit.doc._patrol.agent_run", fail_if_called)
    cfg = DocConfig(
        repos={"wiki": RepoConfig(name="wiki", path=repo_dir)},
        patrol=PatrolConfig(runner="claude", model="test-model"),
    )
    assert run_patrol_incremental(cfg, state_dir) == []
    assert calls == []

    c2 = _commit(repo_dir, "guides/a.md", "Updated with ~~~ and ```\n", "update")
    (repo_dir / "guides/untracked.md").write_text(
        "~~~~\ndraft\n~~~~\n", encoding="utf-8"
    )
    secret = tmp_path / "outside.txt"
    secret.write_text("TOP_SECRET_OUTSIDE_REPO\n", encoding="utf-8")
    (repo_dir / "guides/link.md").symlink_to(secret)

    dry = run_patrol_incremental(
        cfg, state_dir, dry_run=True, explicit_state_dir=state_dir
    )
    assert len(dry) == 1
    prompt = dry[0].prompt
    assert f"HEAD: `{c2}`" in prompt
    assert (
        "agentkit doc checkpoint --repo wiki --commit <reviewed-or-committed-sha>"
        in prompt
    )
    assert "agentkit doc check --repo wiki" in prompt
    assert "~~~~~diff\n" in prompt
    assert f"`agentkit-doc` skill: `{_SKILL_PATH}`" in prompt
    assert "+draft" in prompt
    assert "TOP_SECRET_OUTSIDE_REPO" not in prompt
    assert "+(symlink -> " in prompt


def test_patrol_invokes_agent_run_and_surfaces_ledger_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo_a = tmp_path / "a"
    repo_b = tmp_path / "b"
    _init_repo(repo_a)
    _init_repo(repo_b)
    _commit(repo_a, "alpha/page.md", "A\n", "a")
    _commit(repo_b, "beta/page.md", "B\n", "b")

    state_dir = tmp_path / "state"
    record_folder_visit(state_dir, "a", "alpha", visited_at="2026-12-24T00:00:00Z")

    captured: list[dict[str, Any]] = []

    def fake_run(prompt: str, **kwargs: Any) -> CallResult:
        captured.append({"prompt": prompt, **kwargs})
        rec = CallRecord(
            call_id="call-1",
            written=datetime.datetime(2026, 12, 25, tzinfo=datetime.UTC),
            duration_ms=10,
            source=kwargs["source"],
            tags=kwargs["tags"],
            runner="claude",
            model="test-model",
            effort="high",
            workspace_kind="host",
            tools_kind="full",
            status="ok",
            error_kind=None,
            error_message="",
            usage=TokenUsage(),
            home_isolated=False,
            native_session_id=None,
            prompt=prompt,
            reply="done",
            transcript=None,
        )
        return CallResult(record=rec, ledger_error="disk full")

    monkeypatch.setattr("agentkit.doc._patrol.agent_run", fake_run)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f'[patrol]\nrunner = "claude"\nmodel = "test-model"\n'
        f'[repos.a]\npath = "{repo_a}"\n'
        f'[repos.b]\npath = "{repo_b}"\n',
        encoding="utf-8",
    )

    rc = doc_main(
        [
            "patrol",
            "refresh",
            "--config",
            str(cfg_file),
            "--state-dir",
            str(state_dir),
            "--json",
        ]
    )
    assert rc == 0
    err = capsys.readouterr()
    assert "ledger error" in err.err
    payload = json.loads(err.out)
    assert payload["ok"] is True
    assert payload["runs"][0]["repo"] == "b"
    assert payload["runs"][0]["target_folder"] == "beta"
    assert payload["runs"][0]["ledger_error"] == "disk full"

    assert len(captured) == 1
    call = captured[0]
    assert isinstance(call["workspace"], HostWorkspace)
    assert call["workspace"].cwd == repo_b.resolve()
    assert isinstance(call["tools"], FullTools)
    launch: LaunchConfig = call["config"]
    assert launch.extra_env[ORGANIZER_ENV_VAR] == "1"
    assert "agentkit doc mark-visited beta --repo b" in call["prompt"]
    assert f"`agentkit-doc` skill: `{_SKILL_PATH}`" in call["prompt"]


def test_patrol_refresh_requires_patrol_config_when_live(tmp_path: Path) -> None:
    repo = tmp_path / "wiki"
    _init_repo(repo)
    _commit(repo, "index.md", "Root\n", "init")
    cfg = DocConfig(repos={"wiki": RepoConfig(name="wiki", path=repo)})
    assert run_patrol_refresh(cfg, tmp_path / "state", dry_run=True) is not None
    with pytest.raises(ConfigError, match="\\[patrol\\]"):
        run_patrol_refresh(cfg, tmp_path / "state", dry_run=False)
    with pytest.raises(ConfigError, match="workspace-write"):
        PatrolConfig(runner="codex", model="m")


def test_patrol_refresh_folder_rejects_ignored_and_empty_folders(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "app"
    _init_repo(repo)
    _commit(repo, "docs/guides/a.md", "# Guide\n", "init")
    _commit(repo, "docs/drafts/d.md", "# Draft\n", "draft")
    (repo / "docs/empty").mkdir()
    (repo / "docs/md_only").mkdir()
    _commit(repo, "docs/md_only/x.md", "# Ignored\n", "md_only")

    cfg = DocConfig(
        repos={
            "app": RepoConfig(
                name="app",
                path=repo,
                subdir="docs",
                ignore=("docs/drafts/**", "docs/md_only/*.md"),
            )
        }
    )
    state = tmp_path / "state"
    res = run_patrol_refresh(cfg, state, folder="docs/guides", dry_run=True)
    assert res is not None and res.target_folder == "docs/guides"
    with pytest.raises(DocError, match="is ignored"):
        run_patrol_refresh(cfg, state, folder="docs/drafts", dry_run=True)
    with pytest.raises(DocError, match="no in-scope Markdown pages"):
        run_patrol_refresh(cfg, state, folder="docs/empty", dry_run=True)
    with pytest.raises(DocError, match="no in-scope Markdown pages"):
        run_patrol_refresh(cfg, state, folder="docs/md_only", dry_run=True)


def test_incremental_patrol_isolates_per_repo_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repos = {name: tmp_path / name for name in ("a", "b", "c")}
    for name, path in repos.items():
        _init_repo(path)
        _commit(path, "index.md", f"{name}\n", f"init {name}")

    def fake_run(prompt: str, **kwargs: Any) -> CallResult:
        name = kwargs["tags"]["doc_repo"]
        if name == "b":
            raise AgentKitAgentError("boom")
        rec = CallRecord(
            call_id=f"call-{name}",
            written=datetime.datetime(2026, 12, 25, tzinfo=datetime.UTC),
            duration_ms=10,
            source=kwargs["source"],
            tags=kwargs["tags"],
            runner="claude",
            model="test-model",
            effort="high",
            workspace_kind="host",
            tools_kind="full",
            status="ok",
            error_kind=None,
            error_message="",
            usage=TokenUsage(),
            home_isolated=False,
            native_session_id=None,
            prompt=prompt,
            reply=f"done-{name}",
            transcript=None,
        )
        return CallResult(record=rec, ledger_error="disk full" if name == "a" else None)

    monkeypatch.setattr("agentkit.doc._patrol.agent_run", fake_run)
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        '[patrol]\nrunner = "claude"\nmodel = "test-model"\n'
        + f'[repos.a0_missing]\npath = "{tmp_path / "missing"}"\n'
        + "".join(f'[repos.{n}]\npath = "{p}"\n' for n, p in repos.items()),
        encoding="utf-8",
    )
    state = tmp_path / "state"
    rc = doc_main(
        [
            "patrol",
            "incremental",
            "--config",
            str(cfg),
            "--state-dir",
            str(state),
            "--json",
        ]
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert "ledger error for a" in captured.err
    payload = json.loads(captured.out)
    assert payload["ok"] is False
    assert [(r["repo"], r["ok"], r["reply"]) for r in payload["runs"]] == [
        ("a", True, "done-a"),
        ("a0_missing", False, None),
        ("b", False, None),
        ("c", True, "done-c"),
    ]
    assert "does not exist" in payload["runs"][1]["error"]
    assert "boom" in payload["runs"][2]["error"]


def test_patrol_cli_incremental_idle_subprocess(tmp_path: Path) -> None:
    repo = tmp_path / "wiki"
    _init_repo(repo)
    sha = _commit(repo, "index.md", "Root\n", "init")
    state = tmp_path / "state"
    set_checkpoint(state, "wiki", sha)
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'[repos.wiki]\npath = "{repo}"\n', encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentkit",
            "doc",
            "patrol",
            "incremental",
            "--config",
            str(cfg),
            "--state-dir",
            str(state),
            "--json",
        ],
        stdin=subprocess.DEVNULL,
        env={**os.environ, "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout) == {"ok": True, "runs": []}
