from __future__ import annotations

import datetime
import subprocess
from importlib.resources import files
from pathlib import Path
from typing import Any

from agentkit.agent import CallRecord, CallResult, FullTools, HostWorkspace, TokenUsage
from agentkit.doc import (
    ORGANIZER_ENV_VAR,
    DocConfig,
    PatrolConfig,
    RepoConfig,
    record_folder_visit,
    run_incremental_patrol,
    run_refresh_patrol,
    set_checkpoint,
)
from agentkit.doc._git import head_sha

EXPECTED_INCREMENTAL_TEMPLATE = """Review unconfirmed doc edits since the last checkpoint (and directly affected cross-folder links/duplicates) using `agentkit-doc` (OKF v0.2).

${context}

Current-state pages keep only verified sourced claims that add information beyond current code and never contradict it; check recent 24h transcripts to recover missing sources before deleting. Historical `Record` pages stay intact except for factual errors or deprecation. Finish by passing `${check_cmd}`, committing explicit paths, and running `${checkpoint_cmd}`."""

EXPECTED_REFRESH_TEMPLATE = """Refresh only `${target_folder}` in `${repo_name}` (`${repo_path}`) using `agentkit-doc` (OKF v0.2); do not touch other folders.

${context}

Current-state pages keep only verified sourced claims that add information beyond current code and never contradict it; search available archives before deleting unsourced claims, and reconcile overlapping facts with `agentkit memory` if enabled. Historical `Record` pages stay intact except for factual errors or deprecation. Finish by passing `${check_cmd}`, committing explicit paths, and running `${mark_visited_cmd}`."""


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(cwd), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )


def _make_repo(path: Path) -> str:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q")
    _git(path, "config", "user.name", "Test")
    _git(path, "config", "user.email", "test@example.com")
    (path / "index.md").write_text("# Docs\n", encoding="utf-8")
    (path / "guides").mkdir()
    (path / "guides/intro.md").write_text(
        "---\ntype: Guide\ndescription: Intro.\n---\nHello.\n",
        encoding="utf-8",
    )
    _git(path, "add", "index.md", "guides/intro.md")
    _git(path, "commit", "-q", "-m", "initial")
    sha = head_sha(path)
    assert sha is not None
    return sha


def _fake_call_result(*, ok: bool = True, reply: str = "done") -> CallResult:
    rec = CallRecord(
        call_id="call-1",
        written=datetime.datetime(2026, 12, 25, 16, 0, 0, tzinfo=datetime.UTC),
        duration_ms=10,
        source="agentkit-doc",
        tags={"mode": "test"},
        runner="claude",
        model="test-model",
        effort="high",
        workspace_kind="host",
        tools_kind="full",
        status="ok" if ok else "error",
        error_kind=None if ok else "cli_exit_nonzero",
        error_message="" if ok else "boom",
        usage=TokenUsage(),
        home_isolated=False,
        native_session_id=None,
        prompt="p",
        reply=reply if ok else None,
        transcript=None,
    )
    return CallResult(record=rec)


def test_patrol_templates_and_packaged_skill_are_locked() -> None:
    inc = (
        files("agentkit")
        .joinpath("templates/doc/patrol_incremental.md")
        .read_text(encoding="utf-8")
        .rstrip("\n")
    )
    ref = (
        files("agentkit")
        .joinpath("templates/doc/patrol_refresh.md")
        .read_text(encoding="utf-8")
        .rstrip("\n")
    )
    assert inc == EXPECTED_INCREMENTAL_TEMPLATE
    assert ref == EXPECTED_REFRESH_TEMPLATE

    skill_dir = files("agentkit").joinpath("assets/doc/skills/agentkit-doc")
    assert (
        skill_dir.joinpath("SKILL.md").read_text(encoding="utf-8").startswith("---\n")
    )
    assert "Open Knowledge Format" in skill_dir.joinpath("OKF-SPEC.md").read_text(
        encoding="utf-8"
    )

    patrol_src = (
        Path(__file__).resolve().parents[2] / "src/agentkit/doc/_patrol.py"
    ).read_text(encoding="utf-8")
    assert "`" not in patrol_src


def test_incremental_patrol_idle_dry_run_and_invoke(tmp_path: Path) -> None:
    repo_dir = tmp_path / "docs"
    state_dir = tmp_path / "state"
    head = _make_repo(repo_dir)
    set_checkpoint(state_dir, "docs", head)

    config = DocConfig(
        repos={
            "docs": RepoConfig(
                name="docs",
                path=repo_dir,
                code_roots=(tmp_path / "code",),
                transcript_roots=(tmp_path / "transcripts",),
            )
        },
        patrol=PatrolConfig(
            runner="claude", model="test-model", effort="high", timeout_seconds=300.0
        ),
    )

    calls: list[dict[str, Any]] = []

    def fake_run(prompt: str, **kwargs: Any) -> CallResult:
        calls.append({"prompt": prompt, **kwargs})
        return _fake_call_result()

    assert run_incremental_patrol(config, state_dir, run_fn=fake_run) == []
    assert calls == []

    (repo_dir / "guides/intro.md").write_text(
        "---\ntype: Guide\ndescription: Intro.\n---\nUpdated dirty text.\n",
        encoding="utf-8",
    )
    (repo_dir / "guides/new.md").write_text(
        "---\ntype: Guide\ndescription: New.\n---\nUntracked content.\n",
        encoding="utf-8",
    )

    dry = run_incremental_patrol(config, state_dir, dry_run=True, run_fn=fake_run)
    assert len(dry) == 1
    assert not dry[0].invoked
    assert calls == []
    assert "Updated dirty text." in dry[0].prompt
    assert "Untracked content." in dry[0].prompt
    assert "agentkit doc check --repo docs" in dry[0].prompt
    assert "agentkit doc checkpoint --repo docs" in dry[0].prompt

    live = run_incremental_patrol(config, state_dir, run_fn=fake_run)
    assert len(live) == 1
    assert live[0].invoked and live[0].ok
    assert len(calls) == 1
    call = calls[0]
    assert call["workspace"] == HostWorkspace(cwd=repo_dir.resolve(), writable=True)
    assert isinstance(call["tools"], FullTools)
    assert call["config"].extra_env[ORGANIZER_ENV_VAR] == "1"
    assert call["source"] == "agentkit-doc"
    assert call["tags"] == {"mode": "incremental", "repo": "docs"}


def test_refresh_patrol_selects_oldest_unvisited_and_invokes(tmp_path: Path) -> None:
    repo_dir = tmp_path / "docs"
    state_dir = tmp_path / "state"
    _make_repo(repo_dir)
    record_folder_visit(state_dir, "docs", ".", visited_at="2026-12-24T00:00:00Z")

    config = DocConfig(
        repos={
            "docs": RepoConfig(
                name="docs",
                path=repo_dir,
                transcript_archives=(tmp_path / "archives",),
            )
        },
        patrol=PatrolConfig(
            runner="codex", model="test-model", effort="high", timeout_seconds=600.0
        ),
    )

    calls: list[dict[str, Any]] = []

    def fake_run(prompt: str, **kwargs: Any) -> CallResult:
        calls.append({"prompt": prompt, **kwargs})
        return _fake_call_result()

    dry = run_refresh_patrol(config, state_dir, dry_run=True, run_fn=fake_run)
    assert dry is not None
    assert dry.folder == "guides"
    assert not dry.invoked
    assert "Refresh only `guides` in `docs`" in dry.prompt
    assert "agentkit doc mark-visited guides --repo docs" in dry.prompt
    assert str(tmp_path / "archives") in dry.prompt

    live = run_refresh_patrol(config, state_dir, run_fn=fake_run)
    assert live is not None and live.invoked and live.ok
    assert len(calls) == 1
    call = calls[0]
    assert call["workspace"] == HostWorkspace(cwd=repo_dir.resolve(), writable=True)
    assert isinstance(call["tools"], FullTools)
    assert call["config"].extra_env[ORGANIZER_ENV_VAR] == "1"
    assert call["tags"] == {"mode": "refresh", "repo": "docs", "folder": "guides"}
