"""Tests that a reviewer that read none of the change gives no verdict."""

from __future__ import annotations

import json
import shlex
import shutil
from pathlib import Path
from typing import Any

import pytest
from fakes import claude_tool_call, write_exe, write_fake_memrun

from agentkit.agent import read_call
from agentkit.review import GitTarget, PathTarget, privacy_check, privacy_recheck
from agentkit.review._store import read_privacy_verdict_by_id

pytestmark = pytest.mark.skipif(
    shutil.which("bwrap") is None, reason="bwrap unavailable"
)

_ACCOUNT = "sample-octocat"


def _write_claude(path: Path, *lines: str, choice: str) -> None:
    verdict = json.dumps({"choice": choice, "reason": "sample reason"})
    result = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": verdict,
    }
    output = "\n".join([*lines, json.dumps(result)])
    write_exe(
        path, f"#!/bin/sh\ncat >/dev/null\nprintf '%s\\n' {shlex.quote(output)}\n"
    )


@pytest.fixture
def gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_config_writer: Any
) -> dict[str, Path]:
    fake_bin = tmp_path / "bin"
    write_fake_memrun(fake_bin / "memrun")
    monkeypatch.setenv("PATH", f"{fake_bin}:/usr/bin:/bin")
    runs_db, calls_db = tmp_path / "runs.sqlite", tmp_path / "calls.sqlite"
    host = host_config_writer(
        runs_database=runs_db,
        calls_database=calls_db,
        limits={"memory_limit_mb": 4096, "staging_dir": "/tmp"},
        retries=(0.0,),
        profiles={"strong": ("claude", "claude-opus-5-6")},
        panel={"classifier": "strong"},
        extra_toml=(
            '[privacy_check]\nclassifier = "strong"\nrecheck_classifier = "strong"\n'
            f'[[privacy_check.regex_rules]]\nname = "host-account"\n'
            f'pattern = "{_ACCOUNT}"\n'
        ),
    )
    return {
        "claude": fake_bin / "claude",
        "host": host,
        "runs_db": runs_db,
        "calls_db": calls_db,
    }


def _block(gate: dict[str, Path], target: PathTarget | GitTarget) -> str:
    blocked = privacy_check(target, host_config=gate["host"])
    assert blocked.choice == "leak" and blocked.verdict_id is not None
    assert blocked.call_ids == ()
    return blocked.verdict_id


@pytest.fixture
def merge_request(tmp_path: Path, gate: dict[str, Path]) -> dict[str, Any]:
    payload = tmp_path / "payload"
    payload.mkdir()
    request = {
        "authorEmail": f"1234567+{_ACCOUNT}@users.noreply.github.com",
        "commitHeadline": "Add a sample page",
        "mergeMethod": "SQUASH",
    }
    (payload / "request.json").write_text(json.dumps(request), encoding="utf-8")
    verdict_id = _block(gate, PathTarget(payload))
    return {**gate, "verdict_id": verdict_id, "payload": payload}


@pytest.mark.parametrize("choice", ["leak", "clean"])
@pytest.mark.parametrize(
    "calls",
    [
        (),
        (claude_tool_call("read_file", is_error=True),),
        (claude_tool_call("list_directory"), claude_tool_call("search_text")),
    ],
    ids=["no-call", "failed-read", "no-content"],
)
def test_recheck_without_the_request_is_no_verdict(
    merge_request: dict[str, Any], calls: tuple[str, ...], choice: str
) -> None:
    _write_claude(merge_request["claude"], *calls, choice=choice)
    result = privacy_recheck(
        verdict_id=merge_request["verdict_id"], host_config=merge_request["host"]
    )
    assert result.status == "failed" and result.choice is None
    assert "input_unread" in str(result.step_failures)

    records = [
        read_call(cid, ledger_path=merge_request["calls_db"]) for cid in result.call_ids
    ]
    assert [r.error_kind for r in records if r] == ["invalid_output"] * 2
    assert len({r.prompt for r in records if r}) == 1

    stored = read_privacy_verdict_by_id(
        merge_request["runs_db"], merge_request["verdict_id"]
    )
    assert stored is not None and stored.stage != "recheck"
    again = privacy_check(
        PathTarget(merge_request["payload"]), host_config=merge_request["host"]
    )
    assert again.choice == "leak" and again.recheck_hint is not None


@pytest.mark.parametrize("choice", ["leak", "clean"])
def test_recheck_that_read_the_request_decides(
    merge_request: dict[str, Any], choice: str
) -> None:
    _write_claude(
        merge_request["claude"],
        claude_tool_call("read_file", is_error=True),
        claude_tool_call("read_file"),
        choice=choice,
    )
    result = privacy_recheck(
        verdict_id=merge_request["verdict_id"], host_config=merge_request["host"]
    )
    assert result.status == "ok" and result.choice == choice
    again = privacy_check(
        PathTarget(merge_request["payload"]), host_config=merge_request["host"]
    )
    assert again.choice == choice and again.verdict_stage == "recheck"


def test_recheck_must_open_commit_subjects_cut_from_the_prompt(
    gate: dict[str, Path], git_repo: Any
) -> None:
    base = git_repo.commit("base", files={"f.txt": "base\n"})
    subject = f"Add a sample page {'x' * 240} {_ACCOUNT}"
    git_repo.git("commit", "-q", "--allow-empty", "-m", subject)
    target = GitTarget(repo=git_repo.path, base=base, head=git_repo.head_sha())
    verdict_id = _block(gate, target)

    _write_claude(gate["claude"], choice="clean")
    unread = privacy_recheck(verdict_id=verdict_id, host_config=gate["host"])
    assert unread.status == "failed" and "input_unread" in str(unread.step_failures)

    _write_claude(gate["claude"], claude_tool_call("read_file"), choice="clean")
    read = privacy_recheck(verdict_id=verdict_id, host_config=gate["host"])
    assert read.status == "ok" and read.choice == "clean"
