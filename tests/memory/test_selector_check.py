"""Behavioral tests for the check wave of the memory selector."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from agentkit.memory import load_session_context
from agentkit.memory._selector_check import read_rules
from agentkit.memory._session_state import SessionTask
from agentkit.memory.helper_plugin import handle, requests
from tests.memory._support import (
    BatchResult,
    SelectorCtx,
    handle_checked,
    init_git_repo,
    ok_record,
    synced_id,
    write_item,
    write_paths_config,
)

SESSION = "sess-check"


class _Cursor(NamedTuple):
    path: Path | None = None
    total_lines: int = 1
    committed_line: int = 0
    delta: str = ""
    requests: tuple[str, ...] = ()


def _ctx(
    tmp_path: Path, cfg: Path, *, prompt: str = "", cursor: Any = None, **options: Any
) -> SelectorCtx:
    event = {
        "event": "PromptSubmit" if prompt else "PostTool",
        "session_id": SESSION,
        "cwd": str(tmp_path / "repo"),
        "prompt": prompt,
    }
    return SelectorCtx((event,), cursor, {"host_config": str(cfg), **options})


def _scan(ctx: SelectorCtx, picks: list[str]) -> Any:
    assert [r.key for r in requests(ctx)] == ["root"]
    return (BatchResult("root", ok_record(json.dumps({"picks": picks}))),)


def test_the_check_sees_the_rules_the_goal_and_the_note_bodies(tmp_path: Path) -> None:
    cfg, synced, _, _ = write_paths_config(tmp_path)
    first, second = synced_id(1), synced_id(2)
    write_item(synced, first, summary="Cache keys", body="Add the tenant to the key.")
    write_item(synced, second, summary="Deploy freeze", body="No deploys on Friday.")
    init_git_repo(tmp_path / "repo")
    (tmp_path / "repo" / "AGENTS.md").write_text("Write tests.", encoding="utf-8")
    rules = {"rules_files": ["AGENTS.md"]}

    ctx1 = _ctx(tmp_path, cfg, prompt="Make the cache multi-tenant", **rules)
    assert handle_checked(ctx1, _scan(ctx1, [])) == ()

    # The goal is not in this batch, which has only a tool step.
    ctx2 = _ctx(tmp_path, cfg, cursor=_Cursor(delta="Tool: Read cache.py"), **rules)
    more = handle(ctx2, _scan(ctx2, [first]))
    (check,) = more.requests
    assert (check.key, check.launch) == ("check", "check")
    assert "# Rules the agent already follows\nWrite tests." in check.system_prompt
    assert "Make the cache multi-tenant" in check.prompt
    assert "Tool: Read cache.py" in check.prompt
    assert "Cache keys. Add the tenant to the key." in check.prompt
    assert "Deploy freeze" not in check.prompt


def test_many_notes_are_checked_in_more_than_one_request(tmp_path: Path) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    ids = [synced_id(n) for n in range(1, 13)]
    for item_id in ids:
        write_item(synced, item_id, body="word " * 150)
    ctx = _ctx(tmp_path, cfg, prompt="Fix it")._replace(max_input_tokens=2500)
    scans = requests(ctx)
    results = [BatchResult(r.key, ok_record(json.dumps({"picks": ids}))) for r in scans]
    checks = handle(ctx, results).requests
    assert len(checks) > 1
    seen = [i for c in checks for i in ids if f"- {i} [" in c.prompt]
    assert sorted(seen) == ids
    requests(ctx)
    for post in handle_checked(ctx, results):
        post.on_delivered()
    assert sorted(load_session_context(SESSION, state_dir=state).injected) == ids


def test_the_newest_of_several_prompts_is_the_latest_request(tmp_path: Path) -> None:
    cfg, synced, _, _ = write_paths_config(tmp_path)
    write_item(synced, synced_id(1))
    ctx = _ctx(tmp_path, cfg, prompt="Build the page. " * 100)
    newest = {**ctx.events[0], "prompt": "Now ship it"}
    ctx = ctx._replace(events=(*ctx.events, newest))
    (check,) = handle(ctx, _scan(ctx, [synced_id(1)])).requests
    assert "Latest request:\nNow ship it" in check.prompt


@pytest.mark.parametrize(("min_grade", "expected"), [({}, 1), ({"min_grade": 3}, 2)])
def test_only_notes_from_the_minimum_grade_up_are_delivered(
    tmp_path: Path, min_grade: dict[str, int], expected: int
) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    ids = [synced_id(n) for n in range(1, 4)]
    for item_id in ids:
        write_item(synced, item_id, summary="Rule", body=f"Body of {item_id}.")
    ctx = _ctx(tmp_path, cfg, prompt="Fix it", **min_grade)
    grades = dict(zip(ids, (4, 3, 2), strict=True))
    (post,) = handle_checked(ctx, _scan(ctx, ids), grades)
    for item_id in ids:
        shown = f"]: Rule. Body of {item_id}." in post.text
        assert shown == (item_id in ids[:expected])
    post.on_delivered()
    delivered = load_session_context(SESSION, state_dir=state).injected
    assert sorted(delivered) == ids[:expected]


def test_a_delivered_note_needs_no_second_check(tmp_path: Path) -> None:
    cfg, synced, _, _ = write_paths_config(tmp_path)
    write_item(synced, synced_id(1))
    ctx = _ctx(tmp_path, cfg, prompt="Fix it")
    for post in handle_checked(ctx, _scan(ctx, [synced_id(1)])):
        post.on_delivered()
    again = _ctx(tmp_path, cfg, prompt="Fix it again")
    assert handle(again, _scan(again, [synced_id(1)])) == ()


def test_session_task_keeps_the_goal_and_the_newest_activity() -> None:
    task = SessionTask().extended(["Build the page", "Use blue"], "a" * 6000)
    task = task.extended([], "newest step")
    assert (task.first_request, task.latest_request) == ("Build the page", "Use blue")
    assert task.activity.endswith("a\nnewest step") and len(task.activity) == 6000
    later = task.extended(["Now ship it"], "")
    assert (later.first_request, later.latest_request) == (
        "Build the page",
        "Now ship it",
    )


def test_rules_files_come_from_the_host_and_from_the_repository_root(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    host_rules, repo = tmp_path / "host.md", tmp_path / "repo"
    host_rules.write_text("Host rule.\n", encoding="utf-8")
    init_git_repo(repo)
    (repo / "AGENTS.md").write_text("Repo rule.\n", encoding="utf-8")
    (repo / "src").mkdir()
    (repo / "LINK.md").symlink_to(host_rules)
    options = {"rules_files": [str(host_rules), "AGENTS.md", "MISSING.md", "LINK.md"]}
    assert read_rules(options, str(repo / "src")) == "Host rule.\n\nRepo rule."
    assert read_rules(options, str(tmp_path)) == "Host rule."
    assert not caplog.records
    assert read_rules({"rules_files": [str(tmp_path / "no.md")]}, "") == ""
    assert "cannot read a rules file" in caplog.text
