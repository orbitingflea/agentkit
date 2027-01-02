"""Behavioral tests for the check wave of the memory selector."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest

from agentkit.agent._limits import check_input_limit, estimate_text_tokens
from agentkit.agent._types import AllowlistTools
from agentkit.helper import _agent, _cli
from agentkit.helper._root import Root
from agentkit.helper._stateless import _prepare_stateless_prompts
from agentkit.memory import StoreLayout, load_session_context
from agentkit.memory._selector_check import build_check_specs, read_rules
from agentkit.memory._selector_snapshot import load_selector_snapshot
from agentkit.memory._session_state import (
    SessionTask,
    _load_session_state,
    _session_path,
)
from agentkit.memory.helper_plugin import handle, requests
from tests.helper._support import fake_run_once, helper_conf
from tests.memory._support import (
    BatchResult,
    SelectorCtx,
    err_record,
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


def test_full_check_page_without_explicit_overhead_fits_codex_limit(
    tmp_path: Path,
) -> None:
    _, synced, _, state = write_paths_config(tmp_path)
    ids = [synced_id(n) for n in range(1, 50)]
    for item_id in ids:
        write_item(synced, item_id, body="word " * 150)
    snap = load_selector_snapshot(StoreLayout(synced=synced), state_dir=state)
    pages = build_check_specs(
        ids,
        snap,
        state_dir=state,
        session_id=SESSION,
        session="Workspace cwd: /w",
        rules="rule " * 25_000,
        max_input_tokens=95_000,
    )
    assert len(pages) > 1
    tools = AllowlistTools({}, (), False)
    for page in pages:
        sys_prompt, prompt = _prepare_stateless_prompts(
            {"launch": {"runner": "codex", "model": "gpt-5"}},
            page.system_prompt,
            page.user_prompt,
            preserve_empty_sys=True,
        )
        blocked = check_input_limit(
            "gpt-5",
            95_000,
            prompt,
            system_prompt=sys_prompt,
            tools=tools,
        )
        assert blocked is None, getattr(blocked, "error_message", "")


@pytest.mark.parametrize(
    ("check_launch", "expected_models", "expected_min_pages"),
    [
        (
            {"runner": "codex", "model": "gpt-5", "max_input_tokens": 10_000},
            {"gpt-5"},
            2,
        ),
        (
            {
                "runner": "claude",
                "model": "claude-haiku-5-5",
                "max_input_tokens": 4_500,
            },
            {"claude-haiku-5-5"},
            2,
        ),
        (
            [
                {
                    "weight": 1,
                    "runner": "claude",
                    "model": "claude-haiku-5-5",
                    "max_input_tokens": 4_000,
                },
                {
                    "weight": 1,
                    "runner": "codex",
                    "model": "gpt-5",
                    "max_input_tokens": 10_000,
                },
            ],
            {"claude-haiku-5-5", "gpt-5"},
            2,
        ),
    ],
)
def test_check_uses_request_launches_limit_and_overhead_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    check_launch: Any,
    expected_models: set[str],
    expected_min_pages: int,
) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    ids = [synced_id(n) for n in range(1, 21)]
    for item_id in ids:
        write_item(synced, item_id, body="word " * 150)

    check_calls: list[str] = []
    tools = AllowlistTools({}, (), False)

    def _run(
        helper: Any,
        _mcp: Any,
        _cwd: Any,
        _tools: Any,
        prompt: str,
        system_prompt: str | None,
    ) -> Any:
        launch = helper["launch"]
        blocked = check_input_limit(
            launch["model"],
            launch.get("max_input_tokens"),
            prompt,
            system_prompt=system_prompt,
            tools=tools,
        )
        if blocked is not None:
            return SimpleNamespace(
                record=err_record(
                    kind=blocked.error_kind or "input_too_large",
                    msg=blocked.error_message,
                )
            )
        if launch["model"] in expected_models:
            check_calls.append(launch["model"])
            grades = {
                item_id: ["edit the file", 8] for item_id in ids if item_id in prompt
            }
            return SimpleNamespace(record=ok_record(json.dumps(grades)))
        return SimpleNamespace(
            record=ok_record(json.dumps({"channels": [], "picks": ids}))
        )

    monkeypatch.setattr(_agent, "run_once", fake_run_once(_run))
    root = tmp_path / "helper-state" / "agentkit-helper" / "7280" / "memory"
    (root / "queue").mkdir(parents=True)
    event = {
        "event": "PromptSubmit",
        "launch": "standalone",
        "session_id": SESSION,
        "cwd": str(tmp_path),
        "prompt": "Fix the bug",
    }
    (root / "queue" / "1.json").write_text(json.dumps(event), encoding="utf-8")
    conf = helper_conf(
        {"memory": "agentkit.memory.helper_plugin"},
        helper="memory",
        inbox_cmd=["true"],
        stateless=True,
        max_rounds=3,
        launch={
            "runner": "claude",
            "model": "claude-sonnet-5-6",
            "max_input_tokens": 95_000,
        },
        request_launches={"check": check_launch},
    )
    conf["plugin"]["memory"]["options"] = {"host_config": str(cfg)}

    assert _cli.batch(root, conf) is True
    assert not Root(root).queued()
    assert len(check_calls) >= expected_min_pages
    assert set(check_calls) <= expected_models
    assert sorted(load_session_context(SESSION, state_dir=state).injected) == ids


@pytest.mark.parametrize(
    "bad_reply",
    [
        lambda id1, _id2: {id1: ["edit the file", 8]},
        lambda _id1, _id2: {synced_id(999): ["edit the file", 8]},
        lambda id1, id2: {id1: ["edit the file", 100], id2: ["none", 0]},
    ],
)
def test_incomplete_or_out_of_range_check_reply_retries_without_dropping(
    tmp_path: Path, bad_reply: Any
) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    id1, id2 = synced_id(1), synced_id(2)
    write_item(synced, id1, summary="First note")
    write_item(synced, id2, summary="Second note")
    ctx = _ctx(tmp_path, cfg, prompt="Fix it")
    more = handle(ctx, _scan(ctx, [id1, id2]))
    (check,) = more.requests

    res = handle(
        ctx._replace(final_round=True),
        (BatchResult(check.key, ok_record(json.dumps(bad_reply(id1, id2)))),),
    )
    assert getattr(res, "agentkit_helper_control", None) == "retry_batch"
    assert _load_session_state(_session_path(state, SESSION)).round == 0
    assert load_session_context(SESSION, state_dir=state).injected == ()
    logs = [
        json.loads(ln)
        for ln in (state / "selector.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert any(r.get("error_kind") == "incomplete_check" for r in logs)


def test_complete_check_reply_with_extra_unknown_id_still_succeeds(
    tmp_path: Path,
) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    id1, id2 = synced_id(1), synced_id(2)
    write_item(synced, id1, summary="First note")
    write_item(synced, id2, summary="Second note")
    ctx = _ctx(tmp_path, cfg, prompt="Fix it")
    more = handle(ctx, _scan(ctx, [id1, id2]))
    (check,) = more.requests
    reply = {
        id1: ["edit the file", 8],
        id2: ["none", 0],
        synced_id(999): ["none", 9],
    }
    posts = handle(
        ctx._replace(final_round=True),
        (BatchResult(check.key, ok_record(json.dumps(reply))),),
    )
    assert len(posts) == 1
    posts[0].on_delivered()
    assert sorted(load_session_context(SESSION, state_dir=state).injected) == [id1]


def test_build_check_specs_omits_notes_when_budget_truncates_id(
    tmp_path: Path,
) -> None:
    _cfg, synced, _, state = write_paths_config(tmp_path)
    item_id = synced_id(1)
    write_item(synced, item_id, summary="Short note")
    snapshot = load_selector_snapshot(StoreLayout(synced=synced), state_dir=state)
    baseline = build_check_specs(
        [item_id],
        snapshot,
        state_dir=state,
        session_id=SESSION,
        session="session",
        rules="",
        prompt_budget=10_000,
    )
    assert len(baseline) == 1
    base_tokens = estimate_text_tokens(
        baseline[0].system_prompt
    ) + estimate_text_tokens(baseline[0].user_prompt)
    saw_empty = False
    for tight_budget in range(max(1, base_tokens - 25), base_tokens + 1):
        specs = build_check_specs(
            [item_id],
            snapshot,
            state_dir=state,
            session_id=SESSION,
            session="session",
            rules="",
            prompt_budget=tight_budget,
        )
        if not specs:
            saw_empty = True
        for spec in specs:
            for required_id in spec.item_ids:
                assert required_id in spec.user_prompt
    assert saw_empty
