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
from agentkit.memory import Pool, StoreLayout, init_v3_pool, load_session_context
from agentkit.memory._selector_check import build_check_specs, read_rules
from agentkit.memory._selector_format import merge_session_requests
from agentkit.memory._selector_snapshot import load_selector_snapshot
from agentkit.memory._session_state import (
    PendingPost,
    SessionDelivery,
    SessionTask,
    _load_session_state,
    _locked_session,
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
    replies = [
        BatchResult(
            c.key,
            ok_record(
                json.dumps({i: ["edit", 8] for i in ids if f"- {i} [" in c.prompt})
            ),
        )
        for c in checks
    ]
    for post in handle(ctx._replace(final_round=True), replies):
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


@pytest.mark.parametrize(("min_grade", "expected"), [({}, 2), ({"min_grade": 4}, 1)])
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


@pytest.mark.parametrize("value", ["4", 4.0, True, -1, 11])
def test_an_invalid_minimum_grade_logs_a_warning_and_uses_the_default(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, value: object
) -> None:
    cfg, synced, _, _ = write_paths_config(tmp_path)
    ids = [synced_id(1), synced_id(2)]
    for item_id in ids:
        write_item(synced, item_id)
    ctx = _ctx(tmp_path, cfg, prompt="Fix it", min_grade=value)
    (post,) = handle_checked(ctx, _scan(ctx, ids), {ids[0]: 3, ids[1]: 2})
    assert ids[0] in post.text and ids[1] not in post.text
    assert "min_grade must be an integer from 0 to 10" in caplog.text


def test_a_delivered_note_needs_no_second_scan(tmp_path: Path) -> None:
    cfg, synced, _, _ = write_paths_config(tmp_path)
    write_item(synced, synced_id(1))
    ctx = _ctx(tmp_path, cfg, prompt="Fix it")
    for post in handle_checked(ctx, _scan(ctx, [synced_id(1)])):
        post.on_delivered()
    again = _ctx(tmp_path, cfg, prompt="Fix it again")
    assert requests(again) == ()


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
        lambda id1, id2: {id1: ["edit the file", 10**400], id2: ["none", 0]},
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


def test_session_requests_merge_by_real_timestamps_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    item_id = synced_id(1)
    write_item(synced, item_id, summary="Rule", body="Body.")
    transcript = tmp_path / "tx.jsonl"
    rows = [
        {"role": "user", "ts": "2026-12-31T10:00:00.100Z", "content": "First request"},
        {
            "role": "user",
            "ts": "2026-12-31T10:01:00.100Z",
            "content": "Newer transcript request",
        },
    ]
    transcript.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    seen_checks: list[str] = []

    def _reply(
        helper: Any, _m: Any, _c: Any, _t: Any, prompt: str, _s: str | None
    ) -> Any:
        if helper["launch"]["model"] == "check-m":
            seen_checks.append(prompt)
            return SimpleNamespace(record=ok_record(json.dumps({item_id: ["step", 0]})))
        return SimpleNamespace(
            record=ok_record(json.dumps({"channels": [], "picks": [item_id]}))
        )

    monkeypatch.setattr(_agent, "run_once", fake_run_once(_reply))
    root = tmp_path / "helper" / "sess" / "memory"
    (root / "queue").mkdir(parents=True)
    # Queued at 2026-12-31T10:00:00.050Z (before the second transcript request).
    ts_ns = 1798711200050000000
    ev = {
        "event": "PromptSubmit",
        "session_id": SESSION,
        "cwd": str(tmp_path),
        "transcript_path": str(transcript),
        "prompt": "First request",
    }
    (root / "queue" / f"{ts_ns}.100.abcd.json").write_text(
        json.dumps(ev), encoding="utf-8"
    )
    conf = helper_conf(
        {"memory": "agentkit.memory.helper_plugin"},
        helper="memory",
        stateless=True,
        max_rounds=3,
        launch={"runner": "claude", "model": "scan-m"},
        request_launches={"check": {"runner": "claude", "model": "check-m"}},
    )
    conf["plugin"]["memory"]["options"] = {"host_config": str(cfg)}
    assert _cli.batch(root, conf) is True
    assert len(seen_checks) == 1
    assert "First request of the session:\nFirst request" in seen_checks[0]
    assert "Latest request:\nNewer transcript request" in seen_checks[0]
    saved = _load_session_state(_session_path(state, SESSION)).task
    assert (saved.first_request, saved.latest_request) == (
        "First request",
        "Newer transcript request",
    )


def test_empty_pool_saves_session_task_and_retries_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    init_v3_pool(synced, Pool.SYNCED)
    root = tmp_path / "helper" / "sess" / "memory"
    (root / "queue").mkdir(parents=True)
    ev = {
        "event": "PromptSubmit",
        "session_id": SESSION,
        "cwd": str(tmp_path),
        "prompt": "Build the billing engine",
    }
    (root / "queue" / "1.json").write_text(json.dumps(ev), encoding="utf-8")
    conf = helper_conf(
        {"memory": "agentkit.memory.helper_plugin"},
        helper="memory",
        stateless=True,
        max_rounds=3,
        launch={"runner": "claude", "model": "scan-m"},
    )
    conf["plugin"]["memory"]["options"] = {"host_config": str(cfg)}

    # Unwritable session dir must retain the batch instead of consuming it.
    state.mkdir(parents=True, exist_ok=True)
    blocker = state / "sessions"
    blocker.write_text("not a dir", encoding="utf-8")
    assert _cli.batch(root, conf) is False
    assert Root(root).queued()

    # Once writable, the empty-pool batch succeeds and persists the session goal.
    blocker.unlink()
    Root(root).save({**Root(root).load(), "retry_at": 0.0})
    assert _cli.batch(root, conf) is True
    assert not Root(root).queued()

    first = synced_id(1)
    write_item(synced, first, summary="Billing rule", body="Use integer cents.")
    ctx2 = _ctx(tmp_path, cfg, prompt="Now run tests")
    (check,) = handle(ctx2, _scan(ctx2, [first])).requests
    assert "First request of the session:\nBuild the billing engine" in check.prompt
    assert "Latest request:\nNow run tests" in check.prompt


def test_merge_session_requests_handles_repeated_omitted_and_interleaved_prompts() -> (
    None
):
    # I02: fresh repeated prompt after an identical earlier transcript entry stays latest.
    assert merge_session_requests(
        ("Run tests", "Fix failures"),
        ({"event": "PromptSubmit", "prompt": "Run tests"},),
        transcript_timestamps=(1700000000.1, 1700000060.1),
        event_timestamps=(1700000120.05,),
    ) == ("Run tests", "Fix failures", "Run tests")

    # I04: unmatched hook between first and third preserves first as session goal.
    assert merge_session_requests(
        ("First", "Third"),
        (
            {"event": "PromptSubmit", "prompt": "Second"},
            {"event": "PromptSubmit", "prompt": "Third"},
        ),
        transcript_timestamps=(1700000000.1, 1700000120.1),
        event_timestamps=(1700000060.05, 1700000120.05),
    ) == ("First", "Second", "Third", "Third")

    # I01: older queued hook omitted from transcript stays before newer transcript entry.
    assert merge_session_requests(
        ("Newer prompt",),
        ({"event": "PromptSubmit", "prompt": "Older prompt"},),
        transcript_timestamps=(1700000300.1,),
        event_timestamps=(1700000000.05,),
    ) == ("Older prompt", "Newer prompt")

    # Untimed fallback appends hooks without misordering repeated or interleaved prompts.
    assert merge_session_requests(
        ("Run tests", "Fix failures"),
        ({"event": "PromptSubmit", "prompt": "Run tests"},),
    ) == ("Run tests", "Fix failures", "Run tests")
    assert merge_session_requests(
        ("First", "Third"),
        (
            {"event": "PromptSubmit", "prompt": "Second"},
            {"event": "PromptSubmit", "prompt": "Third"},
        ),
    ) == ("First", "Third", "Second", "Third")


def test_empty_pool_retry_with_unsent_posts_does_not_duplicate_activity(
    tmp_path: Path,
) -> None:
    cfg, synced, _, state = write_paths_config(tmp_path)
    init_v3_pool(synced, Pool.SYNCED)
    with _locked_session(state, SESSION) as st:
        st.delivery = SessionDelivery(
            batch="prior",
            round=1,
            log={},
            posts=[PendingPost("k1", "unsent text", [], {})],
        )
    ctx = _ctx(
        tmp_path,
        cfg,
        prompt="Follow-up",
        cursor=_Cursor(delta="Tool: Read a.py"),
    )
    first = requests(ctx)
    second = requests(ctx)
    assert getattr(first, "agentkit_helper_control", None) == "send_posts"
    assert getattr(second, "agentkit_helper_control", None) == "send_posts"
    saved = _load_session_state(_session_path(state, SESSION)).task
    assert saved.activity == "Tool: Read a.py"
