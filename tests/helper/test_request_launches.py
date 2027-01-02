"""Tests for requests that select their own launch and for the request texts of a cursor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import FileSessionTarget
from agentkit.helper import BatchRequest, LaunchBudget, Plugin, Post, _agent, _cli
from agentkit.helper._launch import parse_request_launches
from agentkit.helper._root import Root
from agentkit.helper._transcript import StreamSnapshot, read_snapshot
from tests.helper._support import fake_run_once, helper_conf, make_result


@pytest.fixture
def run_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plugin: Any) -> Any:
    """Run one batch of two requests and return its result and the model of each request."""

    def _run(request_launches: Any) -> tuple[bool, dict[str, str]]:
        models: dict[str, str] = {}

        def _reply(helper: Any, _m: Any, _c: Any, _t: Any, prompt: str, _s: Any) -> Any:
            models[prompt] = helper["launch"]["model"]
            return make_result(call_id=prompt, reply="r")

        monkeypatch.setattr(_agent, "run_once", fake_run_once(_reply))
        mod = plugin.register(
            Plugin(
                lambda _ctx: "",
                lambda _ctx: None,
                lambda _ctx, _results: (),
                requests=lambda _ctx: (
                    BatchRequest("a", None, "scan"),
                    BatchRequest("b", None, "check", launch="check"),
                ),
            ),
            name="request_launches",
        )
        root = tmp_path / "state" / "agentkit-helper" / "7280" / "batch"
        (root / "queue").mkdir(parents=True)
        event = {"event": "Stop", "launch": "t3-thread", "session_id": "s-launch"}
        (root / "queue" / "1.json").write_text(json.dumps(event), encoding="utf-8")
        conf = helper_conf(
            {"p": mod},
            helper="batch",
            stateless=True,
            launch={"runner": "claude", "model": "small"},
            **request_launches,
        )
        done = _cli.batch(root, conf)
        assert Root(root).queued() is not done
        return done, models

    return _run


def test_a_request_uses_the_launch_that_it_names(run_batch: Any) -> None:
    launches = {"check": {"runner": "claude", "model": "large"}}
    done, models = run_batch({"request_launches": launches})
    assert done and models == {"scan": "small", "check": "large"}


def test_an_undefined_launch_name_uses_the_launch_of_the_helper(run_batch: Any) -> None:
    done, models = run_batch({})
    assert done and models == {"scan": "small", "check": "small"}


def test_invalid_request_launches_keep_the_batch(
    run_batch: Any, caplog: pytest.LogCaptureFixture
) -> None:
    done, models = run_batch({"request_launches": ["large"]})
    assert not done and models == {}
    assert "invalid request_launches config" in caplog.text


def test_empty_key_in_request_launches_is_rejected_and_preserves_default_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plugin: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(ValueError, match="empty"):
        parse_request_launches({"": {"runner": "claude", "model": "big"}})
    with pytest.raises(TypeError, match="strings"):
        parse_request_launches({1: {"runner": "claude", "model": "big"}})

    seen_budgets: list[dict[str, LaunchBudget]] = []
    calls: list[str] = []

    def _reply(_h: Any, _m: Any, _c: Any, _t: Any, prompt: str, _s: Any) -> Any:
        calls.append(prompt)
        return make_result(call_id=prompt, reply="ok")

    monkeypatch.setattr(_agent, "run_once", fake_run_once(_reply))
    mod = plugin.register(
        Plugin(
            lambda _ctx: "",
            lambda _ctx: None,
            lambda _ctx, _results: (),
            requests=lambda ctx: (
                seen_budgets.append(dict(ctx.request_prompt_budgets))
                or (BatchRequest("c", "sys", "check", launch="check"),)
            ),
        ),
        name="request_launches_empty_key",
    )
    root = tmp_path / "state" / "agentkit-helper" / "7280" / "batch"
    (root / "queue").mkdir(parents=True)
    event = {"event": "Stop", "launch": "t3-thread", "session_id": "s-empty-key"}
    (root / "queue" / "1.json").write_text(json.dumps(event), encoding="utf-8")
    conf = helper_conf(
        {"p": mod},
        helper="batch",
        stateless=True,
        launch={
            "runner": "claude",
            "model": "claude-haiku-5-5",
            "max_input_tokens": 12_000,
        },
        request_launches={
            "": {
                "runner": "claude",
                "model": "claude-sonnet-5-6",
                "max_input_tokens": 0,
            }
        },
    )
    assert _cli.batch(root, conf) is False
    assert calls == []
    assert seen_budgets == [{"": LaunchBudget(11_000, 8_000)}]
    assert "invalid request_launches config" in caplog.text


def test_cursor_has_the_full_requests_after_the_seen_line(tmp_path: Path) -> None:
    transcript = tmp_path / "tx.jsonl"
    long_request = "Fix the login page. " * 100
    rows = [
        {"role": "user", "content": "Old request"},
        {"role": "user", "content": long_request.strip()},
        {"role": "assistant", "content": "I read the code."},
    ]
    transcript.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    snapshot = read_snapshot(
        FileSessionTarget.from_input(transcript), {}, {}, transcript, {}, now=0
    )
    assert isinstance(snapshot, StreamSnapshot)
    assert snapshot.cursor(1).requests == (long_request.strip(),)
    assert snapshot.cursor(3).requests == ()


def test_ctx_exposes_per_launch_prompt_budgets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plugin: Any
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    seen: list[Any] = []

    def _reply(_h: Any, _m: Any, _c: Any, _t: Any, prompt: str, _s: Any) -> Any:
        return make_result(call_id=prompt, reply="ok")

    monkeypatch.setattr(_agent, "run_once", fake_run_once(_reply))
    mod = plugin.register(
        Plugin(
            lambda _ctx: "",
            lambda _ctx: None,
            lambda _ctx, _results: (),
            requests=lambda ctx: (
                seen.append(ctx) or (BatchRequest("a", "sys", "scan"),)
            ),
        ),
        name="request_launch_limits",
    )
    root = tmp_path / "state" / "agentkit-helper" / "7280" / "batch"
    (root / "queue").mkdir(parents=True)
    event = {"event": "Stop", "launch": "t3-thread", "session_id": "s-limits"}
    (root / "queue" / "1.json").write_text(json.dumps(event), encoding="utf-8")
    conf = helper_conf(
        {"p": mod},
        helper="batch",
        stateless=True,
        launch={"runner": "claude", "model": "claude-haiku-5-5"},
        request_launches={
            "check": {"runner": "codex", "model": "gpt-5", "max_input_tokens": 12_000},
            "mixed": [
                {
                    "weight": 1,
                    "runner": "claude",
                    "model": "claude-sonnet-5-6",
                    "max_input_tokens": 4_000,
                },
                {
                    "weight": 1,
                    "runner": "codex",
                    "model": "gpt-5",
                    "max_input_tokens": 10_000,
                },
            ],
            "unlimited": {
                "runner": "claude",
                "model": "claude-sonnet-5-6",
                "max_input_tokens": 0,
            },
        },
    )
    assert _cli.batch(root, conf) is True
    assert len(seen) == 1
    ctx = seen[0]
    assert ctx.max_input_tokens == 95_000
    assert dict(ctx.request_prompt_budgets) == {
        "": LaunchBudget(94_000, 91_000),
        "check": LaunchBudget(7_998, 8_000),
        "mixed": LaunchBudget(3_000, 0),
        "unlimited": LaunchBudget(None, None),
    }


def test_request_budget_includes_readonly_and_mcp_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plugin: Any
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    seen: list[Any] = []
    monkeypatch.setattr(
        _agent,
        "run_once",
        fake_run_once(
            lambda _h, _m, _c, _t, prompt, _s: make_result(call_id=prompt, reply="ok")
        ),
    )
    mod = plugin.register(
        Plugin(
            lambda _ctx: "",
            lambda _ctx: None,
            lambda _ctx, _results: (),
            mcp_tools=("mcp_a", "mcp_b"),
            requests=lambda ctx: (
                seen.append(ctx) or (BatchRequest("a", "sys", "scan"),)
            ),
        ),
        name="request_launch_tool_overhead",
    )
    root = tmp_path / "state" / "agentkit-helper" / "7280" / "batch"
    (root / "queue").mkdir(parents=True)
    transcript = tmp_path / "tx.jsonl"
    transcript.write_text('{"role":"user","content":"hi"}\n', encoding="utf-8")
    event = {
        "event": "Stop",
        "launch": "standalone",
        "session_id": "s-overhead",
        "transcript_path": str(transcript),
    }
    (root / "queue" / "1.json").write_text(json.dumps(event), encoding="utf-8")
    conf = helper_conf(
        {"p": mod},
        workspace="transcript",
        helper="batch",
        stateless=True,
        launch={"runner": "claude", "model": "claude-haiku-5-5"},
        request_launches={
            "check": {
                "runner": "agy",
                "model": "gemini-4-neon",
                "max_input_tokens": 20_000,
            }
        },
    )
    assert _cli.batch(root, conf) is True
    assert dict(seen[0].request_prompt_budgets) == {
        "": LaunchBudget(89_000, 86_000),
        "check": LaunchBudget(10_998, 11_000),
    }


def test_invalid_request_launches_still_allows_idle_and_saved_posts(
    tmp_path: Path, plugin: Any
) -> None:
    class _SendPosts:
        agentkit_helper_control = "send_posts"

        def __init__(self, posts: tuple[Post, ...]) -> None:
            self.posts = posts

    def _make_requests(val: Any) -> Any:
        return lambda _ctx: val

    for mode, returns in (("idle", ()), ("posts", _SendPosts((Post("saved", "k1"),)))):
        mod = plugin.register(
            Plugin(
                lambda _ctx: "",
                lambda _ctx: None,
                lambda _ctx, _results: (),
                requests=_make_requests(returns),
            ),
            name=f"invalid_launches_{mode}",
        )
        root = tmp_path / "state" / "agentkit-helper" / f"7280-{mode}" / "batch"
        (root / "queue").mkdir(parents=True)
        event = {"event": "Stop", "launch": "t3-thread", "session_id": f"s-{mode}"}
        (root / "queue" / "1.json").write_text(json.dumps(event), encoding="utf-8")
        conf = helper_conf(
            {"p": mod},
            helper="batch",
            inbox_cmd=["true"],
            stateless=True,
            request_launches={"check": "bad"},
        )
        assert _cli.batch(root, conf) is True
        assert not Root(root).queued()


def test_requests_retry_batch_and_event_and_cursor_timestamps(
    tmp_path: Path, plugin: Any
) -> None:
    transcript = tmp_path / "tx.jsonl"
    rows = [
        {"role": "user", "ts": "2026-12-31T10:00:00.250Z", "content": "One"},
        {"role": "user", "content": "Untimed"},
    ]
    transcript.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    snapshot = read_snapshot(
        FileSessionTarget.from_input(transcript), {}, {}, transcript, {}, now=0
    )
    assert isinstance(snapshot, StreamSnapshot)
    assert snapshot.cursor(0).request_timestamps == (1798711200.25, None)

    class _RetryBatch:
        agentkit_helper_control = "retry_batch"
        reason = "transient save error"

    seen: list[Any] = []

    def _requests(ctx: Any) -> Any:
        seen.append(ctx.event_timestamps)
        return _RetryBatch()

    mod = plugin.register(
        Plugin(
            lambda _ctx: "",
            lambda _ctx: None,
            lambda _ctx, _results: (),
            requests=_requests,
        ),
        name="retry_in_requests",
    )
    root = tmp_path / "state" / "agentkit-helper" / "7282" / "batch"
    (root / "queue").mkdir(parents=True)
    event = {"event": "PromptSubmit", "session_id": "s-ts", "prompt": "hi"}
    (root / "queue" / "1798711200050000000.42.abcd.json").write_text(
        json.dumps(event), encoding="utf-8"
    )
    conf = helper_conf({"p": mod}, helper="batch", stateless=True)
    assert _cli.batch(root, conf) is False
    assert seen == [(1798711200.05,)]
    assert Root(root).queued()
    assert Root(root).load()["crashes"] == {}
