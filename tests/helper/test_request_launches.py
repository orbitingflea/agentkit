"""Tests for requests that select their own launch and for the request texts of a cursor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import FileSessionTarget
from agentkit.helper import BatchRequest, Plugin, _agent, _cli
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
