"""Tests for what a helper records before it asks whether the bookmark moves."""

from __future__ import annotations

import json
from typing import Any

import pytest

from agentkit import agent
from agentkit.helper import BatchRequest, Plugin, _batch, _cli, _config


def test_plugin_that_finished_without_the_transcript_runs_again_with_it(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    plugin: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock.set(1_000_000.0)
    fails = [True]
    saw_transcript: list[bool] = []

    def _first(_c: Any) -> str:
        if fails[0]:
            raise RuntimeError("prompt boom")
        return "p1"

    def _second(c: Any) -> str:
        saw_transcript.append(c.cursor is not None)
        return "p2"

    m1 = plugin.register(Plugin(lambda _c: "PRE", _first, lambda _c, _r: ()))
    m2 = plugin.register(Plugin(lambda _c: "PRE", _second, lambda _c, _r: ()))
    conf = tree.conf({"p1": m1, "p2": m2}, workspace="empty")
    tx = tree.write_transcript("lost.jsonl", ["L1"])
    root = tree.root_for("s-lost", "light")
    tree.enqueue(
        "s-lost",
        "light",
        tree.event(session_id="s-lost", transcript_path=str(tx)),
        name="1.json",
    )
    assert _cli.batch(root, conf) is False

    def _unreadable(*_args: Any) -> Any:
        raise OSError("unreadable")

    clock.advance(_config.RETRY_S + 1.0)
    with monkeypatch.context() as patch:
        patch.setattr(_batch, "read_snapshot", _unreadable)
        assert _cli.batch(root, conf) is False

    fails[0] = False
    clock.advance(_config.RETRY_S + 1.0)
    fake_agent.add_turn(json.dumps({"p1": "a", "p2": "b"}))
    assert _cli.batch(root, conf) is True
    assert saw_transcript == [True, False, True]


@pytest.mark.parametrize("is_batch", [False, True])
def test_finished_plugin_does_not_run_again_after_the_reader_failed(
    is_batch: bool,
    tree: Any,
    fake_agent: Any,
    clock: Any,
    plugin: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock.set(1_000_000.0)
    replies: list[Any] = []

    def _handle(_c: Any, r: Any) -> tuple[()]:
        replies.append(r)
        return ()

    item = Plugin(lambda _c: "PRE", lambda _c: "go", _handle)
    if is_batch:
        requests = [BatchRequest("only", None, "go")]
        item = item._replace(prompt=lambda _c: None, requests=lambda _c: requests)
    conf = tree.conf({"p": plugin.register(item)}, workspace="transcript")
    conf["helper"]["light"]["stateless"] = is_batch
    tx = tree.write_transcript("reader.jsonl", ["L1"])
    root = tree.root_for("s-reader", "light")
    tree.enqueue(
        "s-reader",
        "light",
        tree.event(session_id="s-reader", transcript_path=str(tx)),
        name="1.json",
    )

    def _broken(*_args: Any, **_kwargs: Any) -> Any:
        raise agent.SessionViewError("reader is gone")

    with monkeypatch.context() as patch:
        patch.setattr(agent, "settle_round", _broken)
        assert _cli.batch(root, conf) is False
    assert tree.queue_files(root) == ["1.json"]

    clock.advance(_config.RETRY_S + 1.0)
    assert _cli.batch(root, conf) is True
    assert len(replies) == 1
