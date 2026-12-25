"""Regression tests for receipt scoping, TTL rename, FIFO, overflow, and timeout logging."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from typing import Any

import pytest

from agentkit.helper import (
    Plugin,
    Post,
    _batch,
    _cli,
    _config,
    _deliver,
    _reply,
)
from agentkit.helper._root import Root


def test_receipt_scoping_ttl_rename_fifo_overflow_and_timeout(
    tree: Any,
    clock: Any,
    inbox: Any,
    plugin: Any,
    fake_agent: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock.set(1_000_000.0)
    mod = plugin.register(
        Plugin(lambda c: "pre", lambda c: "go", lambda c, r: (Post("notice"),))
    )
    conf = tree.conf({"p": mod}, workspace="transcript", inbox_cmd=inbox.cmd)
    conf_empty = tree.conf({"p": mod}, workspace="empty", inbox_cmd=inbox.cmd)

    # 1) Stale delivered receipt from an already-unlinked batch must not suppress a fresh batch,
    #    and a malformed queue item missing session_id is dead-lettered without blocking valid items.
    root = tree.root_for("s1", "light")
    tx = tree.write_transcript("tx.jsonl", ["a", "b", "c", "d", "e"])
    tree.write_state(root, {"delivered": ["p:#deadbeef"], "delivered_for": ["1.json"]})
    ev_tx = tree.event(session_id="s-hardening", transcript_path=str(tx))
    tree.enqueue("s1", "light", ev_tx, name="2.json")
    bad_ev = {k: v for k, v in ev_tx.items() if k != "session_id"}
    tree.enqueue("s1", "light", bad_ev, name="3.json")
    fake_agent.add_turn("ok", next_sid="resume-1", context_tokens=1)
    _cli.run(root, conf)
    assert inbox.texts() == ["notice"]
    assert tree.dead_files(root) == ["3.dead"]

    # 2) Failed .dead rename on TTL expiry retains first_fail and retry_at.
    r_ttl = tree.enqueue_root(
        "s3", "light", tree.event(session_id="s-hardening"), name="1.json"
    )
    q_item = r_ttl / "queue" / "1.json"
    q_item.with_suffix(".dead").mkdir()
    st_init = Root(r_ttl).load()
    st_init["first_fail"] = {"1.json": clock.now - _config.BATCH_TTL_S - 1}
    Root(r_ttl).save(st_init)
    _cli.run(r_ttl, {})
    st_ttl = Root(r_ttl).load()
    assert q_item.exists()
    assert "1.json" in st_ttl["first_fail"]
    assert st_ttl["retry_at"] > clock.now

    # 3) Named pipe (FIFO) at transcript_path is rejected without blocking and arms retry.
    fifo = tree.tmp / "pipe.jsonl"
    os.mkfifo(fifo)
    r_fifo = tree.enqueue_root(
        "s4",
        "light",
        tree.event(session_id="s-hardening", transcript_path=str(fifo)),
        name="1.json",
    )
    _cli.run(r_fifo, conf)
    assert Root(r_fifo).load()["retry_at"] > clock.now

    # 4) Huge JSON int timestamp does not raise OverflowError.
    (r_fifo / "state.json").write_text(
        json.dumps({"retry_at": 10**400}), encoding="utf-8"
    )
    assert Root(r_fifo).load()["retry_at"] == 0.0

    # 5) TimeoutExpired logs captured stdout and stderr before re-raising.
    def _timeout(*_a: Any, **_kw: Any) -> Any:
        raise subprocess.TimeoutExpired(
            cmd=["inbox"], timeout=15, output=b"partial-out\n", stderr=b"partial-err\n"
        )

    with monkeypatch.context() as mp:
        mp.setattr("agentkit.helper._deliver.subprocess.run", _timeout)
        with (
            caplog.at_level(logging.ERROR),
            pytest.raises(subprocess.TimeoutExpired),
        ):
            _deliver.send(
                Post("hi", "k-to"),
                "s-hardening",
                {"inbox_cmd": ["inbox"]},
                key="p:k-to",
            )
    assert any(
        "partial-out" in r.message and "partial-err" in r.message
        for r in caplog.records
    )

    # 6) Expiring an old item while a fresh item arrives during the turn keeps 60s retry backoff.
    r_arr = tree.enqueue_root(
        "s5", "light", tree.event(session_id="s-hardening"), name="1.json"
    )
    st_arr = Root(r_arr).load()
    st_arr["first_fail"] = {"1.json": clock.now - _config.BATCH_TTL_S - 1}
    Root(r_arr).save(st_arr)
    turns_before = len(fake_agent.session_turns)
    fake_agent.add_turn(
        "",
        status="error",
        context_tokens=1,
        on_turn=lambda: tree.enqueue(
            "s5", "light", tree.event(session_id="s-hardening"), name="2.json"
        ),
    )
    _cli.run(r_arr, conf_empty)
    assert len(fake_agent.session_turns) == turns_before + 1
    assert tree.dead_files(r_arr) == ["1.dead"]
    assert tree.queue_files(r_arr) == ["2.json"]
    assert Root(r_arr).load()["retry_at"] == clock.now + _config.RETRY_S

    # 7) Distinct plugins whose names share a colon prefix get distinct keyless receipts.
    colon_root = Root(tree.root_for("s6", "light"))
    colon_root.path.mkdir(parents=True, exist_ok=True)
    st_colon = colon_root.load()
    logger = logging.getLogger(__name__)
    before_count = len(inbox.texts())
    for key in ("bridge:alpha:", "bridge:beta:"):
        _batch.deliver_post(
            Post("same-text"),
            key,
            tree.event(session_id="s-hardening"),
            st_colon,
            {"inbox_cmd": inbox.cmd},
            root=colon_root,
            log=logger,
        )
    assert inbox.texts()[before_count:] == ["same-text", "same-text"]

    # 8) NUL byte in transcript_path dead-letters cleanly; workspace=empty ignores dir transcript_path.
    r_nul = tree.enqueue_root(
        "s8",
        "light",
        tree.event(session_id="s-hardening", transcript_path="/tmp/bad\x00path"),
        name="1.json",
    )
    tree.enqueue(
        "s8",
        "light",
        tree.event(session_id="s-hardening", transcript_path=str(tree.tmp)),
        name="2.json",
    )
    before_nul = len(inbox.texts())
    fake_agent.add_turn("ok", next_sid="resume-1", context_tokens=1)
    _cli.run(r_nul, conf_empty)
    assert tree.dead_files(r_nul) == ["1.dead"]
    assert tree.queue_files(r_nul) == []
    assert inbox.texts()[before_nul:] == ["notice"]

    # 9) Fenced merged reply accepts Unicode whitespace (e.g. NBSP) after ```json.
    parsed_nbsp = _reply._parse_merged_reply(
        '```json\u00a0\n{"a": "ok", "b": 1}\n```', ("a", "b")
    )
    assert parsed_nbsp == {"a": "ok", "b": 1}
