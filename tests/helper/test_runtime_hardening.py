"""Regression tests for receipt scoping, TTL rename, FIFO, overflow, and timeout logging."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import (
    Plugin,
    Post,
    _agent,
    _batch,
    _cli,
    _config,
    _deliver,
    _reply,
)
from agentkit.helper._root import Root


def _ev(**extra: Any) -> dict[str, Any]:
    return {
        "event": "Stop",
        "launch": "interactive-cli",
        "session_id": "s-hardening",
        **extra,
    }


def _reg(monkeypatch: pytest.MonkeyPatch, name: str, plugin: Plugin) -> str:
    mod = ModuleType(name)
    mod.PLUGIN = plugin  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, name, mod)
    return name


def _fake_open() -> Any:
    def _open(*_args: Any, **_kw: Any) -> Any:
        rec = SimpleNamespace(
            status="ok",
            reply="ok",
            usage=SimpleNamespace(context_tokens=1, cache_read_tokens=0),
        )
        return SimpleNamespace(
            session_id="resume-1",
            turn=lambda _p: SimpleNamespace(record=rec),
        )

    return _open


def test_receipt_scoping_ttl_rename_fifo_overflow_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clock = [1_000_000.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    inbox_log = tmp_path / "inbox.log"
    inbox_cmd = [
        sys.executable,
        "-c",
        "import sys; open(sys.argv[1], 'a').write(sys.stdin.read() + '\\n')",
        str(inbox_log),
    ]
    mod = _reg(
        monkeypatch,
        "hardening_plugin",
        Plugin(lambda c: "pre", lambda c: "go", lambda c, r: (Post("notice"),)),
    )
    conf: dict[str, Any] = {
        "inbox_cmd": inbox_cmd,
        "helper": {
            "light": {
                "workspace": "transcript",
                "launch": {"model": "m"},
            }
        },
        "plugin": {"p": {"entry": mod, "helper": "light"}},
    }
    monkeypatch.setattr(_agent, "open_session", _fake_open())

    # 1) Stale delivered receipt from an already-unlinked batch must not suppress a fresh batch,
    #    and a malformed queue item missing session_id is dead-lettered without blocking valid items.
    root = tmp_path / "state" / "agentkit-helper" / "s1" / "light"
    (root / "queue").mkdir(parents=True)
    tx = tmp_path / "tx.jsonl"
    tx.write_text("{}\n" * 5, encoding="utf-8")
    (root / "state.json").write_text(
        json.dumps({"delivered": ["p:#deadbeef"], "delivered_for": ["1.json"]}),
        encoding="utf-8",
    )
    (root / "queue" / "2.json").write_text(
        json.dumps(_ev(transcript_path=str(tx))), encoding="utf-8"
    )
    bad_ev = dict(_ev(transcript_path=str(tx)))
    del bad_ev["session_id"]
    (root / "queue" / "3.json").write_text(json.dumps(bad_ev), encoding="utf-8")
    _cli.run(root, conf)
    assert inbox_log.read_text("utf-8").splitlines() == ["notice"]
    assert (root / "queue" / "3.dead").is_file()

    # 2) Failed .dead rename on TTL expiry retains first_fail and retry_at.
    r_ttl = tmp_path / "state" / "agentkit-helper" / "s3" / "light"
    (r_ttl / "queue").mkdir(parents=True)
    q_item = r_ttl / "queue" / "1.json"
    q_item.write_text(json.dumps(_ev()), encoding="utf-8")
    q_item.with_suffix(".dead").mkdir()
    st_init = Root(r_ttl).load()
    st_init["first_fail"] = {"1.json": clock[0] - _config.BATCH_TTL_S - 1}
    Root(r_ttl).save(st_init)
    _cli.run(r_ttl, {})
    st_ttl = Root(r_ttl).load()
    assert q_item.exists()
    assert "1.json" in st_ttl["first_fail"]
    assert st_ttl["retry_at"] > clock[0]

    # 3) Named pipe (FIFO) at transcript_path is rejected without blocking and arms retry.
    r_fifo = tmp_path / "state" / "agentkit-helper" / "s4" / "light"
    (r_fifo / "queue").mkdir(parents=True)
    fifo = tmp_path / "pipe.jsonl"
    os.mkfifo(fifo)
    (r_fifo / "queue" / "1.json").write_text(
        json.dumps(_ev(transcript_path=str(fifo))), encoding="utf-8"
    )
    _cli.run(r_fifo, conf)
    assert Root(r_fifo).load()["retry_at"] > clock[0]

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
    r_arr = tmp_path / "state" / "agentkit-helper" / "s5" / "light"
    (r_arr / "queue").mkdir(parents=True)
    old_f = r_arr / "queue" / "1.json"
    old_f.write_text(json.dumps(_ev()), encoding="utf-8")
    st_arr = Root(r_arr).load()
    st_arr["first_fail"] = {"1.json": clock[0] - _config.BATCH_TTL_S - 1}
    Root(r_arr).save(st_arr)

    turns_run = 0

    def _open_fail_and_arrive(*_a: Any, **_kw: Any) -> Any:
        nonlocal turns_run
        turns_run += 1
        (r_arr / "queue" / "2.json").write_text(json.dumps(_ev()), encoding="utf-8")
        rec = SimpleNamespace(
            status="error",
            reply="",
            usage=SimpleNamespace(context_tokens=1, cache_read_tokens=0),
        )
        return SimpleNamespace(
            session_id="r-arr", turn=lambda _p: SimpleNamespace(record=rec)
        )

    conf_empty: dict[str, Any] = {
        "inbox_cmd": inbox_cmd,
        "helper": {
            "light": {
                "workspace": "empty",
                "launch": {"model": "m"},
            }
        },
        "plugin": {"p": {"entry": mod, "helper": "light"}},
    }
    monkeypatch.setattr(_agent, "open_session", _open_fail_and_arrive)
    _cli.run(r_arr, conf_empty)
    assert turns_run == 1
    assert (r_arr / "queue" / "1.dead").is_file()
    assert (r_arr / "queue" / "2.json").is_file()
    assert Root(r_arr).load()["retry_at"] == clock[0] + _config.RETRY_S

    # 7) Distinct plugins whose names share a colon prefix get distinct keyless receipts.
    colon_root = Root(tmp_path / "state" / "agentkit-helper" / "s6" / "light")
    colon_root.path.mkdir(parents=True, exist_ok=True)
    st_colon = colon_root.load()
    logger = logging.getLogger(__name__)
    before_count = len(inbox_log.read_text("utf-8").splitlines())
    _batch.deliver_post(
        Post("same-text"),
        "bridge:alpha:",
        _ev(),
        st_colon,
        {"inbox_cmd": inbox_cmd},
        root=colon_root,
        log=logger,
    )
    _batch.deliver_post(
        Post("same-text"),
        "bridge:beta:",
        _ev(),
        st_colon,
        {"inbox_cmd": inbox_cmd},
        root=colon_root,
        log=logger,
    )
    assert inbox_log.read_text("utf-8").splitlines()[before_count:] == [
        "same-text",
        "same-text",
    ]

    # 8) NUL byte in transcript_path dead-letters cleanly; workspace=empty ignores dir transcript_path.
    r_nul = tmp_path / "state" / "agentkit-helper" / "s8" / "light"
    (r_nul / "queue").mkdir(parents=True)
    (r_nul / "queue" / "1.json").write_text(
        json.dumps(_ev(transcript_path="/tmp/bad\x00path")), encoding="utf-8"
    )
    (r_nul / "queue" / "2.json").write_text(
        json.dumps(_ev(transcript_path=str(tmp_path))), encoding="utf-8"
    )
    before_nul = len(inbox_log.read_text("utf-8").splitlines())
    monkeypatch.setattr(_agent, "open_session", _fake_open())
    _cli.run(r_nul, conf_empty)
    assert (r_nul / "queue" / "1.dead").is_file()
    assert not (r_nul / "queue" / "2.json").exists()
    assert inbox_log.read_text("utf-8").splitlines()[before_nul:] == ["notice"]

    # 9) Fenced merged reply accepts Unicode whitespace (e.g. NBSP) after ```json.
    parsed_nbsp = _reply._parse_merged_reply(
        '```json\u00a0\n{"a": "ok", "b": 1}\n```', ("a", "b")
    )
    assert parsed_nbsp == {"a": "ok", "b": 1}
