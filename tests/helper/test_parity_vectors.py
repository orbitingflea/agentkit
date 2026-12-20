"""Shared JSON parity vector tests for load_state and due (Python + Rust)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from agentkit.helper import Plugin, Post, _cli, _fs
from agentkit.helper._cli import due
from agentkit.helper._config import RETRY_S
from agentkit.helper._root import Root

PARITY_DIR = Path(__file__).resolve().parent / "parity"


def _load_vectors(name: str) -> list[dict[str, Any]]:
    payload = json.loads((PARITY_DIR / name).read_text("utf-8"))
    vectors = payload["vectors"]
    assert isinstance(vectors, list) and vectors
    return vectors


LOAD_STATE_VECTORS = _load_vectors("load_state.json")
DUE_VECTORS = _load_vectors("due.json")


def _vector_id(vec: dict[str, Any]) -> str:
    defect = vec.get("defect")
    return f"{vec['id']}[{defect}]" if defect else str(vec["id"])


@pytest.mark.parametrize("vec", LOAD_STATE_VECTORS, ids=_vector_id)
def test_load_state_parity_vector(
    vec: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    raw_json = vec["raw_json"]
    if raw_json is not None:
        (root / "state.json").write_text(raw_json, encoding="utf-8")

    now = float(vec["now"])
    monkeypatch.setattr(time, "time", lambda: now)
    state = Root(root).load()

    expected = vec["expected"]
    assert state["mark"].get("ran_at", 0.0) == expected["ran_at"]
    assert _cli._mark_byte_offset(state["mark"]) == expected["size_bytes"]
    assert state["retry_at"] == expected["retry_at"]


@pytest.mark.parametrize("vec", DUE_VECTORS, ids=_vector_id)
def test_due_parity_vector(
    vec: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = float(vec["now"])
    monkeypatch.setattr(time, "time", lambda: now)
    actual = due(
        vec["helper_cfg"],
        vec["event"],
        vec["mark"],
        int(vec["transcript_size"]),
    )
    assert actual is vec["expected"]


def test_future_timestamp_clamp_does_not_slide_with_clock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Corrupt future retry_at and ran_at reset to 0.0 instead of sliding forward with now."""
    root = tmp_path / "root"
    root.mkdir()
    clock = [1_000.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])

    corrupt_retry_at = clock[0] + RETRY_S + 500.0
    (root / "state.json").write_text(
        json.dumps({"mark": {"ran_at": 1_060.0}, "retry_at": corrupt_retry_at}),
        encoding="utf-8",
    )
    st1 = Root(root).load()
    assert st1["retry_at"] == 0.0
    assert st1["mark"]["ran_at"] == 0.0

    helper_cfg = {
        "launches": ["t3-thread"],
        "when": [{"events": ["PostTool"], "every_s": 30}],
    }
    ev = {"event": "PostTool", "launch": "t3-thread"}
    assert due(helper_cfg, ev, st1["mark"], 200) is True

    clock[0] += 30.0
    st2 = Root(root).load()
    assert st2["retry_at"] == 0.0
    assert st2["mark"]["ran_at"] == 0.0
    assert due(helper_cfg, ev, st2["mark"], 200) is True


def test_python_past_timestamps_clamp_to_now_on_ntp_step_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NTP backward step clamps talk/posted/first_fail to now, resets ran_at to 0.0, preserves retry_at."""
    root = tmp_path / "root"
    root.mkdir()
    now = 1_000.0
    monkeypatch.setattr(time, "time", lambda: now)
    future = now + 30.0
    (root / "state.json").write_text(
        json.dumps(
            {
                "talk": {
                    "fingerprint": "fp",
                    "resume_id": "sid",
                    "turns": 2,
                    "at": future,
                },
                "mark": {"ran_at": future},
                "posted": {"p:k": future},
                "first_fail": {"e1.json": future},
                "retry_at": future,
            }
        ),
        encoding="utf-8",
    )
    state = Root(root).load()
    assert state["talk"] is not None
    assert state["talk"]["at"] == now
    assert state["mark"]["ran_at"] == 0.0
    assert state["posted"]["p:k"] == now
    assert state["first_fail"]["e1.json"] == now
    assert state["retry_at"] == future


def test_clamp_past_ts_and_clamp_deadline_ts_contract() -> None:
    """clamp_past_ts bounds to min(ts, now); clamp_deadline_ts resets past now + horizon."""
    now = 1_000.0
    assert _fs.clamp_past_ts(950.0, now) == 950.0
    assert _fs.clamp_past_ts(now, now) == now
    assert _fs.clamp_past_ts(now + 30.0, now) == now
    assert _fs.clamp_past_ts(1e12, now) == now
    for bad in (
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "100",
        None,
        10**400,
    ):
        assert _fs.clamp_past_ts(bad, now) == 0.0

    assert _fs.clamp_deadline_ts(950.0, now, RETRY_S) == 950.0
    assert _fs.clamp_deadline_ts(now + RETRY_S, now, RETRY_S) == now + RETRY_S
    assert _fs.clamp_deadline_ts(now + RETRY_S + 0.1, now, RETRY_S) == 0.0
    assert _fs.clamp_deadline_ts(1e12, now, RETRY_S) == 0.0
    for bad in (
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        False,
        "100",
        None,
        10**400,
    ):
        assert _fs.clamp_deadline_ts(bad, now, RETRY_S) == 0.0


def test_ntp_backward_step_preserves_cooldown_and_batch_ttl(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    inbox: Any,
    plugin: Any,
) -> None:
    """Backward NTP clock step does not wipe cooldowns or TTL-expire retained batches."""
    clock.set(1_000_000.0)
    mod = plugin.register(
        Plugin(
            lambda c: "pre",
            lambda c: "go",
            lambda c, r: (Post("nudge", "k1", cooldown_s=60.0),),
        )
    )
    conf = tree.conf({"p": mod}, inbox_cmd=inbox.cmd)
    root = tree.root_for("s-ntp-cd", "light")
    fake_agent.add_turn("ok", context_tokens=10)
    fake_agent.add_turn("ok", context_tokens=10)

    tree.enqueue("s-ntp-cd", "light", tree.event(session_id="sess-ntp"), name="1.json")
    _cli.run(root, conf)
    assert inbox.texts() == ["nudge"]

    # Step clock backward 30s: posted["p:k1"] clamps to now, keeping cooldown active.
    clock.set(999_970.0)
    tree.enqueue("s-ntp-cd", "light", tree.event(session_id="sess-ntp"), name="2.json")
    _cli.run(root, conf)
    assert inbox.texts() == ["nudge"]

    # Retained batch with first_fail ahead of clock clamps to now instead of TTL-expiring.
    root_ttl = tree.root_for("s-ntp-ttl", "light")
    tree.enqueue(
        "s-ntp-ttl", "light", tree.event(session_id="sess-ntp-ttl"), name="1.json"
    )
    tree.write_state(root_ttl, {"first_fail": {"1.json": 1_000_000.0}})
    fake_agent.add_turn("err", status="error")
    _cli.run(root_ttl, conf)
    assert tree.dead_files(root_ttl) == []
    assert tree.queue_files(root_ttl) == ["1.json"]
    assert Root(root_ttl).load()["first_fail"] == {"1.json": 999_970.0}
