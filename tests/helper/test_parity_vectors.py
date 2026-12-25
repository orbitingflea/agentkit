"""Shared JSON parity vector tests for load_state (Python + Rust)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from agentkit.helper import Plugin, Post, _cli
from agentkit.helper._root import Root

PARITY_DIR = Path(__file__).resolve().parent / "parity"


def _load_vectors(name: str) -> list[dict[str, Any]]:
    payload = json.loads((PARITY_DIR / name).read_text("utf-8"))
    vectors = payload["vectors"]
    assert isinstance(vectors, list) and vectors
    return vectors


LOAD_STATE_VECTORS = _load_vectors("load_state.json")


@pytest.mark.parametrize("vec", LOAD_STATE_VECTORS, ids=lambda vec: str(vec["id"]))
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
    assert state["mark"].get("size_bytes", 0) == expected["size_bytes"]
    assert state["retry_at"] == expected["retry_at"]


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
