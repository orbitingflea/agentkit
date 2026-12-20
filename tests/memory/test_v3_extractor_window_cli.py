"""End-to-end built-in CLI integration tests for single-window extractor session reuse."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import FileSessionTarget
from agentkit.memory import (
    CompactorConfig,
    ExtractorConfig,
    HostConfig,
    HostIdentity,
    HostPaths,
    Pool,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    WriteLintConfig,
    extract_session,
    init_v3_pool,
)
from tests.memory.conftest import FakeCli

_CODEX_TID_1 = "019a0000-0000-7000-8000-000000000101"
_CODEX_TID_2 = "019a0000-0000-7000-8000-000000000102"


def _cli_reply(runner: str, sid: str, reply: str) -> bytes:
    if runner == "claude":
        rows: list[dict[str, Any]] = [
            {
                "subtype": "success",
                "is_error": False,
                "session_id": sid,
                "result": reply,
            }
        ]
    elif runner == "codex":
        rows = [
            {"type": "thread.started", "thread_id": sid},
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": reply},
            },
            {"type": "turn.completed"},
        ]
    else:
        rows = [
            {
                "event": "result",
                "result": {
                    "conversation_id": sid,
                    "status": "SUCCESS",
                    "response": reply,
                },
            }
        ]
    return b"".join(json.dumps(r).encode("utf-8") + b"\n" for r in rows)


def _draft(quote: str, *, line: int, summary: str) -> dict[str, Any]:
    return {
        "pool": "synced",
        "keywords": "rule, test",
        "summary": summary,
        "body": "Always apply the verified rule consistently across sessions.",
        "evidence": [{"line_start": line, "line_end": line, "quote": quote}],
        "revises": [],
    }


@pytest.mark.parametrize(
    ("runner", "sid1", "sid2", "resume_flag"),
    [
        ("claude", "c-win-1", "c-win-2", "--resume"),
        ("codex", _CODEX_TID_1, _CODEX_TID_2, "resume"),
        ("agy", "a-win-1", "a-win-2", "--conversation"),
    ],
)
def test_real_agentkit_session_resumes_in_window_and_resets_next_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: FakeCli,
    runner: str,
    sid1: str,
    sid2: str,
    resume_flag: str,
) -> None:
    monkeypatch.delenv("AGENTKIT_LAUNCH_HOOK", raising=False)
    monkeypatch.delenv("AGENT_LAUNCH_HOOK", raising=False)
    sys.modules.pop("agentkit.memory._builtin_runner", None)
    importlib.invalidate_caches()

    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    q1 = "Always lock synced before local to avoid deadlocks."
    q2 = "Always isolate SQLite paths per pytest xdist worker."
    tr = tmp_path / f"{runner}.jsonl"
    tr.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "role": "user",
                        "ts": "2026-12-17T10:00:00Z",
                        "content": q1 + " x" * 900,
                    }
                ),
                json.dumps(
                    {
                        "role": "user",
                        "ts": "2026-12-17T10:01:00Z",
                        "content": q2 + " y" * 900,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    fake_cli.play(
        _cli_reply(
            runner, sid1, json.dumps([_draft("missing quote", line=1, summary="Bad")])
        ),
        _cli_reply(
            runner,
            sid1,
            json.dumps([_draft(q1, line=1, summary="Lock synced before local")]),
        ),
        _cli_reply(
            runner,
            sid2,
            json.dumps([_draft(q2, line=2, summary="Isolate SQLite per worker")]),
        ),
    )

    cfg = HostConfig(
        host=HostIdentity(id="h1", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced), state_dir=state, sources=SourcesConfig()
        ),
        extractor=ExtractorConfig(
            profile=SeatProfile(name="ext", runner=runner, model="m-ext", effort="low"),
            chunk_step_tokens=600,
            chunk_overlap_tokens=300,
            idle_fallback_seconds=0.0,
        ),
        write_lint=WriteLintConfig(enabled=False, model_enabled=False),
        compactor=CompactorConfig(),
        custom_runners={},
    )
    out = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr)],
        session=f"sess-cli-{runner}",
        config=cfg,
        state_dir=state,
        auto_commit=False,
    )
    assert out.status == "applied"
    assert out.windows_processed == 2
    assert len(out.created_ids) == 2

    calls = fake_cli.calls
    assert len(calls) == 3

    # Call 0 (Window 1 Turn 1): fresh persistent session with full transcript window.
    assert resume_flag not in calls[0].argv
    assert "--no-session-persistence" not in calls[0].argv
    assert "--ephemeral" not in calls[0].argv
    assert "Transcript window:" in calls[0].prompt

    # Call 1 (Window 1 Turn 2): resumed sid1, same cwd, compact prompt without transcript.
    idx = calls[1].argv.index(resume_flag)
    assert calls[1].argv[idx + 1] == sid1
    assert calls[1].cwd == calls[0].cwd
    assert "Transcript window:" not in calls[1].prompt
    assert q1 not in calls[1].prompt

    # Call 2 (Window 2 Turn 1): fresh session (no resume), new cwd, overlap + summary present.
    assert resume_flag not in calls[2].argv
    assert calls[2].cwd != calls[0].cwd
    assert "Transcript window:" in calls[2].prompt
    assert "[READ-ONLY PRECEDING CONTEXT" in calls[2].prompt
    assert "Lock synced before local" in calls[2].prompt
