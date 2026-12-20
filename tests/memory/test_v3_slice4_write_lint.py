"""Tests for single-card soft write-lint reminder, force override, and fail-open logging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentkit.agent import FileSessionTarget
from agentkit.memory import (
    CompactorConfig,
    ExtractorConfig,
    HostConfig,
    HostIdentity,
    HostPaths,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    WriteLintConfig,
    extract_session,
    init_v3_pool,
)
from agentkit.memory._write_lint import (
    WRITE_LINT_LOG_FILENAME,
    check_deterministic_soft_lint,
)


def _cfg(
    synced: Path,
    state: Path,
    *,
    model_enabled: bool = False,
) -> HostConfig:
    ext = SeatProfile(
        name="extractor", runner="ext_runner", model="m-ext", effort="low"
    )
    wl = SeatProfile(
        name="write_lint", runner="wl_runner", model="m-haiku", effort="low"
    )
    return HostConfig(
        host=HostIdentity(id="h1", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced), state_dir=state, sources=SourcesConfig()
        ),
        extractor=ExtractorConfig(profile=ext, idle_fallback_seconds=0.0),
        write_lint=WriteLintConfig(
            enabled=True, model_enabled=model_enabled, profile=wl, timeout_seconds=5.0
        ),
        compactor=CompactorConfig(),
        custom_runners={},
    )


def _tr(path: Path, text: str) -> Path:
    path.write_text(
        json.dumps({"role": "user", "ts": "2026-12-13T10:00:00Z", "content": text})
        + "\n",
        encoding="utf-8",
    )
    return path


def _read_wl_log(state: Path) -> list[dict[str, Any]]:
    path = state / WRITE_LINT_LOG_FILENAME
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def test_deterministic_soft_write_lint_rules() -> None:
    w_prog = check_deterministic_soft_lint(
        summary="Merged PR #228 and completed step 2",
        body="Shipped PR #228 today.",
    )
    assert any(w.rule == "episodic_progress_log" for w in w_prog)

    w_multi = check_deterministic_soft_lint(
        summary="Various notes",
        body="## Topic A\nFact one.\n## Topic B\nFact two.",
    )
    assert any(w.rule == "multi_fact_bundle" for w in w_multi)

    w_dup = check_deterministic_soft_lint(
        summary="Isolate sqlite paths per pytest worker",
        body="Use tmp_path per worker.",
        session_summaries=[
            {"id": "s-03k9ma10001", "summary": "Isolate sqlite paths per pytest worker"}
        ],
    )
    assert any(w.rule == "session_near_duplicate" for w in w_dup)


def test_soft_write_lint_model_single_card_force_and_split(tmp_path: Path) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    quote = (
        "Always lock synced before local to prevent deadlock across dual-pool reads."
    )
    tr = _tr(tmp_path / "t.jsonl", quote)
    cfg = _cfg(synced, state, model_enabled=True)

    wl_prompts: list[str] = []
    ext_calls = 0

    def ext_runner(req: OrganizerRequest) -> OrganizerResult:
        nonlocal ext_calls
        ext_calls += 1
        if ext_calls == 1:
            return OrganizerResult(
                reply=json.dumps(
                    [
                        {
                            "pool": "synced",
                            "keywords": "lock order, synced, local",
                            "summary": "Lock synced before local on dual-pool access",
                            "body": "Acquire apply-synced.lock before apply-local.lock to guarantee deadlock freedom.",
                            "evidence": [
                                {"line_start": 1, "line_end": 1, "quote": quote}
                            ],
                        }
                    ]
                )
            )
        # Soft-lint review round: extractor confirms force with reason.
        assert "multi_fact_bundle" in req.prompt
        return OrganizerResult(
            reply=json.dumps(
                [
                    {
                        "pool": "synced",
                        "keywords": "lock order, synced, local",
                        "summary": "Lock synced before local on dual-pool access",
                        "body": "Acquire apply-synced.lock before apply-local.lock to guarantee deadlock freedom.",
                        "evidence": [{"line_start": 1, "line_end": 1, "quote": quote}],
                        "force": True,
                        "force_reason": "Single lock-ordering invariant; cannot be split.",
                    }
                ]
            )
        )

    def wl_runner(req: OrganizerRequest) -> OrganizerResult:
        wl_prompts.append(req.prompt)
        # Single-card only: zero conflict checking or catalog dumps in prompt.
        assert "conflicts" not in req.prompt.lower()
        assert "Delivered catalog" not in req.prompt
        return OrganizerResult(
            reply=json.dumps(
                {
                    "warnings": [
                        {
                            "rule": "multi_fact_bundle",
                            "reason": "Mentions two pools; confirm single invariant.",
                        }
                    ]
                }
            )
        )

    out = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr)],
        session="sess-wl-force",
        config=cfg,
        state_dir=state,
        runner_override={"ext_runner": ext_runner, "wl_runner": wl_runner},
        auto_commit=False,
    )
    assert out.status == "applied" and len(out.created_ids) == 1
    assert ext_calls == 2 and len(wl_prompts) == 1
    events = _read_wl_log(state)
    outcomes = [e["outcome"] for e in events]
    assert "warn" in outcomes and "force" in outcomes
    force_rec = next(e for e in events if e["outcome"] == "force")
    assert "Single lock-ordering invariant" in force_rec["force_reason"]


def test_soft_write_lint_model_error_fails_open_and_logs(tmp_path: Path) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    quote = "Prefer os.replace with fsync_dir for crash-safe state persistence."
    tr = _tr(tmp_path / "t.jsonl", quote)
    cfg = _cfg(synced, state, model_enabled=True)

    ext_calls = 0

    def ext_runner(_req: OrganizerRequest) -> OrganizerResult:
        nonlocal ext_calls
        ext_calls += 1
        return OrganizerResult(
            reply=json.dumps(
                [
                    {
                        "pool": "synced",
                        "keywords": "fsync, atomic, os.replace",
                        "summary": "Use os.replace with fsync_dir for durable writes",
                        "body": "Write temp files, fsync file, os.replace, and fsync the parent directory.",
                        "evidence": [{"line_start": 1, "line_end": 1, "quote": quote}],
                    }
                ]
            )
        )

    def failing_wl(_req: OrganizerRequest) -> OrganizerResult:
        return OrganizerResult(error_kind="timed_out", error_message="15s timeout")

    out = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr)],
        session="sess-wl-open",
        config=cfg,
        state_dir=state,
        runner_override={"ext_runner": ext_runner, "wl_runner": failing_wl},
        auto_commit=False,
    )
    # Hard-checked draft passes immediately on soft-lint model failure (fail-open).
    assert out.status == "applied" and len(out.created_ids) == 1
    assert ext_calls == 1
    events = _read_wl_log(state)
    err_rec = next(e for e in events if e["outcome"] == "error")
    assert err_rec["error_kind"] == "timed_out"
    assert "15s timeout" in err_rec["detail"]
