"""Unit tests for single-window extractor session reuse and fallback behavior."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from agentkit.agent import FileSessionTarget
from agentkit.memory import (
    ORGANIZER_ENV_VAR,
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
    append_item,
    extract_session,
    init_v3_pool,
    load_routing,
    mint_repo_source,
    show_source,
)
from tests.memory.conftest import record_injected


def _cfg(
    synced: Path,
    state: Path,
    *,
    runner: str = "claude",
    step_tokens: int = 30_000,
    overlap_tokens: int = 10_000,
    write_lint: bool = False,
) -> HostConfig:
    ext = SeatProfile(name="extractor", runner=runner, model="m-ext", effort="low")
    return HostConfig(
        host=HostIdentity(id="h1", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced), state_dir=state, sources=SourcesConfig()
        ),
        extractor=ExtractorConfig(
            profile=ext,
            chunk_step_tokens=step_tokens,
            chunk_overlap_tokens=overlap_tokens,
            idle_fallback_seconds=0.0,
        ),
        write_lint=WriteLintConfig(enabled=write_lint, model_enabled=False),
        compactor=CompactorConfig(),
        custom_runners={},
    )


def _tr(path: Path, lines: list[dict[str, Any]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in lines) + "\n",
        encoding="utf-8",
    )
    return path


def _draft(
    quote: str,
    *,
    line_start: int = 1,
    line_end: int = 1,
    summary: str = "Durable rule summary",
    body: str = "Always apply the verified rule consistently across sessions.",
    revises: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "pool": "synced",
        "keywords": "rule, test",
        "summary": summary,
        "body": body,
        "evidence": [{"line_start": line_start, "line_end": line_end, "quote": quote}],
        "revises": revises or [],
    }


class _FakeSessionHarness:
    """Stub agentkit.agent.Session to inspect session reuse, lane, tools, and prompts."""

    def __init__(self, script: list[dict[str, Any]]) -> None:
        self.script = list(script)
        self.sessions: list[Any] = []
        self.turns: list[dict[str, Any]] = []
        self.stateless_runs: list[dict[str, Any]] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        harness = self

        class FakeAllowlistTools:
            def __init__(self, *, allow_readonly_builtins: bool = True) -> None:
                self.allow_readonly_builtins = allow_readonly_builtins

        class FakeHostWorkspace:
            def __init__(self, *, cwd: Path, writable: bool = True) -> None:
                self.cwd = cwd
                self.writable = writable

        class FakeLaunchConfig:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        class FakeSession:
            def __init__(
                self,
                config: Any,
                workspace: Any,
                *,
                tools: Any = None,
                source: str = "",
                tags: Any = None,
                ledger_path: Any = None,
                lane: str | None = None,
                expire_idle: bool = False,
            ) -> None:
                self.index = len(harness.sessions)
                self.config = config
                self.workspace = workspace
                self.tools = tools
                self.source = source
                self.tags = dict(tags or {})
                self.lane = lane
                self.expire_idle = expire_idle
                self.session_id: str | None = None
                self.turn_prompts: list[str] = []
                harness.sessions.append(self)

            def turn(self, prompt: str, *, tags: Any = None) -> Any:
                step = harness.script.pop(0)
                sent_resume = self.session_id
                self.turn_prompts.append(prompt)
                harness.turns.append(
                    {
                        "session_index": self.index,
                        "cwd": self.workspace.cwd,
                        "sent_resume": sent_resume,
                        "prompt": prompt,
                        "tags": dict(tags or {}),
                    }
                )
                error_kind = step.get("error_kind")
                if error_kind == "session_invalid":
                    self.session_id = None
                elif "session_id" in step:
                    self.session_id = step["session_id"]
                rec = SimpleNamespace(
                    ok=error_kind is None,
                    reply=step.get("reply"),
                    error_kind=error_kind,
                    error_message=step.get("error_message", ""),
                    native_session_id=self.session_id,
                )
                return SimpleNamespace(record=rec, ledger_error=None)

        import agentkit.agent as real_agent

        monkeypatch.setattr(real_agent, "AllowlistTools", FakeAllowlistTools)
        monkeypatch.setattr(real_agent, "CallResult", SimpleNamespace)
        monkeypatch.setattr(real_agent, "ConfigError", RuntimeError)
        monkeypatch.setattr(real_agent, "HostWorkspace", FakeHostWorkspace)
        monkeypatch.setattr(real_agent, "LaunchConfig", FakeLaunchConfig)
        monkeypatch.setattr(real_agent, "Session", FakeSession)
        monkeypatch.setattr(real_agent, "default_ledger_path", lambda: None)
        monkeypatch.setattr(
            real_agent,
            "run",
            lambda prompt, **kw: harness.stateless_runs.append(
                {"prompt": prompt, **kw}
            ),
        )
        sys.modules.pop("agentkit.memory._builtin_runner", None)


def _run_with_harness(
    monkeypatch: pytest.MonkeyPatch,
    harness: _FakeSessionHarness,
    *args: Any,
    **kwargs: Any,
) -> Any:
    harness.install(monkeypatch)
    try:
        return extract_session(*args, **kwargs)
    finally:
        sys.modules.pop("agentkit.memory._builtin_runner", None)


def test_same_window_reuses_session_across_parse_hard_and_soft_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    old_id, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="retry",
        summary="Old retry policy",
        sources=[mint_repo_source("a.txt", 1, 1, "old retry")],
        body="Use linear retry.",
        as_of="2026-12-01",
        auto_commit=False,
    )
    record_injected(state, "sess-reuse", [old_id])

    q1 = "Always use exponential backoff with jitter on billing retries."
    q2 = "Keep worker temp dirs isolated per pytest xdist process."
    marker = "UNIQUE_TRANSCRIPT_SENTINEL_42"
    tr = _tr(
        tmp_path / "reuse.jsonl",
        [
            {"role": "user", "ts": "2026-12-17T10:00:00Z", "content": f"{q1} {marker}"},
            {"role": "user", "ts": "2026-12-17T10:01:00Z", "content": q2},
        ],
    )
    harness = _FakeSessionHarness(
        [
            {"session_id": "sid-w1", "reply": "not valid json {{{"},
            {
                "session_id": "sid-w1",
                "reply": json.dumps(
                    [
                        _draft(q1, summary="Use exponential backoff", revises=[old_id]),
                        _draft("fabricated quote", line_start=2, line_end=2),
                    ]
                ),
            },
            {
                "session_id": "sid-w1",
                "reply": json.dumps(
                    [
                        _draft(
                            q2,
                            line_start=2,
                            line_end=2,
                            summary="Merged PR #99 and completed step 2",
                            body="Shipped PR #99 today; isolate temp dirs.",
                        )
                    ]
                ),
            },
            {
                "session_id": "sid-w1",
                "reply": json.dumps(
                    [
                        _draft(
                            q2,
                            line_start=1,
                            line_end=1,
                            summary="Isolate temp dirs per pytest xdist worker",
                        )
                    ]
                ),
            },
            {
                "session_id": "sid-w1",
                "reply": json.dumps(
                    [
                        _draft(
                            q2,
                            line_start=2,
                            line_end=2,
                            summary="Isolate temp dirs per pytest xdist worker",
                        )
                    ]
                ),
            },
        ]
    )
    out = _run_with_harness(
        monkeypatch,
        harness,
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr)],
        session="sess-reuse",
        config=_cfg(synced, state, write_lint=True),
        state_dir=state,
        auto_commit=False,
    )
    assert out.status == "applied" and len(out.created_ids) == 2
    assert out.review_needed_count == 0
    assert harness.stateless_runs == [] and len(harness.sessions) == 1

    sess = harness.sessions[0]
    assert sess.lane == "short" and sess.workspace.writable is False
    assert sess.expire_idle is True
    assert sess.tools.allow_readonly_builtins is False
    assert sess.config.kwargs["extra_env"] == {ORGANIZER_ENV_VAR: "1"}
    assert len(harness.turns) == 5

    assert harness.turns[0]["sent_resume"] is None
    assert marker in harness.turns[0]["prompt"] and old_id in harness.turns[0]["prompt"]
    for turn in harness.turns[1:]:
        assert turn["sent_resume"] == "sid-w1" and turn["cwd"] == sess.workspace.cwd
        assert "Transcript window:" not in turn["prompt"]
        assert marker not in turn["prompt"]
        assert "Session memory catalog" not in turn["prompt"]

    for iid in out.created_ids:
        verified = show_source(
            synced, None, iid, transcript_roots=[tmp_path], state_dir=state
        )
        assert len(verified) == 1 and verified[0].verified is True
    routing = load_routing(synced, None, state_dir=state)
    assert any(old_id in {c.id_a, c.id_b} for c in routing.conflicts)


def test_new_window_opens_fresh_session_with_overlap_and_summaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    q1 = "Rule alpha: always set timeout=30s on billing API calls."
    q2 = "Rule beta: always pin rust toolchain versions in CI."
    tr = _tr(
        tmp_path / "two_win.jsonl",
        [
            {"role": "user", "ts": "2026-12-17T10:00:00Z", "content": q1 + " x" * 900},
            {"role": "assistant", "ts": "2026-12-17T10:01:00Z", "content": "y " * 900},
            {"role": "user", "ts": "2026-12-17T10:02:00Z", "content": q2 + " z" * 900},
        ],
    )
    harness = _FakeSessionHarness(
        [
            {"session_id": "sid-w1", "reply": json.dumps([_draft("wrong quote")])},
            {
                "session_id": "sid-w1",
                "reply": json.dumps(
                    [_draft(q1, summary="Set timeout=30s on billing API calls")]
                ),
            },
            {"session_id": "sid-w2", "reply": "[]"},
            {
                "session_id": "sid-w3",
                "reply": json.dumps(
                    [
                        _draft(
                            q2,
                            line_start=3,
                            line_end=3,
                            summary="Merged PR #55 and completed step 1",
                            body="Shipped PR #55; pin rust toolchain.",
                        )
                    ]
                ),
            },
            {
                "session_id": "sid-w3",
                "reply": json.dumps(
                    [
                        _draft(
                            q2,
                            line_start=3,
                            line_end=3,
                            summary="Always pin rust toolchain versions in CI",
                        )
                    ]
                ),
            },
        ]
    )
    out = _run_with_harness(
        monkeypatch,
        harness,
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr)],
        session="sess-2w",
        config=_cfg(
            synced, state, step_tokens=600, overlap_tokens=300, write_lint=True
        ),
        state_dir=state,
        auto_commit=False,
    )
    assert out.status == "applied" and len(out.created_ids) == 2
    assert out.windows_processed == len(harness.sessions) >= 2
    assert len({s.workspace.cwd for s in harness.sessions}) == len(harness.sessions)

    assert len(harness.sessions[0].turn_prompts) == 2
    assert "Transcript window:" not in harness.sessions[0].turn_prompts[1]
    last_sess = harness.sessions[-1]
    assert len(last_sess.turn_prompts) == 2
    assert "[READ-ONLY PRECEDING CONTEXT" in last_sess.turn_prompts[0]
    assert "Set timeout=30s on billing API calls" in last_sess.turn_prompts[0]
    assert "Transcript window:" not in last_sess.turn_prompts[1]


def test_fallbacks_session_invalid_missing_sid_non_invalid_and_stateless_custom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    q = "Always fsync parent directories after os.replace for crash safety."
    marker = "FALLBACK_WINDOW_MARKER"

    def _one_tr(name: str) -> Path:
        return _tr(
            tmp_path / name,
            [
                {
                    "role": "user",
                    "ts": "2026-12-17T10:00:00Z",
                    "content": f"{q} {marker}",
                }
            ],
        )

    # 1. session_invalid falls back once with full context, then resumes new session.
    h1 = _FakeSessionHarness(
        [
            {"session_id": "sid-old", "reply": json.dumps([_draft("bad quote")])},
            {"error_kind": "session_invalid", "error_message": "session expired"},
            {
                "session_id": "sid-new",
                "reply": json.dumps(
                    [
                        _draft(
                            q,
                            summary="Merged PR #77 and completed step 1",
                            body="Shipped PR #77; fsync parent dirs.",
                        )
                    ]
                ),
            },
            {
                "session_id": "sid-new",
                "reply": json.dumps(
                    [_draft(q, summary="Fsync parent directories after os.replace")]
                ),
            },
        ]
    )
    out1 = _run_with_harness(
        monkeypatch,
        h1,
        synced,
        None,
        targets=[FileSessionTarget.from_input(_one_tr("fb1.jsonl"))],
        session="sess-fb1",
        config=_cfg(synced, state, write_lint=True),
        state_dir=state,
        auto_commit=False,
    )
    assert out1.status == "applied" and len(h1.sessions) == 2 and len(h1.turns) == 4
    assert any("Session expired" in warning for warning in out1.warnings)
    t1, t2, t3 = h1.turns[1], h1.turns[2], h1.turns[3]
    assert t1["sent_resume"] == "sid-old" and marker not in t1["prompt"]
    assert t2["sent_resume"] is None and marker in t2["prompt"]
    assert t3["sent_resume"] == "sid-new" and marker not in t3["prompt"]

    # 2. Double session_invalid stops after one fallback.
    h_dbl = _FakeSessionHarness(
        [
            {"session_id": "sid-a", "reply": json.dumps([_draft("bad quote")])},
            {"error_kind": "session_invalid", "error_message": "gone"},
            {"error_kind": "session_invalid", "error_message": "still broken"},
        ]
    )
    out_dbl = _run_with_harness(
        monkeypatch,
        h_dbl,
        synced,
        None,
        targets=[FileSessionTarget.from_input(_one_tr("fb_dbl.jsonl"))],
        session="sess-fb-dbl",
        config=_cfg(synced, state),
        state_dir=state,
        auto_commit=False,
    )
    assert out_dbl.status == "runner_failed" and out_dbl.error_kind == "session_invalid"
    assert len(h_dbl.turns) == 3

    # 3. Missing session_id on turn 1 sends full context directly on turn 2.
    h2 = _FakeSessionHarness(
        [
            {"session_id": None, "reply": json.dumps([_draft("bad quote")])},
            {"session_id": None, "reply": json.dumps([_draft(q)])},
        ]
    )
    out2 = _run_with_harness(
        monkeypatch,
        h2,
        synced,
        None,
        targets=[FileSessionTarget.from_input(_one_tr("fb2.jsonl"))],
        session="sess-fb2",
        config=_cfg(synced, state),
        state_dir=state,
        auto_commit=False,
    )
    assert out2.status == "applied" and len(h2.turns) == 2
    assert marker in h2.turns[1]["prompt"]

    # 4. Non-session_invalid error fails immediately without retry.
    h3 = _FakeSessionHarness(
        [
            {"session_id": "sid-t3", "reply": json.dumps([_draft("bad quote")])},
            {"error_kind": "timed_out", "error_message": "deadline exceeded"},
        ]
    )
    out3 = _run_with_harness(
        monkeypatch,
        h3,
        synced,
        None,
        targets=[FileSessionTarget.from_input(_one_tr("fb3.jsonl"))],
        session="sess-fb3",
        config=_cfg(synced, state),
        state_dir=state,
        auto_commit=False,
    )
    assert out3.status == "runner_failed" and out3.error_kind == "timed_out"
    assert len(h3.turns) == 2

    # 5. Stateless custom runner_override still receives full transcript context on retry.
    custom_prompts: list[str] = []

    def stateless_runner(req: OrganizerRequest) -> OrganizerResult:
        assert not list(req.stage_dir.iterdir())
        (req.stage_dir / "private").touch()
        custom_prompts.append(req.prompt)
        if len(custom_prompts) == 1:
            return OrganizerResult(reply=json.dumps([_draft("bad quote")]))
        return OrganizerResult(reply=json.dumps([_draft(q)]))

    custom = Mock(side_effect=stateless_runner)
    out4 = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(_one_tr("fb4.jsonl"))],
        session="sess-fb4",
        config=_cfg(synced, state, runner="fake"),
        state_dir=state,
        runner_override={"fake": custom},
        auto_commit=False,
    )
    custom.open_window.assert_not_called()
    assert out4.status == "applied" and len(custom_prompts) == 2
    assert "Transcript window:" in custom_prompts[1] and marker in custom_prompts[1]


def test_broken_builtin_reports_setup_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    monkeypatch.setitem(
        sys.modules, "agentkit.memory._builtin_runner", ModuleType("broken")
    )
    tr = _tr(tmp_path / "test.jsonl", [{"role": "user", "content": "Save this rule."}])
    result = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr)],
        session="setup",
        config=_cfg(synced, state),
        state_dir=state,
        auto_commit=False,
    )
    assert result.status == "runner_failed"
    assert result.error_kind == "setup_failed"
