"""Targeted regression tests for Slice 4 review findings (extractor, validation, write-lint)."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from agentkit.agent import FileSessionCursor, FileSessionTarget
from agentkit.memory import (
    CompactorConfig,
    ConflictError,
    ExternalMutationError,
    ExtractorConfig,
    HostConfig,
    HostIdentity,
    HostPaths,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    RunnerSpec,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    WriteLintConfig,
    extract_session,
    file_header_hash8,
    init_v3_pool,
    show_source,
)
from agentkit.memory._bookmarks import bookmark_path, load_bookmark, target_key
from agentkit.memory._write_lint import WRITE_LINT_LOG_FILENAME


def _cfg(
    synced: Path,
    state: Path,
    *,
    step_tokens: int = 30_000,
    overlap_tokens: int = 10_000,
    write_lint: WriteLintConfig | None = None,
    custom_runners: dict[str, RunnerSpec] | None = None,
    runner_name: str = "fake",
) -> HostConfig:
    ext = SeatProfile(name="ext", runner=runner_name, model="m", effort="low")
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
        write_lint=write_lint or WriteLintConfig(enabled=False),
        compactor=CompactorConfig(),
        custom_runners=custom_runners or {},
    )


def _draft(
    quote: str, *, line_start: int = 1, line_end: int = 1, **extra: Any
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "pool": "synced",
        "keywords": "rule, test",
        "summary": "Durable rule summary",
        "body": "Always apply the verified rule consistently across sessions.",
        "evidence": [{"line_start": line_start, "line_end": line_end, "quote": quote}],
    }
    out.update(extra)
    return out


def test_i01_i09_builtin_toolless_fail_closed_and_runner_exceptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_agentkit: Any = ModuleType("agentkit.agent")
    fake_agentkit.CallResult = SimpleNamespace
    fake_agentkit.ConfigError = KeyError
    fake_agentkit.HostWorkspace = lambda **kw: SimpleNamespace(**kw)
    fake_agentkit.LaunchConfig = lambda **kw: SimpleNamespace(**kw)
    fake_agentkit.Session = SimpleNamespace
    fake_agentkit.default_ledger_path = lambda: None
    fake_agentkit.run = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom"))

    with monkeypatch.context() as mp:
        mp.setattr("agentkit.agent", fake_agentkit)
        mp.setitem(sys.modules, "agentkit.agent", fake_agentkit)
        sys.modules.pop("agentkit.memory._builtin_runner", None)
        mod = importlib.import_module("agentkit.memory._builtin_runner")
        try:
            runner = mod._BuiltinPassRunner()
            req = OrganizerRequest(
                seat=SeatProfile("ext", "claude", "haiku", "low"),
                stage_dir=tmp_path,
                prompt="p",
                timeout_seconds=5.0,
            )
            res_tl = runner(req)
            assert res_tl.error_kind == "setup_failed"
            assert "AllowlistTools" in res_tl.error_message

            fake_agentkit.AllowlistTools = lambda **kw: SimpleNamespace(**kw)
            res_err = runner(req)
            assert res_err.error_kind == "runner_error"
            assert "boom" in res_err.error_message
        finally:
            sys.modules.pop("agentkit.memory._builtin_runner", None)

    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    tr = tmp_path / "t.jsonl"
    tr.write_text(
        json.dumps({"role": "user", "content": "Important invariant for tests."})
        + "\n",
        encoding="utf-8",
    )
    missing_runner = _cfg(
        synced,
        state,
        runner_name="broken",
        custom_runners={"broken": RunnerSpec(file=tmp_path / "missing.py", func="run")},
    )
    out_missing = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr)],
        session="s-miss",
        config=missing_runner,
        state_dir=state,
    )
    assert out_missing.status == "runner_failed"
    assert out_missing.error_kind == "setup_failed"

    def crashing_runner(_req: OrganizerRequest) -> OrganizerResult:
        raise ValueError("custom runner crash")

    out_crash = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr)],
        session="s-crash",
        config=_cfg(synced, state),
        state_dir=state,
        runner_override={"fake": crashing_runner},
    )
    assert out_crash.status == "runner_failed"
    assert "custom runner crash" in out_crash.error_message


def test_i04_i15_special_session_id_and_secret_scrubbing(tmp_path: Path) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    quote = "Session IDs with spaces and at-signs should still extract cleanly."
    tr = tmp_path / "s.jsonl"
    tr.write_text(
        json.dumps({"role": "user", "content": quote}) + "\n", encoding="utf-8"
    )

    out = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr)],
        session="alice@host #1",
        config=_cfg(synced, state),
        state_dir=state,
        runner_override={
            "fake": lambda _r: OrganizerResult(reply=json.dumps([_draft(quote)]))
        },
        auto_commit=False,
    )
    assert out.status == "applied" and len(out.created_ids) == 1
    verified = show_source(
        synced, None, out.created_ids[0], transcript_roots=[tmp_path], state_dir=state
    )
    assert len(verified) == 1 and verified[0].verified

    secret = "super-secret-runner-token-xyz987"
    tr_sec = tmp_path / "s_sec.jsonl"
    tr_sec.write_text(
        json.dumps({"role": "user", "content": quote}) + "\n", encoding="utf-8"
    )
    out_fail = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr_sec)],
        session="s-sec",
        config=_cfg(synced, state),
        state_dir=state,
        runner_override={
            "fake": lambda _r: OrganizerResult(
                error_kind="runner_error",
                error_message=f"provider rejected key={secret}",
                secrets=(secret,),
            )
        },
        auto_commit=False,
    )
    assert out_fail.status == "runner_failed"
    assert secret not in out_fail.error_message


def test_i14_short_transcript_append_preserves_hash_bookmark_and_source(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    q1 = "First short rule under 4096 bytes stays stable on append."
    q2 = "Second appended rule after short transcript grows."
    tr = tmp_path / "short.jsonl"
    tr.write_text(json.dumps({"role": "user", "content": q1}) + "\n", encoding="utf-8")
    fh8_before = file_header_hash8(tr)

    out1 = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr)],
        session="s-short",
        config=_cfg(synced, state),
        state_dir=state,
        runner_override={
            "fake": lambda _r: OrganizerResult(reply=json.dumps([_draft(q1)]))
        },
        auto_commit=False,
    )
    assert out1.status == "applied" and len(out1.created_ids) == 1

    with tr.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"role": "user", "content": q2}) + "\n")
    assert file_header_hash8(tr) == fh8_before

    seen_prompts: list[str] = []

    def runner2(req: OrganizerRequest) -> OrganizerResult:
        seen_prompts.append(req.prompt)
        return OrganizerResult(reply=json.dumps([_draft(q2, line_start=2, line_end=2)]))

    out2 = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr)],
        session="s-short",
        config=_cfg(synced, state, overlap_tokens=0),
        state_dir=state,
        runner_override={"fake": runner2},
        auto_commit=False,
    )
    assert out2.status == "applied" and len(out2.created_ids) == 1
    assert q1 not in seen_prompts[0] and q2 in seen_prompts[0]
    res = show_source(
        synced, None, out1.created_ids[0], transcript_roots=[tmp_path], state_dir=state
    )
    assert len(res) == 1 and res[0].verified


def test_i12_i18_i19_validation_retry_soft_force_and_broken_lint_runner(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    q = "Always verify invariants before advancing queue bookmarks."
    tr = tmp_path / "t.jsonl"
    tr.write_text(json.dumps({"role": "user", "content": q}) + "\n", encoding="utf-8")

    # I12: invalid JSON during hard-correction retry preserves parse error and does not duplicate accepted.
    hard_prompts: list[str] = []

    def i12_runner(req: OrganizerRequest) -> OrganizerResult:
        hard_prompts.append(req.prompt)
        if len(hard_prompts) == 1:
            return OrganizerResult(
                reply=json.dumps(
                    [_draft(q), _draft("not present anywhere in transcript")]
                )
            )
        return OrganizerResult(reply="not valid json {{{")

    wl_calls = 0

    def count_wl(_req: OrganizerRequest) -> OrganizerResult:
        nonlocal wl_calls
        wl_calls += 1
        return OrganizerResult(reply='{"warnings": []}')

    wl_seat = SeatProfile("wl", "wl_r", "m", "low")
    cfg_wl = _cfg(
        synced,
        state,
        write_lint=WriteLintConfig(enabled=True, model_enabled=True, profile=wl_seat),
    )
    out12 = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr)],
        session="s-i12",
        config=cfg_wl,
        state_dir=state,
        runner_override={"fake": i12_runner, "wl_r": count_wl},
        auto_commit=False,
    )
    assert out12.status == "applied" and len(out12.created_ids) == 1
    assert wl_calls == 1
    assert any("retry failed" in p for p in hard_prompts[2:])

    # I18: unchanged flagged draft without force=true + force_reason is rejected!
    flagged_draft = _draft(
        q,
        summary="Merged PR #228 and completed step 1",
        body="Shipped PR #228 today in a one-off status update.",
    )
    calls18 = 0

    def i18_runner(_req: OrganizerRequest) -> OrganizerResult:
        nonlocal calls18
        calls18 += 1
        return OrganizerResult(reply=json.dumps([flagged_draft]))

    tr18 = tmp_path / "t18.jsonl"
    tr18.write_text(json.dumps({"role": "user", "content": q}) + "\n", encoding="utf-8")
    out18 = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr18)],
        session="s-i18",
        config=_cfg(
            synced, state, write_lint=WriteLintConfig(enabled=True, model_enabled=False)
        ),
        state_dir=state,
        runner_override={"fake": i18_runner},
        auto_commit=False,
    )
    assert out18.status == "noop" and out18.review_needed_count == 1
    assert calls18 == 2

    # I19: missing custom lint runner file fails open and logs setup_failed!
    tr19 = tmp_path / "t19.jsonl"
    tr19.write_text(json.dumps({"role": "user", "content": q}) + "\n", encoding="utf-8")
    bad_wl_cfg = _cfg(
        synced,
        state,
        write_lint=WriteLintConfig(enabled=True, model_enabled=True, profile=wl_seat),
        custom_runners={"wl_r": RunnerSpec(file=tmp_path / "no_lint.py", func="run")},
    )
    out19 = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr19)],
        session="s-i19",
        config=bad_wl_cfg,
        state_dir=state,
        runner_override={
            "fake": lambda _r: OrganizerResult(reply=json.dumps([_draft(q)]))
        },
        auto_commit=False,
    )
    assert out19.status == "applied" and len(out19.created_ids) == 1
    wl_events = [
        json.loads(line)
        for line in (state / WRITE_LINT_LOG_FILENAME)
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert any(
        e["outcome"] == "error" and e["error_kind"] == "setup_failed" for e in wl_events
    )


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    ).stdout


def test_i29_429_publish_conflict_and_partial_commit_on_later_transcript_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    synced.mkdir()
    _git(synced, "init", "-q")
    _git(synced, "config", "user.name", "Tester")
    _git(synced, "config", "user.email", "tester@example.com")
    init_v3_pool(synced, Pool.SYNCED)
    _git(synced, "add", "v3")
    _git(synced, "commit", "-qm", "init")

    q = "Durable rule committed cleanly before any later failure."
    tr = tmp_path / "t.jsonl"
    tr.write_text(json.dumps({"role": "user", "content": q}) + "\n", encoding="utf-8")

    # I29: ExternalMutationError fails retryably without advancing bookmark!
    monkeypatch.setattr(
        "agentkit.memory._extract_io.append_item",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            ExternalMutationError("journal mismatch")
        ),
    )
    out29 = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr)],
        session="s-i29",
        config=_cfg(synced, state),
        state_dir=state,
        runner_override={
            "fake": lambda _r: OrganizerResult(reply=json.dumps([_draft(q)]))
        },
        auto_commit=False,
    )
    assert out29.status == "runner_failed" and out29.error_kind == "store_error"
    assert out29.review_needed_count == 0
    bm29 = load_bookmark(
        bookmark_path(
            state,
            target_key(StoreLayout(synced=synced), FileSessionTarget.from_input(tr)),
        )
    )
    assert bm29 is None or (
        isinstance(bm29.cursor, FileSessionCursor) and bm29.cursor.byte_offset == 0
    )

    # I29 retry on transient ConflictError: succeeds on 2nd attempt!
    monkeypatch.undo()
    real_append = importlib.import_module("agentkit.memory._ops").append_item
    attempts = 0

    def flaky_append(*a: Any, **kw: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConflictError("transient CAS mismatch")
        return real_append(*a, **kw)

    monkeypatch.setattr("agentkit.memory._extract_io.append_item", flaky_append)
    out_retry = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr)],
        session="s-i29-ok",
        config=_cfg(synced, state),
        state_dir=state,
        runner_override={
            "fake": lambda _r: OrganizerResult(reply=json.dumps([_draft(q)]))
        },
        auto_commit=False,
    )
    assert out_retry.status == "applied" and attempts == 2

    # #429: Transcript 1 commits its pool change even when transcript 2 hits a bookmark symlink error.
    monkeypatch.undo()
    tr1 = tmp_path / "t429_1.jsonl"
    tr2 = tmp_path / "t429_2.jsonl"
    q429 = (
        "First transcript rule must be git-committed despite second transcript error."
    )
    tr1.write_text(
        json.dumps({"role": "user", "content": q429}) + "\n", encoding="utf-8"
    )
    tr2.write_text(
        json.dumps({"role": "user", "content": "Second transcript."}) + "\n",
        encoding="utf-8",
    )
    k2 = target_key(StoreLayout(synced=synced), FileSessionTarget.from_input(tr2))
    bm2_path = bookmark_path(state, k2)
    bm2_path.parent.mkdir(parents=True, exist_ok=True)
    bm2_path.symlink_to(tmp_path / "outside.json")

    out429 = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr1), FileSessionTarget.from_input(tr2)],
        session="s-429",
        config=_cfg(synced, state),
        state_dir=state,
        runner_override={
            "fake": lambda _r: OrganizerResult(reply=json.dumps([_draft(q429)]))
        },
        auto_commit=True,
    )
    assert out429.status == "runner_failed" and out429.error_kind == "store_error"
    assert len(out429.created_ids) == 1
    assert _git(synced, "status", "--porcelain").strip() == ""
