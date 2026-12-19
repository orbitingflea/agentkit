from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from agentkit.agent import (
    CustomRunner,
    HostWorkspace,
    LaunchConfig,
    OneShotRequest,
    RunnerResult,
    SecretScrubber,
    Session,
    TokenUsage,
    read_call,
    run,
)


def test_custom_runner_skips_builtin_cli_overhead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    work = tmp_path / "work"
    work.mkdir()
    ws = HostWorkspace(work)
    seen: list[OneShotRequest] = []

    def fn(req: OneShotRequest) -> RunnerResult:
        seen.append(req)
        return RunnerResult(reply="ok", native_session_id="c-1")

    cfg = LaunchConfig(
        runner=CustomRunner("bare", fn),
        model="custom-small",
        max_input_tokens=10_000,
    )
    # Empty prompt under a 10k cap must succeed without built-in 24k CLI overhead.
    r1 = run("", config=cfg, workspace=ws, ledger_path=None).record
    assert r1.ok and len(seen) == 1
    # Oversized prompt and combined prompt+system_prompt still fail pre-flight.
    r2 = run("a" * 20_000, config=cfg, workspace=ws, ledger_path=None).record
    assert r2.error_kind == "input_too_large" and len(seen) == 1
    r3 = run(
        "a" * 10_000,
        config=cfg,
        workspace=ws,
        ledger_path=None,
        system_prompt="s" * 10_000,
    ).record
    assert r3.error_kind == "input_too_large" and len(seen) == 1

    # Session turn 1 with CustomRunner also skips built-in CLI overhead.
    s = Session(cfg, ws, ledger_path=None)
    assert s.turn("").record.ok and len(seen) == 2


def test_codex_session_tracks_accumulated_and_seeded_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_exe: Callable[..., Path]
) -> None:
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    work = tmp_path / "work"
    work.mkdir()
    script = write_exe(
        tmp_path / "codex",
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        "prompt = sys.stdin.read()\n"
        "args = sys.argv[1:]\n"
        "state = pathlib.Path('steps.json')\n"
        "n = json.loads(state.read_text()) + 1 if state.exists() else 1\n"
        "state.write_text(json.dumps(n))\n"
        "sid = args[args.index('resume') + 1] if 'resume' in args else "
        "'019d0000-0000-7000-8000-000000000001'\n"
        "if prompt == 'grow':\n"
        "    usage = {'input_tokens': 80000, 'cached_input_tokens': 20000, 'output_tokens': 50}\n"
        "elif prompt == 'compact':\n"
        "    usage = {'input_tokens': 100000, 'cached_input_tokens': 20000, 'output_tokens': 60}\n"
        "else:\n"
        "    usage = {'input_tokens': 40000 * n, 'cached_input_tokens': 20000 * (n - 1), 'output_tokens': 50 * n}\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': sid}))\n"
        "print(json.dumps({'type': 'item.completed', 'item': {'type': 'agent_message', 'text': f'reply-{n}'}}))\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': usage}))\n",
    )
    ws = HostWorkspace(work)
    cfg = LaunchConfig(
        runner="codex", model="gpt-5", binary_path=script, max_input_tokens=95_000
    )

    # Fresh Codex session accumulates turn-1 context (~80k) and blocks oversized turn 2.
    s = Session(cfg, ws, ledger_path=None)
    t1 = s.turn("grow").record
    assert t1.ok and t1.usage.context_tokens is None
    blocked = s.turn("a" * 30_000).record
    assert blocked.error_kind == "input_too_large"
    assert json.loads((work / "steps.json").read_text()) == 1
    # Compaction turn (delta_total = 20k) brings tracked context back down so a medium prompt fits.
    compacted = s.turn("compact").record
    assert compacted.ok
    assert s.turn("a" * 30_000).record.ok

    # Externally resumed Codex session advances seeded prior_context_tokens after a successful turn.
    work2 = tmp_path / "work2"
    work2.mkdir()
    seeded = Session(
        cfg,
        HostWorkspace(work2),
        resume_id="019d0000-0000-7000-8000-000000000009",
        prior_context_tokens=50_000,
        ledger_path=None,
    )
    # Turn 1 adds ~24k prompt (50k + 24k = 74k <= 95k) with unseeded HWM (usage all None).
    r1 = seeded.turn("p" * 40_000).record
    assert r1.ok and r1.usage == TokenUsage()
    # Turn 2 with another ~24k prompt would fit under stale 50k (50k+24k=74k) but must fail at 74k+24k=98k.
    r2 = seeded.turn("q" * 40_000).record
    assert r2.error_kind == "input_too_large"
    assert json.loads((work2 / "steps.json").read_text()) == 1


def test_over_cap_turn_allows_single_compaction_probe_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    work = tmp_path / "work"
    work.mkdir()
    ws = HostWorkspace(work)
    calls: list[OneShotRequest] = []
    responses = iter(
        [
            # Turn 1 succeeds but tool output leaves session at 110k (> 95k Haiku default).
            RunnerResult(
                reply="loaded large file",
                native_session_id="s-1",
                usage=TokenUsage(1000, 0, 0, 200, context_tokens=110_000),
            ),
            # Turn 2 probe resumes and compacts back down to 30k.
            RunnerResult(
                reply="compacted",
                native_session_id="s-1",
                usage=TokenUsage(500, 29_500, 0, 100, context_tokens=30_000),
            ),
            # Turn 3 runs normally and again crosses 95k (120k).
            RunnerResult(
                reply="grew again",
                native_session_id="s-1",
                usage=TokenUsage(1000, 30_000, 0, 100, context_tokens=120_000),
            ),
            # Turn 4 probe does NOT compact (stays at 122k > 95k).
            RunnerResult(
                reply="still big",
                native_session_id="s-1",
                usage=TokenUsage(2000, 120_000, 0, 100, context_tokens=122_000),
            ),
        ]
    )

    def fn(req: OneShotRequest) -> RunnerResult:
        calls.append(req)
        return next(responses)

    cfg = LaunchConfig(runner=CustomRunner("fake", fn), model="claude-haiku-5-5")
    s = Session(cfg, ws, ledger_path=None)

    assert s.turn("read big file").record.ok
    # Oversized new prompt is still refused without consuming the compaction probe.
    assert s.turn("a" * 200_000).record.error_kind == "input_too_large"
    assert len(calls) == 1
    # Empty/small prompt runs the single compaction probe and recovers the session.
    assert s.turn("").record.ok and len(calls) == 2 and calls[1].resume_id == "s-1"
    # Session is back under cap and can grow over cap again.
    assert s.turn("next").record.ok and len(calls) == 3
    # Probe runs once; since CLI did not compact (122k > 95k), subsequent turn is blocked.
    assert s.turn("try compact").record.ok and len(calls) == 4
    assert s.turn("").record.error_kind == "input_too_large" and len(calls) == 4

    # Externally seeded over-cap session blocks immediately (no unbounded multi-process bypass).
    seeded = Session(
        cfg, ws, resume_id="s-1", prior_context_tokens=110_000, ledger_path=None
    )
    assert seeded.turn("").record.error_kind == "input_too_large" and len(calls) == 4


def test_input_too_large_scrubs_tainted_resume_id_and_keeps_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    work = tmp_path / "work"
    work.mkdir()
    ws = HostWorkspace(work)
    ledger = tmp_path / "calls.sqlite"
    secret = "SECRET-value-1234"
    calls: list[OneShotRequest] = []

    def fn(req: OneShotRequest) -> RunnerResult:
        calls.append(req)
        return RunnerResult(reply="ok", native_session_id="sess-later-secret")

    # Tainted resume_id via secret_env must be dropped from both CallRecord and ledger.
    env_cfg = LaunchConfig(
        runner=CustomRunner("bare", fn),
        model="custom-small",
        max_input_tokens=100,
        secret_env=["MY_SECRET"],
        extra_env={"MY_SECRET": secret},
    )
    tainted_env = Session(env_cfg, ws, resume_id=f"sess-{secret}", ledger_path=ledger)
    res_env = tainted_env.turn(f"{secret} " + "x" * 2_000)
    assert res_env.record.error_kind == "input_too_large"
    assert res_env.record.native_session_id is None
    assert secret not in (res_env.record.prompt or "")
    stored_env = read_call(res_env.record.call_id, ledger_path=ledger)
    assert stored_env is not None and stored_env.native_session_id is None
    assert not calls

    # Tainted resume_id via SecretScrubber is dropped; clean resume_id stays intact.
    plain_cfg = LaunchConfig(
        runner=CustomRunner("bare", fn),
        model="custom-small",
        max_input_tokens=100,
    )
    scrubber = SecretScrubber([secret])
    tainted_scrub = Session(
        plain_cfg,
        ws,
        resume_id=f"sess-{secret}",
        ledger_path=ledger,
        scrubber=scrubber,
    )
    res_scrub = tainted_scrub.turn("x" * 2_000)
    assert res_scrub.record.error_kind == "input_too_large"
    assert res_scrub.record.native_session_id is None
    stored_scrub = read_call(res_scrub.record.call_id, ledger_path=ledger)
    assert stored_scrub is not None and stored_scrub.native_session_id is None

    clean_sess = Session(
        plain_cfg, ws, resume_id="sess-clean-1", ledger_path=ledger, scrubber=scrubber
    )
    res_clean = clean_sess.turn("x" * 2_000)
    assert res_clean.record.error_kind == "input_too_large"
    assert res_clean.record.native_session_id == "sess-clean-1"
    stored_clean = read_call(res_clean.record.call_id, ledger_path=ledger)
    assert stored_clean is not None and stored_clean.native_session_id == "sess-clean-1"

    # Session ID learned on turn 1 and later registered as a secret is dropped on turn 2 input_too_large.
    dyn_scrubber = SecretScrubber()
    dyn_sess = Session(plain_cfg, ws, ledger_path=ledger, scrubber=dyn_scrubber)
    assert dyn_sess.turn("hi").record.native_session_id == "sess-later-secret"
    dyn_scrubber.add(["later-secret"])
    res_dyn = dyn_sess.turn("x" * 2_000)
    assert res_dyn.record.error_kind == "input_too_large"
    assert res_dyn.record.native_session_id is None
    stored_dyn = read_call(res_dyn.record.call_id, ledger_path=ledger)
    assert stored_dyn is not None and stored_dyn.native_session_id is None
