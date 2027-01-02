"""Tests for lock-free SeatRunner ordering, real-signal cancellation, and StageBusy."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import shlex
import signal
import tempfile
import threading
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from fakes import write_exe

from agentkit.agent import read_call
from agentkit.review import (
    CODE_MOUNT,
    ConfigError,
    SeatProfile,
    SeatRequest,
    SeatResult,
    classify,
    review,
)
from agentkit.review._runner import run_attempt
from agentkit.review._workspace import StageBusy


@contextlib.contextmanager
def _signal_after(ready: threading.Event, delay: float) -> Generator[None]:
    main_tid = threading.get_ident()
    stop = threading.Event()

    def _fire() -> None:
        if ready.wait(5) and not stop.wait(delay):
            signal.pthread_kill(main_tid, signal.SIGINT)

    t = threading.Thread(target=_fire, daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        ready.set()
        t.join(timeout=5)


def _chmod_writable(root: Path) -> None:
    for cur, dirs, files in os.walk(root, topdown=True):
        os.chmod(cur, 0o700)
        for name in (*dirs, *files):
            p = Path(cur) / name
            if not p.is_symlink():
                os.chmod(p, 0o700 if p.is_dir() else 0o600)


def test_seat_reports_merge_in_seat_order(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    git_repo.seed_sample()
    calls_db = tmp_path / "calls.sqlite"
    host_toml = host_config_writer.sample(calls_database=calls_db, retries=())
    b_done = threading.Event()

    def runner(req: SeatRequest) -> SeatResult:
        if req.seat.name == "a":
            assert b_done.wait(5)
        else:
            b_done.set()
        return SeatResult(reply='{"issues": []}')

    res = review(
        git_repo.target(), host_config=host_toml, runner_override={"fake": runner}
    )
    assert res.status == "ok"
    seats_recorded = [
        rec.tags["seat"]
        for cid in res.call_ids
        if (rec := read_call(cid, ledger_path=calls_db)) is not None
    ]
    assert seats_recorded == ["a", "b"]


def test_signal_cancels_retry_wait_and_queued_seats_and_cleans_stage(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    git_repo.seed_sample()
    staging = tmp_path / "staging"
    host_toml = host_config_writer.sample(
        limits={"max_parallel": 1, "staging_dir": staging}, retries=(30.0,)
    )
    a_called = threading.Event()
    calls: list[tuple[str, int]] = []

    def runner(req: SeatRequest) -> SeatResult:
        calls.append((req.seat.name, req.attempt))
        a_called.set()
        return SeatResult(error_kind="model_busy", error_message="retry me")

    t0 = time.monotonic()
    with _signal_after(a_called, 0.05), pytest.raises(KeyboardInterrupt) as exc_info:
        review(
            git_repo.target(), host_config=host_toml, runner_override={"fake": runner}
        )
    assert not isinstance(exc_info.value, StageBusy)
    assert time.monotonic() - t0 < 5.0
    assert calls == [("a", 1)]
    assert list(staging.iterdir()) == []


def test_second_signal_during_drain_raises_stage_busy_and_preserves_stage(
    tmp_path: Path,
    git_repo: Any,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    git_repo.seed_sample()
    staging = tmp_path / "staging"
    host_toml = host_config_writer.sample(
        limits={"max_parallel": 1, "staging_dir": staging}, retries=()
    )
    a_entered, release_a, a_done = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    started: list[str] = []
    stage_file: list[Path] = []
    read_after: list[str] = []

    def runner(req: SeatRequest) -> SeatResult:
        started.append(req.seat.name)
        target_file = req.mounts[CODE_MOUNT] / "hello.py"
        stage_file.append(target_file)
        a_entered.set()
        assert release_a.wait(10)
        read_after.append(target_file.read_text(encoding="utf-8"))
        a_done.set()
        return SeatResult(reply='{"issues": []}')

    shutdown = ThreadPoolExecutor.shutdown

    def interrupted_shutdown(pool: ThreadPoolExecutor, **options: bool) -> None:
        with monkeypatch.context() as mp:
            mp.setattr(
                threading.Thread, "join", lambda _: signal.raise_signal(signal.SIGINT)
            )
            shutdown(pool, **options)

    monkeypatch.setattr(ThreadPoolExecutor, "shutdown", interrupted_shutdown)
    try:
        with _signal_after(a_entered, 0.05), pytest.raises(StageBusy):
            review(
                git_repo.target(),
                host_config=host_toml,
                runner_override={"fake": runner},
            )
        assert started == ["a"]
        assert stage_file and stage_file[0].exists()
    finally:
        release_a.set()
        assert a_done.wait(5)
        _chmod_writable(staging)
    assert read_after and "def f():" in read_after[0]


def test_signal_during_main_thread_dedupe_interrupts_immediately(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    git_repo.seed_sample()
    staging = tmp_path / "staging"
    host_toml = host_config_writer.sample(
        limits={"staging_dir": staging},
        panel={"finders": ["a", "b"], "dedupers": ["a", "b"], "voters": ["a"]},
        retries=(30.0,),
    )
    dedupe_entered = threading.Event()
    dedupe_seats: list[str] = []
    dedupe_on_main: list[bool] = []

    def runner(req: SeatRequest) -> SeatResult:
        if "Report only problems" in req.prompt:
            issues = [{"location": f"hello.py:{i}", "problem": f"p{i}"} for i in (1, 2)]
            return SeatResult(reply=json.dumps({"issues": issues}))
        dedupe_seats.append(req.seat.name)
        dedupe_on_main.append(threading.current_thread() is threading.main_thread())
        dedupe_entered.set()
        threading.Event().wait(30)
        return SeatResult(reply='{"duplicates": []}')

    t0 = time.monotonic()
    with (
        _signal_after(dedupe_entered, 0.05),
        pytest.raises(KeyboardInterrupt) as exc_info,
    ):
        review(
            git_repo.target(), host_config=host_toml, runner_override={"fake": runner}
        )
    assert not isinstance(exc_info.value, StageBusy)
    assert time.monotonic() - t0 < 5.0
    assert dedupe_seats == ["a"]
    assert dedupe_on_main == [True]
    assert list(staging.iterdir()) == []


def test_pre_start_launch_config_error_propagates_without_archiving(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    git_repo.seed_sample()
    db_path = tmp_path / "state" / "runs.sqlite"
    host_toml = host_config_writer.sample(
        runs_database=db_path,
        limits={"memory_limit_mb": 8, "staging_dir": "/tmp"},
        panel={"finders": ["a"], "dedupers": ["a"], "voters": ["a"]},
    )
    with pytest.raises(ConfigError, match="memory_limit_mb"):
        review(git_repo.target(), host_config=host_toml)
    assert not db_path.exists()


def test_host_config_runs_built_in_reviewers_without_a_sandbox(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    git_repo: Any,
    host_config_writer: Any,
) -> None:
    git_repo.commit(
        "base",
        files={
            "agentkit.review.toml": (
                '[classifiers.risk]\nquestion = "Ship?"\n'
                'choices = [{name = "yes", meaning = "ok"}, {name = "no", meaning = "hold"}]\n'
            ),
            "a.py": "x = 1\n",
        },
    )
    git_repo.branch("feat")
    git_repo.commit("chg", files={"a.py": "x = 2\n"})
    verdict = json.dumps({"choice": "yes", "reason": "ok"})
    init = json.dumps(
        {
            "type": "system",
            "subtype": "init",
            "session_id": "s-1",
            "mcp_servers": [{"name": "review", "status": "connected"}],
        }
    )
    reply = json.dumps(
        {"type": "result", "subtype": "success", "is_error": False, "result": verdict}
    )
    fake_bin = tmp_path / "bin"
    write_exe(
        fake_bin / "claude",
        f"#!/bin/sh\ncat >/dev/null\nprintf '%s\\n%s\\n' {shlex.quote(init)} {shlex.quote(reply)}\n",
    )
    write_exe(fake_bin / "rg", "#!/bin/sh\nexit 0\n")
    monkeypatch.setattr(os, "defpath", "")
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    calls_db = tmp_path / "calls.sqlite"
    host = host_config_writer(
        calls_database=calls_db,
        limits={"memory_limit_mb": 0, "staging_dir": "/tmp"},
        profiles={"opus": ("claude", "claude-opus-5-5")},
        panel={"classifier": "opus"},
        sandbox=False,
    )
    res = classify("risk", git_repo.target(), host_config=host)
    assert res.status == "ok" and res.choice == "yes"
    saved = read_call(res.call_ids[0], ledger_path=calls_db)
    assert saved is not None and saved.workspace_kind == "host"


def test_host_workspace_scratch_error_records_setup_failed_and_uses_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    git_repo: Any,
    host_config_writer: Any,
    scripted_runner: Any,
) -> None:
    git_repo.seed_sample()
    fake_bin = tmp_path / "bin"
    write_exe(fake_bin / "rg", "#!/bin/sh\nexit 0\n")
    monkeypatch.setattr(os, "defpath", "")
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ['PATH']}")

    bad_scratch_file = tmp_path / "scratch-file"
    bad_scratch_file.write_text("not a dir\n", encoding="utf-8")
    direct = run_attempt(
        seat=SeatProfile("builtin", "claude", "m-claude", "high"),
        attempt=1,
        mounts={CODE_MOUNT: git_repo.path},
        cwd=CODE_MOUNT,
        prompt="hi",
        timeout_seconds=10.0,
        memory_limit_mb=0,
        scratch_dir=bad_scratch_file,
        custom_runners={},
        sandbox=False,
    ).record
    assert direct.error_kind == "setup_failed"
    assert direct.workspace_kind == "host"
    assert direct.home_isolated is False
    assert "cannot create host workspace" in direct.error_message

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    real_tempdir = tempfile.TemporaryDirectory

    def full_tempdir(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("dir") == scratch:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_tempdir(*args, **kwargs)

    monkeypatch.setattr(
        "agentkit.review._runner.tempfile.TemporaryDirectory", full_tempdir
    )

    calls_db = tmp_path / "calls.sqlite"
    host = host_config_writer(
        calls_database=calls_db,
        limits={
            "memory_limit_mb": 0,
            "staging_dir": tmp_path / "stage",
            "scratch_dir": scratch,
        },
        retries=(0.0, 0.0),
        profiles={"builtin": ("claude", "m-claude"), "custom": ("fake", "m1")},
        panel={
            "finders": [["builtin", "custom"]],
            "deduper": "custom",
            "voters": [["builtin", "custom"]],
        },
        sandbox=False,
    )
    fallback = scripted_runner(
        by_stage={
            "find": {"issues": [{"location": "hello.py:1", "problem": "bug"}]},
            "vote": lambda req: {
                "votes": [
                    {"id": item["id"], "verdict": "nit", "reason": "minor"}
                    for item in scripted_runner.finding_lines(req.prompt)
                ]
            },
        }
    )
    res = review(
        git_repo.target(),
        host_config=host,
        runner_override=fallback.override("fake"),
    )
    assert res.status == "ok"
    assert [f.finding.problem for f in res.findings] == ["bug"]
    assert [(f.stage, f.seat) for f in res.step_failures] == [
        ("find", "builtin"),
        ("vote", "builtin"),
    ]
    assert all(
        "setup_failed" in f.error and "No space left on device" in f.error
        for f in res.step_failures
    )
    builtin_records = [
        rec
        for cid in res.call_ids
        if (rec := read_call(cid, ledger_path=calls_db)) is not None
        and rec.tags["seat"] == "builtin"
    ]
    assert len(builtin_records) == 2
    assert all(
        rec.error_kind == "setup_failed" and rec.workspace_kind == "host"
        for rec in builtin_records
    )


def test_ask_first_stops_fallback_chain_after_cancellation(
    tmp_path: Path, git_repo: Any, host_config_writer: Any
) -> None:
    from workspace_support import freeze_workspace

    from agentkit.agent import SecretScrubber
    from agentkit.review._config import load_host_config
    from agentkit.review._workflow.seats import Failed, SeatRunner

    git_repo.seed_sample()
    host = load_host_config(
        host_config_writer.sample(
            panel={"finders": ["a"], "dedupers": ["a", "b"], "voters": ["a"]},
            retries=(),
        )
    )
    called: list[str] = []

    with (
        freeze_workspace(git_repo.target(), staging_dir=host.limits.staging_dir) as ws,
        SeatRunner("r1", "code-review", host, ws, SecretScrubber(), None) as sr,
    ):

        def runner(req: SeatRequest) -> SeatResult:
            called.append(req.seat.name)
            sr._cancel.set()
            return SeatResult(error_kind="model_busy", error_message="down")

        sr.runner_override = {"fake": runner}
        reports = sr.ask_first("dedupe", host.panel.dedupers, "p", lambda s: s)

    assert called == ["a"]
    assert len(reports) == 1
    assert isinstance(reports[0].outcome, Failed)
