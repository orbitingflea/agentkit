from __future__ import annotations

import contextlib
import logging
import sqlite3
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from agentkit.agent import (
    FULL_TOOLS,
    ConfigError,
    CustomRunner,
    HostWorkspace,
    LaunchConfig,
    OneShotRequest,
    RunnerResult,
    SandboxWorkspace,
    SecretScrubber,
    Session,
    TokenUsage,
    list_calls,
    read_call,
    run,
)
from agentkit.agent._store import SCHEMA_VERSION

SECRET = "SECRET-value-1234"
WORKSPACE = SandboxWorkspace({})


def _config(fn: Callable[[OneShotRequest], Any], **fields: Any) -> LaunchConfig:
    return LaunchConfig(runner=CustomRunner("fake", fn), model="m", **fields)


def test_run_records_custom_runner_result(tmp_path: Path) -> None:
    seen: list[OneShotRequest] = []

    def fn(req: OneShotRequest) -> RunnerResult:
        seen.append(req)
        usage = TokenUsage(1, 2, 3, 4, 5)
        return RunnerResult(
            reply="done", usage=usage, native_session_id="n-1", peak_memory_mb=77
        )

    ledger = tmp_path / "calls.sqlite"
    config = _config(fn, effort="low", timeout_seconds=7)
    result = run(
        "hi", config=config, workspace=WORKSPACE, tags={"k": "v"}, ledger_path=ledger
    )
    record = result.record
    assert result.ledger_error is None and record.ok and record.reply == "done"
    assert result.peak_memory_mb == 77 and record.peak_memory_mb == 77
    assert (record.runner, record.model, record.effort) == ("fake", "m", "low")
    assert record.source == "agentkit" and dict(record.tags) == {"k": "v"}
    assert not record.home_isolated and record.native_session_id == "n-1"
    assert seen[0].timeout_seconds == 7.0 and seen[0].call_id == record.call_id
    assert read_call(record.call_id, ledger_path=ledger) == record


def test_run_scrubs_every_payload_and_drops_tainted_session_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOST_SECRET", "HOSTSECRET-abcdef")

    def fn(req: OneShotRequest) -> RunnerResult:
        return RunnerResult(
            error_kind="cli_exit_nonzero",
            error_message=f"{SECRET} " + "e" * 3000 + " HOSTSECRET-abcdef",
            native_session_id=f"id-{SECRET}",
            transcript=f"out {SECRET} RUNNER-secret-99".encode(),
            secrets=["RUNNER-secret-99"],
        )

    config = _config(
        fn, secret_env=["HOST_SECRET", "MY_SECRET"], extra_env={"MY_SECRET": SECRET}
    )
    ledger = tmp_path / "calls.sqlite"
    record = run(
        f"prompt {SECRET}", config=config, workspace=WORKSPACE, ledger_path=ledger
    ).record
    assert record.prompt == "prompt " + "*" * len(SECRET)
    assert record.error_message.startswith("*" * len(SECRET))
    assert len(record.error_message) == 2000
    assert SECRET.encode() not in (record.transcript or b"")
    assert b"RUNNER-secret-99" not in (record.transcript or b"")
    assert record.native_session_id is None
    stored = read_call(record.call_id, ledger_path=ledger)
    assert stored is not None and stored.transcript == record.transcript


def test_long_error_scrubbed_before_truncation() -> None:
    def fn(req: OneShotRequest) -> RunnerResult:
        return RunnerResult(
            error_kind="runner_error", error_message="e" * 1990 + SECRET
        )

    scrubber = SecretScrubber([SECRET])
    config = _config(fn)
    record = run(
        "p", config=config, workspace=WORKSPACE, ledger_path=None, scrubber=scrubber
    ).record
    assert record.error_message == "e" * 1990 + "*" * 10


def test_custom_runner_exception_becomes_runner_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fn(req: OneShotRequest) -> RunnerResult:
        raise ValueError(f"bad {SECRET}")

    config = _config(fn, secret_env=["S"], extra_env={"S": SECRET})
    with caplog.at_level(logging.DEBUG, logger="agentkit"):
        record = run("p", config=config, workspace=WORKSPACE, ledger_path=None).record
    assert record.error_kind == "runner_error"
    assert record.error_message == "ValueError: bad " + "*" * len(SECRET)
    assert "ValueError" in caplog.text and SECRET not in caplog.text


def test_custom_runner_wrong_return_type() -> None:
    config = _config(lambda req: "text")
    record = run("p", config=config, workspace=WORKSPACE, ledger_path=None).record
    assert record.error_kind == "runner_error" and "str" in record.error_message


def test_ledger_failure_keeps_reply(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    config = _config(lambda req: RunnerResult(reply="kept"))
    result = run(
        "p", config=config, workspace=WORKSPACE, ledger_path=blocker / "x.sqlite"
    )
    assert result.record.reply == "kept" and result.ledger_error


def test_run_rejects_bad_arguments() -> None:
    config = _config(lambda req: RunnerResult(reply=""))
    bad: Any = "x"
    cases: list[dict[str, Any]] = [
        {"config": bad, "workspace": WORKSPACE},
        {"config": config, "workspace": bad},
        {"config": config, "workspace": WORKSPACE, "tools": bad},
        {"config": config, "workspace": WORKSPACE, "ledger_path": bad},
        {"config": config, "workspace": WORKSPACE, "scrubber": bad},
        {"config": config, "workspace": WORKSPACE, "source": ""},
        {"config": config, "workspace": WORKSPACE, "tags": {"k": 1}},
    ]
    for kwargs in cases:
        with pytest.raises(ConfigError):
            run("p", **kwargs)
    prompts: list[Any] = [5, "a\0b", "\ud800"]
    for prompt in prompts:
        with pytest.raises(ConfigError):
            run(prompt, config=config, workspace=WORKSPACE)


@pytest.mark.parametrize(
    "fields",
    [
        {"runner": "gpt"},
        {"runner": None},
        {"model": ""},
        {"model": "a\0b"},
        {"effort": ""},
        {"timeout_seconds": 0},
        {"timeout_seconds": float("inf")},
        {"timeout_seconds": True},
        {"binary_path": "/bin/claude"},
        {"secret_env": "TOKEN"},
        {"secret_env": b"TOKEN"},
        {"secret_env": [""]},
        {"extra_env": {"A=B": "x"}},
        {"extra_env": {"A": "x\0"}},
        {"extra_env": [("A", "x")]},
    ],
)
def test_launch_config_rejects(fields: dict[str, Any]) -> None:
    base: dict[str, Any] = {"runner": "claude", "model": "m"}
    with pytest.raises(ConfigError):
        LaunchConfig(**{**base, **fields})


def test_launch_config_freezes() -> None:
    env = {"A": "1"}
    secrets = ["A"]
    config = LaunchConfig(runner="codex", model="m", secret_env=secrets, extra_env=env)
    env["A"] = "2"
    secrets.append("B")
    assert isinstance(config.extra_env, MappingProxyType)
    assert config.extra_env == {"A": "1"} and config.secret_env == ("A",)


def test_custom_runner_and_result_validation() -> None:
    bad: Any = None
    with pytest.raises(ConfigError):
        CustomRunner("claude", lambda req: RunnerResult(reply=""))
    with pytest.raises(ConfigError):
        CustomRunner("x", bad)
    cases: list[dict[str, Any]] = [
        {},
        {"reply": "a", "error_kind": "timed_out"},
        {"error_kind": "nope"},
        {"reply": b"x"},
        {"reply": "", "secrets": "abc"},
        {"reply": "", "duration_ms": -1},
        {"reply": "", "home_isolated": 1},
        {"reply": "", "transcript": "t"},
    ]
    for fields in cases:
        with pytest.raises(ConfigError):
            RunnerResult(**fields)
    assert RunnerResult(reply="", secrets=["a"]).secrets == ("a",)


def test_run_accepts_host_workspace_with_custom_runner(tmp_path: Path) -> None:
    ws = HostWorkspace(tmp_path)
    config = _config(lambda req: RunnerResult(reply=str(req.workspace.cwd)))
    record = run("hi", config=config, workspace=ws, ledger_path=None).record
    assert record.ok and record.workspace_kind == "host" and not record.home_isolated
    assert record.reply == str(ws.cwd)


def test_host_memrun_threads_peak_memory_oom_and_infra_errors(
    tmp_path: Path,
    fake_cli: Callable[..., Path],
    install_fake_memrun: Callable[..., Path],
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    cli = fake_cli(tmp_path / "claude", reply="ok")
    install_fake_memrun(default_peak_bytes=120 * 1024 * 1024)
    ws = HostWorkspace(work, memory_limit_mb=256)
    ledger = tmp_path / "calls.sqlite"

    ok_res = run(
        "hi",
        config=LaunchConfig(runner="claude", model="m", binary_path=cli),
        workspace=ws,
        ledger_path=ledger,
    )
    assert ok_res.record.ok and ok_res.peak_memory_mb == 120
    stored = read_call(ok_res.record.call_id, ledger_path=ledger)
    assert stored is not None and stored.peak_memory_mb == 120

    oom_res = run(
        "hi",
        config=LaunchConfig(
            runner="claude",
            model="m",
            binary_path=cli,
            extra_env={"FAKE_MEMRUN_OOM": "1"},
        ),
        workspace=ws,
        ledger_path=None,
    )
    assert oom_res.record.error_kind == "memory_limit" and oom_res.peak_memory_mb == 120

    infra_res = run(
        "hi",
        config=LaunchConfig(
            runner="claude",
            model="m",
            binary_path=cli,
            extra_env={
                "FAKE_MEMRUN_INFRA_EXIT": "97",
                "FAKE_MEMRUN_STDERR": "memgate: daemon unreachable",
            },
        ),
        workspace=ws,
        ledger_path=None,
    )
    assert infra_res.record.error_kind == "setup_failed"
    assert "memgated unreachable" in infra_res.record.error_message


def test_session_store_prompt_opt_out_and_validation(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    ws = HostWorkspace(work)
    ledger = tmp_path / "calls.sqlite"
    responses = iter(
        [
            RunnerResult(
                reply="r1",
                usage=TokenUsage(1, 2, 3, 4, 5),
                native_session_id="s-1",
                transcript=b"raw transcript",
                peak_memory_mb=42,
            ),
            RunnerResult(error_kind="timed_out", error_message="slow"),
            RunnerResult(reply="r3", native_session_id="s-1"),
            RunnerResult(reply="r4", native_session_id="s-1"),
        ]
    )
    cfg = _config(
        lambda req: next(responses),
        secret_env=["MY_SECRET"],
        extra_env={"MY_SECRET": SECRET},
    )

    no_prompt = Session(
        cfg,
        ws,
        source="worker",
        tags={"k": "v"},
        ledger_path=ledger,
        store_prompt=False,
    )
    res1 = no_prompt.turn(f"keep in memory {SECRET}")
    assert res1.ledger_error is None
    assert res1.record.prompt == "keep in memory " + "*" * len(SECRET)
    assert res1.record.reply == "r1"
    assert res1.record.transcript == b"raw transcript"
    stored1 = read_call(res1.record.call_id, ledger_path=ledger)
    assert stored1 == replace(res1.record, prompt=None)
    assert stored1 is not None and stored1.prompt is None

    res2 = no_prompt.turn("failed turn prompt")
    assert res2.ledger_error is None
    assert res2.record.error_kind == "timed_out"
    assert res2.record.prompt == "failed turn prompt"
    stored2 = read_call(res2.record.call_id, ledger_path=ledger)
    assert stored2 == replace(res2.record, prompt=None)

    listed = list_calls(ledger_path=ledger, include_payload=True)
    assert len(listed) == 2 and all(rec.prompt is None for rec in listed)

    with contextlib.closing(sqlite3.connect(ledger)) as con:
        assert con.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        rows = con.execute(
            "SELECT prompt FROM agent_call WHERE call_id IN (?, ?)",
            (res1.record.call_id, res2.record.call_id),
        ).fetchall()
        assert rows == [(None,), (None,)]

    default_session = Session(cfg, ws, ledger_path=ledger)
    res3 = default_session.turn("stored prompt")
    assert res3.record.prompt == "stored prompt"
    assert read_call(res3.record.call_id, ledger_path=ledger) == res3.record

    blocker = tmp_path / "blocker"
    blocker.write_text("")
    failing_ledger = Session(
        cfg, ws, ledger_path=blocker / "calls.sqlite", store_prompt=False
    )
    res4 = failing_ledger.turn("still in memory")
    assert res4.ledger_error is not None
    assert res4.record.prompt == "still in memory"

    bad_values: list[Any] = [0, 1, None, "false", "true"]
    for bad in bad_values:
        with pytest.raises(ConfigError, match="store_prompt"):
            Session(cfg, ws, store_prompt=bad)

    positional: Any = Session
    with pytest.raises(TypeError):
        positional(cfg, ws, FULL_TOOLS, None, "agentkit", None, None, None, False)
