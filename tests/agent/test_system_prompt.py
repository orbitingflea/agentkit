from __future__ import annotations

import json
import stat
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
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
    Session,
    read_call,
    run,
)
from agentkit.agent._argv import _build_argv, builtin_argv
from agentkit.agent._host import prepare_system_prompt
from agentkit.agent._sandbox import (
    _SANDBOX_SYSTEM_PROMPT_DIR,
    _bwrap_options,
    _sandbox_system_prompt_path,
    _write_box,
)


def test_prepare_system_prompt_permissions_and_cleanup() -> None:
    with prepare_system_prompt(None) as none_path:
        assert none_path is None

    captured: Path | None = None
    with prepare_system_prompt("be concise\nline 2") as sp_path:
        assert sp_path is not None
        captured = sp_path
        assert sp_path.read_text(encoding="utf-8") == "be concise\nline 2"
        assert stat.S_IMODE(sp_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(sp_path.parent.stat().st_mode) == 0o700
    assert captured is not None
    assert not captured.exists() and not captured.parent.exists()


def test_host_run_and_session_deliver_system_prompt_and_clean_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_cli: Callable[..., Path]
) -> None:
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    work = tmp_path / "work"
    work.mkdir()
    script = fake_cli(tmp_path / "claude", fail_prompt="fail")
    cfg = LaunchConfig(runner="claude", model="m", binary_path=script)
    ws = HostWorkspace(work)

    # Stateless run() with system_prompt.
    res = run(
        "hello",
        config=cfg,
        workspace=ws,
        ledger_path=None,
        system_prompt="You are terse.",
    )
    assert res.record.ok, res.record.error_message
    info = json.loads(res.record.reply or "")
    assert info["sp_text"] == "You are terse."
    assert info["sp_mode"] == 0o600 and info["dir_mode"] == 0o700
    assert not Path(info["sp_path"]).exists()
    assert not Path(info["sp_path"]).parent.exists()

    # Empty string system_prompt is allowed and writes an empty 0600 file.
    empty_res = run("hi", config=cfg, workspace=ws, ledger_path=None, system_prompt="")
    assert empty_res.record.ok
    empty_info = json.loads(empty_res.record.reply or "")
    assert empty_info["sp_text"] == "" and empty_info["sp_mode"] == 0o600
    assert not Path(empty_info["sp_path"]).exists()

    # Temp file is also removed when the CLI fails with nonzero exit.
    failed = run(
        "fail", config=cfg, workspace=ws, ledger_path=None, system_prompt="sys"
    )
    assert not failed.record.ok
    failed_path = Path(failed.record.error_message.strip())
    assert not failed_path.exists() and not failed_path.parent.exists()

    # Session keeps sending system_prompt on resumed turns (for compaction / snapshot-off).
    session = Session(cfg, ws, ledger_path=None, system_prompt="Session rules.")
    t1 = session.turn("first").record
    t2 = session.turn("second").record
    assert t1.ok and t2.ok and session.turns == 2
    i1 = json.loads(t1.reply or "")
    i2 = json.loads(t2.reply or "")
    assert i1["sp_text"] == "Session rules." and i2["sp_text"] == "Session rules."
    assert "--resume" not in i1["argv"] and "--resume" in i2["argv"]
    assert not Path(i1["sp_path"]).exists()
    assert not Path(i2["sp_path"]).exists()

    # External resume_id also forwards system_prompt to Claude and cleans up.
    resumed = Session(
        cfg, ws, resume_id="claude-s1", ledger_path=None, system_prompt="Resumed rules."
    )
    tr = resumed.turn("third").record
    assert tr.ok
    ir = json.loads(tr.reply or "")
    assert ir["sp_text"] == "Resumed rules." and "--resume" in ir["argv"]
    assert not Path(ir["sp_path"]).exists()


def test_system_prompt_rejected_on_unsupported_runners_and_bad_values(
    tmp_path: Path,
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    host_ws = HostWorkspace(work)
    sb_ws = SandboxWorkspace({})

    for runner in ("codex", "agy"):
        cfg = LaunchConfig(runner=runner, model="m")
        with pytest.raises(ConfigError, match="system_prompt"):
            OneShotRequest(
                "c1", cfg, host_ws, FULL_TOOLS, "hi", 10.0, system_prompt="s"
            )
        with pytest.raises(ConfigError, match="system_prompt"):
            OneShotRequest("c1", cfg, sb_ws, FULL_TOOLS, "hi", 10.0, system_prompt="s")
        with pytest.raises(ConfigError, match="system_prompt"):
            run(
                "hi", config=cfg, workspace=host_ws, ledger_path=None, system_prompt="s"
            )
        with pytest.raises(ConfigError, match="system_prompt"):
            run("hi", config=cfg, workspace=sb_ws, ledger_path=None, system_prompt="s")
        with pytest.raises(ConfigError, match="system_prompt"):
            Session(cfg, host_ws, ledger_path=None, system_prompt="s")
        with pytest.raises(ConfigError, match="system_prompt"):
            _build_argv(
                runner,
                f"/x/{runner}",
                "m",
                "high",
                sandboxed=False,
                system_prompt_file=Path("/tmp/p"),
            )
        with pytest.raises(ConfigError, match="system_prompt"):
            builtin_argv(
                runner, f"/x/{runner}", "m", "high", system_prompt_file="/tmp/p"
            )

    claude_cfg = LaunchConfig(runner="claude", model="m")
    for bad in (123, b"bytes", "a\0b", "\ud800"):
        bad_val: Any = bad
        with pytest.raises(ConfigError, match="system_prompt"):
            run("hi", config=claude_cfg, workspace=host_ws, system_prompt=bad_val)
        with pytest.raises(ConfigError, match="system_prompt"):
            Session(claude_cfg, host_ws, system_prompt=bad_val)
        with pytest.raises(ConfigError, match="system_prompt"):
            OneShotRequest(
                "c1", claude_cfg, host_ws, FULL_TOOLS, "hi", 10.0, system_prompt=bad_val
            )

    # CustomRunner receives system_prompt on OneShotRequest across fresh and resumed turns.
    seen: list[tuple[str | None, str | None]] = []
    custom_cfg = LaunchConfig(
        runner=CustomRunner(
            "fake",
            lambda req: (
                seen.append((req.resume_id, req.system_prompt)),
                RunnerResult(reply="ok", native_session_id="s-1"),
            )[1],
        ),
        model="m",
    )
    assert run(
        "hi", config=custom_cfg, workspace=sb_ws, ledger_path=None, system_prompt="sp"
    ).record.ok
    custom_session = Session(custom_cfg, host_ws, ledger_path=None, system_prompt="sp2")
    assert custom_session.turn("hi").record.ok
    assert custom_session.turn("again").record.ok
    assert (
        Session(
            custom_cfg,
            host_ws,
            resume_id="s-ext",
            ledger_path=None,
            system_prompt="sp3",
        )
        .turn("ext")
        .record.ok
    )
    assert seen == [(None, "sp"), (None, "sp2"), ("s-1", "sp2"), ("s-ext", "sp3")]


def test_sandbox_system_prompt_wiring_and_permissions(tmp_path: Path) -> None:
    box = tmp_path / "box"
    box.mkdir()
    _write_box(box, [], system_prompt="sandbox system prompt")
    sp_dir = box / "sysprompt"
    sp_file = sp_dir / "system_prompt.txt"
    assert sp_file.read_text(encoding="utf-8") == "sandbox system prompt"
    assert stat.S_IMODE(sp_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(sp_file.stat().st_mode) == 0o600

    target = _sandbox_system_prompt_path("call123")
    assert target.startswith(f"{_SANDBOX_SYSTEM_PROMPT_DIR}/")
    opts = _bwrap_options(
        SandboxWorkspace({}), box, [], {}, system_prompt_target=target
    )
    idx = opts.index(target)
    assert opts[idx - 2 : idx + 1] == [
        "--ro-bind",
        str(sp_file),
        target,
    ]

    argv = builtin_argv("claude", "/x/claude", "m", "high", system_prompt_file=target)
    assert argv[-2:] == ["--system-prompt-file", target]


@pytest.mark.usefixtures("require_bwrap")
def test_sandbox_end_to_end_system_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_cli: Callable[..., Path]
) -> None:
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    script = fake_cli(tmp_path / "tool" / "bin" / "claude", fail_prompt="fail")
    cfg = LaunchConfig(runner="claude", model="m", binary_path=script)
    scratch = tmp_path / "scratch"
    ws = SandboxWorkspace({}, scratch_dir=scratch)
    res = run(
        "hello",
        config=cfg,
        workspace=ws,
        ledger_path=None,
        system_prompt="sandbox rules",
    )
    assert res.record.ok, res.record.error_message
    info = json.loads(res.record.reply or "")
    assert info["sp_path"] == _sandbox_system_prompt_path(res.record.call_id)
    assert info["sp_text"] == "sandbox rules"
    assert info["sp_mode"] == 0o600
    assert not list(scratch.iterdir())


def test_run_store_prompt_opt_out_and_validation(tmp_path: Path) -> None:
    secret = "SECRET-value-1234"
    ledger = tmp_path / "calls.sqlite"
    ws = SandboxWorkspace({})
    responses = iter(
        [
            RunnerResult(reply="r1", transcript=b"raw"),
            RunnerResult(error_kind="timed_out", error_message="slow"),
            RunnerResult(reply="r3"),
            RunnerResult(reply="r4"),
        ]
    )
    cfg = LaunchConfig(
        runner=CustomRunner("fake", lambda req: next(responses)),
        model="m",
        secret_env=["MY_SECRET"],
        extra_env={"MY_SECRET": secret},
    )

    res1 = run(
        f"keep in memory {secret}",
        config=cfg,
        workspace=ws,
        ledger_path=ledger,
        store_prompt=False,
    )
    assert res1.ledger_error is None
    assert res1.record.prompt == "keep in memory " + "*" * len(secret)
    stored1 = read_call(res1.record.call_id, ledger_path=ledger)
    assert stored1 == replace(res1.record, prompt=None)

    res2 = run(
        "failed prompt",
        config=cfg,
        workspace=ws,
        ledger_path=ledger,
        store_prompt=False,
    )
    assert (
        res2.record.error_kind == "timed_out" and res2.record.prompt == "failed prompt"
    )
    stored2 = read_call(res2.record.call_id, ledger_path=ledger)
    assert stored2 == replace(res2.record, prompt=None)

    res3 = run("stored prompt", config=cfg, workspace=ws, ledger_path=ledger)
    assert read_call(res3.record.call_id, ledger_path=ledger) == res3.record

    blocker = tmp_path / "blocker"
    blocker.write_text("")
    res4 = run(
        "still in memory",
        config=cfg,
        workspace=ws,
        ledger_path=blocker / "calls.sqlite",
        store_prompt=False,
    )
    assert res4.ledger_error is not None and res4.record.prompt == "still in memory"

    for bad in (0, 1, None, "false", "true"):
        bad_val: Any = bad
        with pytest.raises(ConfigError, match="store_prompt"):
            run("hi", config=cfg, workspace=ws, ledger_path=None, store_prompt=bad_val)
