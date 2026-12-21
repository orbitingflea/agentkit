"""Worker CLI exit codes, late-event redrain, empty workspace, and spawn tests."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import Plugin, Post, _cli
from agentkit.helper._root import Root


def test_cli_exit_codes_and_redrain_late_event(
    tree: Any,
    fake_agent: Any,
    plugin: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_batches: list[int] = []
    mod = plugin.register(
        Plugin(
            preamble=lambda ctx: "pre",
            prompt=lambda ctx: (seen_batches.append(len(ctx.events)), "go")[1],
            handle=lambda ctx, rec: (),
        )
    )
    tree.write_config(
        '[helper.light]\nworkspace = "empty"\nlaunch = { model = "m" }\n'
        'launches = ["t3-thread"]\nwhen = [{ events = ["Stop"] }]\n'
        f'[plugin.p]\nentry = "{mod}"\nhelper = "light"\n'
    )

    assert _cli.entrypoint([]) == 1
    assert _cli.entrypoint(["unknown"]) == 1
    assert _cli.entrypoint(["hook"]) == 1
    assert _cli.entrypoint(["run"]) == 1

    root = tree.root_for("s-burst", "light")
    for _ in range(3):
        Root(root).enqueue(tree.event(session_id="s-burst"))
    assert len(tree.queue_files(root)) == 3

    orig_batch = _cli.batch
    late_dropped = False

    def batch_with_late(r: Path, conf: dict[str, Any]) -> bool:
        nonlocal late_dropped
        ran = orig_batch(r, conf)
        if not ran and not late_dropped:
            late_dropped = True
            late = r / "queue" / "9999999999999999999.1.deadbeef.json"
            late.write_text(
                json.dumps(tree.event(session_id="s-burst")), encoding="utf-8"
            )
        return ran

    monkeypatch.setattr(_cli, "batch", batch_with_late)
    assert _cli.entrypoint(["run", str(root)]) == 0
    assert seen_batches == [3, 1]
    assert tree.queue_files(root) == []


def test_workspace_empty_turn1_no_transcript_with_t3_delegate(
    tree: Any,
    fake_agent: Any,
    inbox: Any,
    plugin: Any,
) -> None:
    mod = plugin.register(
        Plugin(
            preamble=lambda ctx: "CATALOG-36K",
            prompt=lambda ctx: (
                f"prompt={ctx.events[-1]['prompt']}" if ctx.cursor is None else None
            ),
            handle=lambda ctx, rec: (Post(f"mem:{rec.reply}", "m1", 60.0),),
        )
    )
    tree.write_config(
        f"inbox_cmd = {json.dumps(inbox.cmd)}\n"
        '[helper.memory]\nworkspace = "empty"\nlaunch = { model = "m" }\n'
        'launches = ["t3-thread", "t3-delegate"]\n'
        'when = [{ events = ["PromptSubmit"], every_s = 60 }]\n'
        f'[plugin.agentkit-memory]\nentry = "{mod}"\nhelper = "memory"\n'
    )
    fake_agent.add_turn("g-001")

    root = tree.root_for("del-1", "memory")
    Root(root).enqueue(
        tree.event(
            event="PromptSubmit",
            launch="t3-delegate",
            session_id="del-1",
            prompt="fix tests",
        )
    )
    assert _cli.entrypoint(["run", str(root)]) == 0

    assert fake_agent.session_cwds == [tree.state_root / "empty"]
    assert fake_agent.session_turns[0]["tools"] == []
    assert [(t["resume_id"], t["prompt"]) for t in fake_agent.session_turns] == [
        (None, "CATALOG-36K\n\nprompt=fix tests")
    ]
    assert inbox.texts() == ["mem:g-001"]


def test_spawn_systemd_escaping_env_allowlist_and_fallback(
    tree: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tree.tmp / "dir$HOME" / "light"
    root.mkdir(parents=True)
    monkeypatch.setenv("SECRET_TOKEN", "do-not-leak")
    monkeypatch.setenv("PYTHONPATH", "/custom/py")

    captured: list[tuple[list[str], dict[str, Any]]] = []
    popens: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(_cli.sys, "executable", "/opt/$bin/python3")
    monkeypatch.setattr(
        _cli.subprocess,
        "run",
        lambda cmd, **kw: (captured.append((cmd, kw)), SimpleNamespace(returncode=0))[
            1
        ],
    )
    monkeypatch.setattr(
        _cli.subprocess, "Popen", lambda cmd, **kw: popens.append((cmd, kw))
    )

    _cli.spawn(root)
    assert popens == []
    unit_cmd, run_kw = captured[0]
    sep = unit_cmd.index("--")
    flags, payload = unit_cmd[:sep], unit_cmd[sep + 1 :]
    assert flags[0] == "systemd-run" and "--working-directory=/" in flags
    assert "--setenv=PYTHONPATH" in flags and "--setenv=SECRET_TOKEN" not in flags
    assert "SECRET_TOKEN" not in run_kw["env"]
    assert run_kw["env"]["PYTHONPATH"] == "/custom/py"
    assert run_kw["stdin"] == subprocess.DEVNULL
    assert run_kw["stdout"] == subprocess.DEVNULL
    assert run_kw["stderr"] == subprocess.DEVNULL
    assert payload[:6] == [
        "/opt/$bin/python3",
        "-P",
        "-m",
        "agentkit",
        "helper",
        "run",
    ]
    assert payload[6] == str(root).replace("$", "$$")

    def _fail_run(cmd: list[str], **kw: Any) -> SimpleNamespace:
        if kw.get("check"):
            raise subprocess.CalledProcessError(1, cmd)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(_cli.subprocess, "run", _fail_run)
    _cli.spawn(root)
    assert len(popens) == 1
    p_cmd, p_kw = popens[0]
    assert p_cmd == [
        "/opt/$bin/python3",
        "-P",
        "-m",
        "agentkit",
        "helper",
        "run",
        str(root),
    ]
    assert p_kw["cwd"] == "/" and p_kw["start_new_session"] is True
    assert p_kw["stdin"] == subprocess.DEVNULL and "SECRET_TOKEN" not in p_kw["env"]

    def missing_run(cmd: list[str], **kw: Any) -> Any:
        raise FileNotFoundError("systemd-run")

    monkeypatch.setattr(_cli.subprocess, "run", missing_run)
    _cli.spawn(root)
    assert len(popens) == 2
