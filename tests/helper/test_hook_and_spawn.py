"""Hook intake, Dekker lock burst coalescing, empty workspace, and spawn tests."""

from __future__ import annotations

import fcntl
import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import Plugin, Post, _cli


def _send_hook(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    event: dict[str, Any],
) -> int:
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(event)))
    rc = _cli.entrypoint(["hook"])
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""
    return rc


def test_hook_silence_exit_codes_recursion_guard_and_launches(
    tree: Any,
    spawner: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tree.write_config(
        '[helper.light]\nworkspace = "transcript"\nlaunch = { model = "m" }\n'
        'launches = ["interactive-cli", "t3-thread", "t3-delegate"]\nwhen = [{ events = ["Stop"] }]\n'
        '[plugin.watch]\nentry = "unused"\nhelper = "light"\n'
    )

    assert _cli.entrypoint([]) == 1
    assert _cli.entrypoint(["unknown"]) == 1
    assert _cli.entrypoint(["run"]) == 1

    monkeypatch.setenv("AGENTKIT_AUTOMATED", "1")
    assert _send_hook(monkeypatch, capsys, tree.event()) == 0
    assert spawner.roots == []
    monkeypatch.delenv("AGENTKIT_AUTOMATED")

    assert _send_hook(monkeypatch, capsys, tree.event(automated=True)) == 0
    assert spawner.roots == []

    assert _send_hook(monkeypatch, capsys, tree.event(launch="subagent")) == 0
    assert spawner.roots == []

    assert _send_hook(monkeypatch, capsys, tree.event(automated=False)) == 0
    assert len(spawner.roots) == 1

    assert _send_hook(monkeypatch, capsys, tree.event(launch="t3-delegate")) == 0
    assert len(spawner.roots) == 2


def test_dekker_lock_probe_coalesces_burst_and_redrains_late_event(
    tree: Any,
    fake_agent: Any,
    spawner: Any,
    plugin: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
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
        'launches = ["interactive-cli", "t3-thread"]\nwhen = [{ events = ["Stop"] }]\n'
        f'[plugin.p]\nentry = "{mod}"\nhelper = "light"\n'
    )

    assert _send_hook(monkeypatch, capsys, tree.event(session_id="s-burst")) == 0
    assert len(spawner.roots) == 1
    root = spawner.roots[0]

    with open(root / "lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert _send_hook(monkeypatch, capsys, tree.event(session_id="s-burst")) == 0
        assert _send_hook(monkeypatch, capsys, tree.event(session_id="s-burst")) == 0
        assert len(spawner.roots) == 1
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
    spawner: Any,
    inbox: Any,
    plugin: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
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

    ev = tree.event(
        event="PromptSubmit",
        launch="t3-delegate",
        session_id="del-1",
        prompt="fix tests",
    )
    assert _send_hook(monkeypatch, capsys, ev) == 0
    assert _cli.entrypoint(["run", str(spawner.roots[0])]) == 0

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


def test_hook_queues_all_due_helpers_before_first_spawn(
    tree: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conf: dict[str, Any] = {
        "helper": {
            "alpha": {
                "workspace": "empty",
                "launch": {"model": "m"},
                "launches": ["interactive-cli", "t3-thread"],
                "when": [{"events": ["Stop"]}],
            },
            "beta": {
                "workspace": "empty",
                "launch": {"model": "m"},
                "launches": ["interactive-cli", "t3-thread"],
                "when": [{"events": ["Stop"]}],
            },
        },
        "plugin": {
            "p_alpha": {"entry": "unused_a", "helper": "alpha"},
            "p_beta": {"entry": "unused_b", "helper": "beta"},
        },
    }
    root_alpha = tree.root_for("s-multi", "alpha")
    root_beta = tree.root_for("s-multi", "beta")

    snapshots: list[tuple[Path, list[str], list[str]]] = []

    def record_spawn(root: Path, **kw: Any) -> None:
        snapshots.append(
            (root, tree.queue_files(root_alpha), tree.queue_files(root_beta))
        )

    monkeypatch.setattr(_cli, "spawn", record_spawn)
    _cli.hook(tree.event(session_id="s-multi"), conf)

    assert [s[0] for s in snapshots] == [root_alpha, root_beta]
    # Both helpers are already durably queued on disk before the first spawn runs.
    assert len(snapshots[0][1]) == 1
    assert len(snapshots[0][2]) == 1

    # Even if the first spawn aborts, the second helper's event is already queued.
    root_fail_a = tree.root_for("s-multi-abort", "alpha")
    root_fail_b = tree.root_for("s-multi-abort", "beta")

    def fail_first_spawn(root: Path, **kw: Any) -> None:
        raise RuntimeError(f"spawn failed for {root}")

    monkeypatch.setattr(_cli, "spawn", fail_first_spawn)
    with pytest.raises(RuntimeError, match="spawn failed"):
        _cli.hook(tree.event(session_id="s-multi-abort"), conf)

    assert len(tree.queue_files(root_fail_a)) == 1
    assert len(tree.queue_files(root_fail_b)) == 1


def test_hook_entrypoint_does_not_import_launcher(tmp_path: Path) -> None:
    env = {
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src"),
    }
    code = (
        "import io, json, sys\n"
        "from agentkit.helper import _cli\n"
        "sys.stdin = io.StringIO(json.dumps({'event': 'Stop', 'session_id': 's1'}))\n"
        "assert _cli.entrypoint(['hook']) == 0\n"
        "assert 'agentkit.agent' not in sys.modules\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
