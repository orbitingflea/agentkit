"""Hook intake, Dekker lock burst coalescing, empty workspace, and spawn tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import Plugin, Post, _cli
from tests.helper import _support

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_cli_invalid_args_exit_1(tree: Any) -> None:
    assert _cli.entrypoint([]) == 1
    assert _cli.entrypoint(["unknown"]) == 1
    assert _cli.entrypoint(["hook"]) == 1
    assert _cli.entrypoint(["run"]) == 1


@pytest.mark.parametrize("args", [["sweep"], ["run", "/tmp/unused-root"]])
def test_cli_invalid_config_toml_reports_path_without_traceback(
    tree: Any,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
) -> None:
    tree.write_config('x = [\nenv = { TOKEN = "hidden }\n')
    assert _cli.entrypoint(args) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert str(tree.conf_path) in err
    assert "invalid TOML" in err
    assert "Traceback" not in err
    assert "hidden" not in err


def test_cli_invalid_config_subprocess_and_non_toml_read_errors(
    tree: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tree.write_config("x = [\n")
    env = {
        "HOME": str(tree.home),
        "PATH": os.environ.get("PATH", ""),
        "XDG_CONFIG_HOME": str(tree.config_home),
        "XDG_STATE_HOME": str(tree.state_home),
        "PYTHONPATH": str(_REPO_ROOT / "src"),
    }
    res = subprocess.run(
        [sys.executable, "-m", "agentkit", "helper", "sweep"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 2
    assert res.stdout == ""
    assert str(tree.conf_path) in res.stderr
    assert "Traceback" not in res.stderr

    assert _cli.entrypoint(["--help"]) == 0
    assert "usage:" in capsys.readouterr().out

    tree.conf_path.unlink()
    tree.conf_path.symlink_to(tree.tmp / "missing.toml")
    assert _cli.entrypoint(["sweep"]) == 2
    assert str(tree.conf_path) in capsys.readouterr().err

    plain_file = tree.tmp / "plain-file"
    plain_file.write_text("", encoding="utf-8")
    tree.conf_path.unlink()
    tree.conf_path.symlink_to(plain_file / "config.toml")
    assert _cli.entrypoint(["sweep"]) == 2
    assert str(tree.conf_path) in capsys.readouterr().err

    tree.conf_path.unlink()
    tree.conf_path.write_bytes(b"\xff\xfe")
    assert _cli.entrypoint(["sweep"]) == 2
    err = capsys.readouterr().err
    assert str(tree.conf_path) in err and "invalid UTF-8" in err

    tree.write_config("n = " + ("9" * 5000) + "\n")
    assert _cli.entrypoint(["sweep"]) == 2
    err = capsys.readouterr().err
    assert str(tree.conf_path) in err and "invalid TOML" in err

    # Non-directory parent matches Rust is_missing_file (ENOTDIR -> empty config).
    tree.conf_path.unlink()
    tree.conf_dir.rmdir()
    tree.conf_dir.write_text("not a dir", encoding="utf-8")
    assert _cli.entrypoint(["sweep"]) == 0
    assert capsys.readouterr().err == ""

    # Disabled helper stays idle even when config.toml is unreadable.
    tree.conf_dir.unlink()
    tree.conf_dir.mkdir()
    tree.conf_path.write_bytes(b"\xff\xfe")
    mod_cfg = tree.home / ".agentkit" / "config.json"
    mod_cfg.parent.mkdir(parents=True, exist_ok=True)
    mod_cfg.write_text('{"modules": {"helper": false}}\n', encoding="utf-8")
    assert _cli.entrypoint(["sweep"]) == 0
    assert capsys.readouterr().err == ""


def test_helper_hook_bin_respects_env_before_checkout_and_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    built = repo / "hooks-rs" / "target" / "release" / "agentkit-hooks-runner"
    built.parent.mkdir(parents=True)
    built.write_text("#!/bin/sh\n", encoding="utf-8")
    built.chmod(0o755)

    custom = tmp_path / "custom-target" / "agentkit-hooks-runner"
    custom.parent.mkdir(parents=True)
    custom.write_text("#!/bin/sh\n", encoding="utf-8")
    custom.chmod(0o755)

    path_dir = tmp_path / "bin"
    path_dir.mkdir()
    on_path = path_dir / "agentkit-hooks-runner"
    on_path.write_text("#!/bin/sh\n", encoding="utf-8")
    on_path.chmod(0o755)

    monkeypatch.setattr(_support, "_REPO_ROOT", repo)
    monkeypatch.setenv("PATH", str(path_dir))

    monkeypatch.setenv("AGENTKIT_HOOKS_RUNNER_BIN", str(custom))
    assert _support.helper_hook_bin() == custom

    monkeypatch.setenv("AGENTKIT_HOOKS_RUNNER_BIN", str(tmp_path / "missing-runner"))
    with pytest.raises(AssertionError, match="AGENTKIT_HOOKS_RUNNER_BIN"):
        _support.helper_hook_bin()

    monkeypatch.delenv("AGENTKIT_HOOKS_RUNNER_BIN")
    assert _support.helper_hook_bin() == built

    built.unlink()
    assert _support.helper_hook_bin() == on_path

    on_path.unlink()
    with pytest.raises(AssertionError, match="AGENTKIT_HOOKS_RUNNER_BIN"):
        _support.helper_hook_bin()


def test_dekker_lock_probe_coalesces_burst_and_redrains_late_event(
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
    root = tree.root_for("s-burst", "light")
    for _ in range(3):
        tree.enqueue("s-burst", "light", tree.event(session_id="s-burst"))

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
                " ".join(sorted(ctx.events[-1])) if ctx.cursor is None else None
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
    tree.enqueue("del-1", "memory", ev)
    assert _cli.entrypoint(["run", str(tree.root_for("del-1", "memory"))]) == 0

    assert fake_agent.session_cwds == [tree.state_root / "empty"]
    assert fake_agent.session_turns[0]["tools"] == []
    assert [(t["resume_id"], t["prompt"]) for t in fake_agent.session_turns] == [
        (None, "CATALOG-36K\n\nagent cwd event launch session_id")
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
