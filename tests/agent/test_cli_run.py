from __future__ import annotations

import io
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from agentkit.agent import _cli, list_calls
from agentkit.agent._cli import main

FAKE = """#!/bin/sh
prompt=$(cat)
if [ "$prompt" = fail ]; then echo "Error: Not logged in" >&2; exit 1; fi
printf '{"type":"result","subtype":"success","is_error":false,"result":"%s %s %s"}' \\
  "$prompt" "$(cat /data/a.txt)" "$(pwd)"
"""


@pytest.fixture
def fake_claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    tool = tmp_path / "tool" / "bin"
    tool.mkdir(parents=True)
    (tool / "claude").write_text(FAKE)
    (tool / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tool}:{os.environ.get('PATH', '/usr/bin:/bin')}")
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.txt").write_text("file")
    return data


@pytest.mark.usefixtures("require_bwrap")
def test_run_prints_reply_and_records(
    fake_claude: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ledger = tmp_path / "calls.sqlite"
    mount = f"/data={fake_claude}"
    common = ["run", "--runner", "claude", "--model", "m", "--mount", mount]
    assert main([*common, "--ledger", str(ledger), "--tag", "k=v", "hello"]) == 0
    assert capsys.readouterr().out == "hello file /work\n"
    (record,) = list_calls(ledger_path=ledger)
    assert record.ok and dict(record.tags) == {"k": "v"} and record.runner == "claude"
    assert main([*common, "--no-ledger", "--cwd", "/data", "--json", "x"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["reply"] == "x file /data" and data["ledger_error"] is None
    assert "transcript" not in data
    assert len(list_calls(ledger_path=ledger)) == 1


@pytest.mark.usefixtures("require_bwrap")
def test_run_reports_failure_and_reads_stdin(
    fake_claude: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("fail"))
    args = ["run", "--runner", "claude", "--model", "m", "--no-ledger", "-"]
    assert main(args) == 1
    assert "setup_failed: Error: Not logged in" in capsys.readouterr().err


@pytest.mark.usefixtures("require_bwrap")
def test_run_pipes_utf8_on_windows(
    fake_claude: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = io.BytesIO()
    prompt = io.BytesIO("检查".encode())
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(prompt, encoding="cp1252"))
    monkeypatch.setattr("sys.stdout", io.TextIOWrapper(output, encoding="cp1252"))
    monkeypatch.setattr(_cli, "IS_WINDOWS", True)
    mount = f"/data={fake_claude}"
    args = ["run", "--runner", "claude", "--model", "m", "--mount", mount]
    assert main([*args, "--no-ledger", "--json", "-"]) == 0
    sys.stdout.flush()
    assert json.loads(output.getvalue().decode())["reply"] == "检查 file /work"


@pytest.mark.parametrize(
    "extra",
    [
        ["--mount", "nodelimiter"],
        ["--mount", "/code="],
        ["--mount", "=/tmp"],
        ["--tag", "=v"],
        ["--memory-limit-mb", "-1"],
        ["--memory-limit-mb", "1"],
        ["--memory-limit-mb", "15"],
        ["--runner", "gpt"],
        ["--lane", "fast"],
        ["--lane", ""],
        ["--no-ledger", "--ledger", "x.sqlite"],
    ],
)
def test_run_rejects_bad_flags(extra: list[str]) -> None:
    with pytest.raises(SystemExit):
        main(["run", "--runner", "claude", "--model", "m", *extra, "p"])


def test_run_reports_config_errors(capsys: pytest.CaptureFixture[str]) -> None:
    args = ["run", "--runner", "claude", "--model", "m", "--no-ledger"]
    assert main([*args, "--mount", "/usr=/tmp", "p"]) == 1
    assert "reserved" in capsys.readouterr().err
    assert main([*args, "--timeout", "nan", "p"]) == 1
    assert "timeout" in capsys.readouterr().err


@pytest.mark.usefixtures("require_bwrap")
def test_run_forwards_lane_to_launch_hook(
    fake_claude: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    write_exe: Callable[..., Path],
) -> None:
    log_path = tmp_path / "lanes.jsonl"
    hook = write_exe(
        tmp_path / "hook.py",
        """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
cmd = sys.argv[1]
req = json.loads(sys.stdin.read())
if cmd == "prepare":
    with Path(os.environ["LANE_LOG"]).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(req["lane"]) + "\\n")
    sys.stdout.write(json.dumps({"v": 1, "lease_id": "l1", "lease_epoch": 1}))
else:
    sys.stdout.write(json.dumps({"ok": True}))
""",
    )
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    monkeypatch.setenv("LANE_LOG", str(log_path))
    common = [
        "run",
        "--runner",
        "claude",
        "--model",
        "m",
        "--mount",
        f"/data={fake_claude}",
        "--no-ledger",
    ]
    assert main([*common, "hello"]) == 0
    assert main([*common, "--lane", "short", "hello"]) == 0
    assert main([*common, "--lane", "long", "hello"]) == 0
    capsys.readouterr()
    lanes = [json.loads(line) for line in log_path.read_text("utf-8").splitlines()]
    assert lanes == ["call", "short", "long"]


@pytest.mark.usefixtures("require_bwrap")
@pytest.mark.parametrize("runner", ["claude", "codex", "agy"])
def test_suite_headless_run(
    tmp_path: Path,
    runner: str,
    fake_cli: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from agentkit.cli import main as dispatch

    binary = fake_cli(tmp_path / "tool/bin" / runner, reply="ready")
    monkeypatch.setenv("PATH", f"{binary.parent}:{os.environ['PATH']}")
    monkeypatch.delenv("T3CODE_THREAD_ID", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    args = ["run", "--runner", runner, "--model", "test", "--no-ledger", "hello"]
    assert dispatch(args) == 0
    assert capsys.readouterr().out == "ready\n"
