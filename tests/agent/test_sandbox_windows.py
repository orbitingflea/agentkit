# Runs the Windows sandbox plan on any system, with a stand-in for wxc-exec.exe.

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
from fakes import RunnerName

from agentkit.agent import (
    AllowlistTools,
    CallRecord,
    ConfigError,
    LaunchConfig,
    McpServer,
    SandboxWorkspace,
    _builtin,
    _sandbox,
    run,
)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="uses script programs")

_FAKE_WXC = f"""#!{sys.executable}
import json, os, shlex, subprocess, sys
request_file = sys.argv[sys.argv.index("--config") + 1]
with open(request_file, encoding="utf-8") as fh:
    request = json.load(fh)
with open(os.environ["FAKE_WXC_LOG"], "w", encoding="utf-8") as fh:
    json.dump({{"file": request_file, "request": request}}, fh)
if error := os.environ.get("FAKE_WXC_ERROR"):
    sys.exit(error)
process = request["process"]
words = shlex.shlex(process["commandLine"], posix=True, punctuation_chars=False)
words.whitespace_split, words.quotes, words.commenters = True, '"', ""
env = dict(pair.split("=", 1) for pair in process["env"])
try:
    done = subprocess.run(
        list(words), env=env, cwd=process["cwd"], timeout=process["timeout"] / 1000
    )
except subprocess.TimeoutExpired:
    sys.exit('{{"error":{{"code":"backend_error","message":"script timed out after 1ms"}}}}')
sys.exit(done.returncode)
"""


@pytest.fixture
def wxc_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_exe: Callable[..., Path]
) -> Path:
    program = write_exe(tmp_path / "mxc" / "wxc-exec", _FAKE_WXC)
    log = tmp_path / "wxc.json"
    monkeypatch.setenv("FAKE_WXC_LOG", str(log))
    monkeypatch.setattr(_sandbox, "IS_WINDOWS", True)
    monkeypatch.setattr(_builtin, "_find_sandbox_program", lambda: str(program))
    return log


def _launch(
    runner: RunnerName,
    program: Path,
    tmp_path: Path,
    *,
    timeout: float = 60,
    **options: Any,
) -> CallRecord:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True, exist_ok=True)
    workspace = SandboxWorkspace(
        {PurePosixPath("/target"): repo},
        cwd=PurePosixPath("/target/src"),
        scratch_dir=options.pop("scratch_dir", tmp_path / "scratch"),
        auth_files=options.pop("auth_files", ()),
    )
    config = LaunchConfig(
        runner=runner,
        model="m",
        binary_path=program,
        timeout_seconds=timeout,
        secret_env=("API_TOKEN",),
    )
    return run(
        "hello",
        config=config,
        workspace=workspace,
        ledger_path=None,
        **options,
    ).record


def test_agent_sees_host_paths_and_a_private_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wxc_log: Path,
    fake_cli: Callable[..., Path],
) -> None:
    monkeypatch.setenv("API_TOKEN", "token-value-1234")
    monkeypatch.setenv("UNRELATED", "x")
    program = fake_cli(
        tmp_path / "bin" / "claude",
        shebang=f"#!{sys.executable}",
        env_fields={"home": "HOME", "token": "API_TOKEN", "other": "UNRELATED"},
    )
    record = _launch("claude", program, tmp_path, system_prompt="be brief")
    assert record.ok, record.error_message
    reply = json.loads(record.reply or "")
    log = json.loads(wxc_log.read_text("utf-8"))
    box = Path(log["file"]).parent
    assert reply["cwd"] == str(tmp_path / "repo" / "src")
    assert reply["home"] == str(box / "home")
    assert reply["sp_text"] == "be brief"
    assert reply["other"] is None
    assert "token-value-1234" not in (record.reply or "")
    files = log["request"]["filesystem"]
    assert files["readwritePaths"] == [str(box / n) for n in ("home", "tmp", "work")]
    assert files["readonlyPaths"] == [
        str(program),
        str(box / "config"),
        str(tmp_path / "repo"),
    ]
    assert not box.exists()


def test_login_files_are_copied_into_the_private_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wxc_log: Path,
    write_exe: Callable[..., Path],
) -> None:
    login = tmp_path / "user" / ".codex" / "auth.json"
    login.parent.mkdir(parents=True)
    login.write_text('{"token": "login-secret-value-123456"}', "utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    program = write_exe(
        tmp_path / "bin" / "codex",
        f"#!{sys.executable}\n"
        "import os, pathlib, sys\n"
        "sys.exit(pathlib.Path(os.environ['CODEX_HOME'], 'auth.json').read_text())\n",
    )
    record = _launch("codex", program, tmp_path, auth_files=(login,))
    assert record.error_message
    assert "token" in record.error_message
    assert "login-secret-value-123456" not in record.error_message


@pytest.mark.parametrize("runner", ["claude", "agy"])
def test_tool_server_starts_by_full_path(
    runner: RunnerName,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wxc_log: Path,
    fake_cli: Callable[..., Path],
    write_exe: Callable[..., Path],
) -> None:
    server = write_exe(tmp_path / "server" / "tool", "#!/bin/sh\nexit 0\n")
    monkeypatch.setenv("PATH", str(server.parent))
    program = fake_cli(tmp_path / "bin" / runner, shebang=f"#!{sys.executable}")
    tools = AllowlistTools(
        mcp_servers={"files": McpServer(("tool",))},
        allowed_mcp_tools=("files/read",),
    )
    record = _launch(runner, program, tmp_path, tools=tools)
    assert record.ok, record.error_message
    request = json.loads(wxc_log.read_text("utf-8"))["request"]
    assert str(server) in request["filesystem"]["readonlyPaths"]


def test_mxc_timeout_and_error_are_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wxc_log: Path,
    write_exe: Callable[..., Path],
) -> None:
    program = write_exe(
        tmp_path / "bin" / "claude",
        f"#!{sys.executable}\nimport time\ntime.sleep(60)\n",
    )
    assert _launch("claude", program, tmp_path, timeout=1).error_kind == "timed_out"
    monkeypatch.setenv(
        "FAKE_WXC_ERROR", '{"error":{"code":"backend_error","message":"x"}}'
    )
    assert _launch("claude", program, tmp_path).error_kind == "sandbox_failed"


def test_scratch_directory_inside_a_mount_is_refused(
    tmp_path: Path, wxc_log: Path, fake_cli: Callable[..., Path]
) -> None:
    program = fake_cli(tmp_path / "bin" / "claude")
    scratch = tmp_path / "repo" / "scratch"
    record = _launch("claude", program, tmp_path, scratch_dir=scratch)
    assert record.error_kind == "setup_failed"
    assert "inside the mounted folder" in record.error_message
    assert not wxc_log.exists()


def test_script_launcher_is_refused_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = tmp_path / "codex.cmd"
    launcher.touch()
    monkeypatch.setattr(_builtin, "IS_WINDOWS", True)
    with pytest.raises(ConfigError, match="AGENTKIT_CODEX_BIN"):
        _builtin.resolve_binary("codex", launcher)
