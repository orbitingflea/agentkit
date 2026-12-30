# Runs the Windows sandbox plan on any system, with a stand-in for wxc-exec.exe.

from __future__ import annotations

import json
import os
import stat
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
    _mxc,
    _platform,
    _sandbox,
    _sandbox_windows,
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
        pass_env=options.pop("pass_env", ()),
    )
    config = LaunchConfig(
        runner=runner,
        model="m",
        binary_path=program,
        timeout_seconds=timeout,
        secret_env=("API_TOKEN",),
        prompt_caching=options.pop("prompt_caching", True),
        extra_env=options.pop("extra_env", {}),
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


def test_codex_allowlist_bridges_mcp_servers_over_loopback_http(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wxc_log: Path,
    write_exe: Callable[..., Path],
) -> None:
    mcp_server = write_exe(
        tmp_path / "server" / "tool",
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    if 'id' in msg and msg['id'] is not None:\n"
        "        reply = {'jsonrpc': '2.0', 'id': msg['id'], 'result': {'tok': os.environ.get('MCP_SECRET')}}\n"
        "        sys.stdout.write(json.dumps(reply) + '\\n')\n"
        "        sys.stdout.flush()\n",
    )
    codex = write_exe(
        tmp_path / "bin" / "codex",
        f"#!{sys.executable}\n"
        "import json, os, sys, urllib.request\n"
        "args = sys.argv[1:]\n"
        "url = None\n"
        "token_env = None\n"
        "for i, a in enumerate(args):\n"
        "    if a == '-c' and i + 1 < len(args):\n"
        "        if args[i+1].startswith('mcp_servers.files.url='):\n"
        "            url = json.loads(args[i+1].split('=', 1)[1])\n"
        "        elif args[i+1].startswith('mcp_servers.files.bearer_token_env_var='):\n"
        "            token_env = json.loads(args[i+1].split('=', 1)[1])\n"
        "req = urllib.request.Request(\n"
        "    url,\n"
        "    data=json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'read'}).encode(),\n"
        "    headers={'Authorization': f'Bearer {os.environ[token_env]}', 'Content-Type': 'application/json'},\n"
        ")\n"
        "with urllib.request.urlopen(req, timeout=5) as resp:\n"
        "    mcp_reply = json.loads(resp.read())\n"
        "payload = json.dumps({'argv': args, 'reply': mcp_reply['result']})\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 't-1'}))\n"
        "print(json.dumps({'type': 'item.completed', 'item': {'type': 'agent_message', 'text': payload}}))\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 1, 'output_tokens': 1}}))\n",
    )
    monkeypatch.setenv("PATH", str(mcp_server.parent))
    tools = AllowlistTools(
        mcp_servers={
            "files": McpServer(("tool",), {"MCP_SECRET": "mcp-secret-987654"})
        },
        allowed_mcp_tools=("files/read",),
    )
    record = _launch("codex", codex, tmp_path, tools=tools)
    assert record.ok, record.error_message
    assert "mcp-secret-987654" not in (record.reply or "")
    out = json.loads(record.reply or "")
    assert "mcp_servers.files.required=true" in out["argv"]
    assert not any(a.startswith("mcp_servers.files.command=") for a in out["argv"])
    assert any(
        a.startswith('mcp_servers.files.url="http://127.0.0.1:') for a in out["argv"]
    )
    request = json.loads(wxc_log.read_text("utf-8"))["request"]
    readonly = request["filesystem"]["readonlyPaths"]
    assert str(mcp_server) in readonly
    assert os.path.realpath(sys.base_prefix) in readonly
    assert request["network"] == {"egress": {"default": "allow"}}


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


def test_codex_bridge_refuses_scratch_directory_inside_python_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wxc_log: Path,
    fake_cli: Callable[..., Path],
    write_exe: Callable[..., Path],
) -> None:
    fake_prefix = tmp_path / "python-root"
    fake_prefix.mkdir()
    monkeypatch.setattr(sys, "base_prefix", str(fake_prefix))
    program = fake_cli(tmp_path / "bin" / "codex")
    server = write_exe(tmp_path / "bin" / "mcp-srv", "#!/bin/sh\nexit 0\n")
    tools = AllowlistTools(
        mcp_servers={"review": McpServer((str(server),))},
        allowed_mcp_tools=("review/read_file",),
    )
    record = _launch(
        "codex",
        program,
        tmp_path,
        tools=tools,
        scratch_dir=fake_prefix / "scratch",
    )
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


def test_find_program_resolves_relative_paths_without_searching_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    cwd_exe = work / "tools" / "server.exe"
    cwd_exe.parent.mkdir(parents=True)
    cwd_exe.write_bytes(b"cwd")
    path_dir = tmp_path / "pathdir"
    path_exe = path_dir / "tools" / "server.exe"
    path_exe.parent.mkdir(parents=True)
    path_exe.write_bytes(b"path")
    bare_exe = path_dir / "bare.exe"
    bare_exe.write_bytes(b"bare")
    cmd_script = work / "tools" / "server.cmd"
    cmd_script.write_bytes(b"cmd")

    monkeypatch.chdir(work)
    monkeypatch.setattr(_platform, "IS_WINDOWS", True)

    assert (
        _platform.find_program("./tools/server.exe", path=str(path_dir))
        == "./tools/server.exe"
    )
    assert _platform.find_program("./tools/server", path="") == "./tools/server.exe"
    assert _platform.find_program("./tools/server.cmd", path=str(path_dir)) is None
    assert _platform.find_program("", path=str(path_dir)) is None
    assert _platform.find_program("bare", path=str(path_dir)) == str(bare_exe)

    cwd_exe.unlink()
    assert _platform.find_program("./tools/server.exe", path=str(path_dir)) is None


def test_relative_mcp_server_resolves_from_cwd_not_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wxc_log: Path,
    fake_cli: Callable[..., Path],
    write_exe: Callable[..., Path],
) -> None:
    work = tmp_path / "caller"
    cwd_server = write_exe(work / "tools" / "server.exe", "#!/bin/sh\nexit 0\n")
    path_dir = tmp_path / "other_path"
    write_exe(path_dir / "tools" / "server.exe", "#!/bin/sh\nexit 0\n")
    monkeypatch.chdir(work)
    monkeypatch.setenv("PATH", str(path_dir))
    monkeypatch.setattr(_platform, "IS_WINDOWS", True)
    program = fake_cli(tmp_path / "bin" / "claude", shebang=f"#!{sys.executable}")
    tools = AllowlistTools(
        mcp_servers={"files": McpServer(("./tools/server.exe",))},
        allowed_mcp_tools=("files/read",),
    )
    record = _launch("claude", program, tmp_path, tools=tools)
    assert record.ok, record.error_message
    request = json.loads(wxc_log.read_text("utf-8"))["request"]
    assert os.path.realpath(cwd_server) in request["filesystem"]["readonlyPaths"]


def test_prompt_caching_false_beats_pass_env_on_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wxc_log: Path,
    fake_cli: Callable[..., Path],
) -> None:
    monkeypatch.setenv("DISABLE_PROMPT_CACHING", "0")
    program = fake_cli(
        tmp_path / "bin" / "claude",
        shebang=f"#!{sys.executable}",
        env_fields={"disable_cache": "DISABLE_PROMPT_CACHING"},
    )
    record = _launch(
        "claude",
        program,
        tmp_path,
        pass_env=("DISABLE_PROMPT_CACHING",),
        prompt_caching=False,
    )
    assert record.ok, record.error_message
    assert json.loads(record.reply or "")["disable_cache"] == "1"

    override = _launch(
        "claude",
        program,
        tmp_path,
        pass_env=("DISABLE_PROMPT_CACHING",),
        prompt_caching=False,
        extra_env={"DISABLE_PROMPT_CACHING": "0"},
    )
    assert override.ok, override.error_message
    assert json.loads(override.reply or "")["disable_cache"] == "0"


def test_private_box_dir_retries_collisions_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = tmp_path / "shared"
    scratch.mkdir(mode=0o755)
    before_mode = stat.S_IMODE(scratch.stat().st_mode)
    calls: list[Path] = []
    real_make = _sandbox_windows._make_private_dir

    def flaky_make(path: Path) -> None:
        calls.append(path)
        if len(calls) == 1:
            raise FileExistsError(path)
        real_make(path)

    monkeypatch.setattr(_sandbox_windows, "_make_private_dir", flaky_make)
    with _sandbox_windows._private_box_dir(scratch) as box:
        assert len(calls) == 2
        assert box == calls[1]
        assert stat.S_IMODE(box.stat().st_mode) == 0o700
        locked = box / "locked.txt"
        locked.write_text("secret", encoding="utf-8")
        locked.chmod(0o400)
    assert not box.exists()
    assert stat.S_IMODE(scratch.stat().st_mode) == before_mode


@pytest.mark.parametrize(
    "payload",
    [
        b'{"error":{"code":"backend_error","message":null}}',
        b'{"error":{"code":"backend_error","message":123}}',
        b'{"error":{"code":"backend_error","message":{}}}',
        b'{"error":{"code":"backend_error"}}',
    ],
)
def test_mxc_non_string_error_message_does_not_crash(
    payload: bytes,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wxc_log: Path,
    write_exe: Callable[..., Path],
) -> None:
    assert _mxc.read_mxc_error(payload) == "failed"
    program = write_exe(tmp_path / "bin" / "claude", f"#!{sys.executable}\n")
    monkeypatch.setenv("FAKE_WXC_ERROR", payload.decode("ascii"))
    record = _launch("claude", program, tmp_path)
    assert record.error_kind == "sandbox_failed"
