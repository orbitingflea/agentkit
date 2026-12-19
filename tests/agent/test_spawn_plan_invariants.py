from __future__ import annotations

import ast
import contextlib
import json
import os
import sys
from collections.abc import Callable, Generator
from pathlib import Path

import pytest

from agentkit.agent import (
    FULL_TOOLS,
    AllowlistTools,
    ConfigError,
    HostWorkspace,
    LaunchConfig,
    McpServer,
    OneShotRequest,
    Session,
    _proc,
    run,
)
from agentkit.agent._allowlist import codex_allowlist_args
from agentkit.agent._argv import (
    InvalidResumeError,
    builtin_argv,
    host_argv,
    host_argv_and_secrets,
)
from agentkit.agent._builtin import BwrapWrap, SpawnPlan, resolve_binary, run_builtin
from agentkit.agent._env_hook import PreparedLaunch

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_d18_codex_allowlist_mcp_env_scrubbed_in_run_and_session(
    tmp_path: Path, fake_cli: Callable[..., Path]
) -> None:
    secret = "sk-codex-mcp-secret-token-987654"
    cli = fake_cli(tmp_path / "codex")
    tools = AllowlistTools(
        mcp_servers={
            "srv": McpServer(["python3", "/srv/mcp.py"], {"API_TOKEN": secret})
        },
        allowed_mcp_tools=("srv/ping",),
    )
    config = LaunchConfig(runner="codex", model="m", effort="low", binary_path=cli)
    ws = HostWorkspace(tmp_path)

    res = run("hi", config=config, workspace=ws, tools=tools, ledger_path=None)
    assert res.record.ok and res.record.reply is not None
    assert res.record.transcript is not None
    assert secret not in res.record.reply
    assert secret.encode() not in res.record.transcript
    assert "*" * len(secret) in res.record.reply

    sess = Session(config=config, workspace=ws, tools=tools, ledger_path=None)
    turn = sess.turn("hi again")
    assert turn.record.ok and turn.record.reply is not None
    assert turn.record.transcript is not None
    assert secret not in turn.record.reply
    assert secret.encode() not in turn.record.transcript
    assert "*" * len(secret) in turn.record.reply


def test_d18_codex_allowlist_mcp_env_scrubbed_on_cli_error(
    tmp_path: Path, write_exe: Callable[..., Path]
) -> None:
    secret = "sk-codex-mcp-stderr-secret-998877"
    escaped_secret = 'tok-"quoted"-\\-value-123456'
    cli = write_exe(
        tmp_path / "codex",
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "sys.stderr.write('failed cmd: ' + ' '.join(sys.argv) + '\\n')\n"
        "sys.exit(2)\n",
    )
    tools = AllowlistTools(
        mcp_servers={
            "srv": McpServer(
                ["python3", "/srv/mcp.py"],
                {"KEY": secret, "ESCAPED": escaped_secret},
            )
        },
        allowed_mcp_tools=("srv/ping",),
    )
    config = LaunchConfig(runner="codex", model="m", effort="low", binary_path=cli)
    res = run(
        "hi",
        config=config,
        workspace=HostWorkspace(tmp_path),
        tools=tools,
        ledger_path=None,
    )
    assert res.record.status == "error"
    assert res.record.transcript is not None
    assert secret not in res.record.error_message
    assert secret.encode() not in res.record.transcript
    assert "quoted" not in res.record.error_message
    assert b"quoted" not in res.record.transcript
    assert "*" * len(secret) in res.record.error_message


def test_d18_codex_allowlist_mcp_env_scrubbed_on_timeout(
    tmp_path: Path, write_exe: Callable[..., Path]
) -> None:
    secret = "sk-codex-timeout-secret-554433"
    cli = write_exe(
        tmp_path / "codex",
        "#!/usr/bin/env python3\n"
        "import sys, time\n"
        "sys.stderr.write('running: ' + ' '.join(sys.argv) + '\\n')\n"
        "sys.stderr.flush()\n"
        "time.sleep(30)\n",
    )
    tools = AllowlistTools(
        mcp_servers={"srv": McpServer(["python3", "/srv/mcp.py"], {"TOK": secret})},
        allowed_mcp_tools=("srv/ping",),
    )
    config = LaunchConfig(
        runner="codex", model="m", effort="low", timeout_seconds=0.3, binary_path=cli
    )
    res = run(
        "hi",
        config=config,
        workspace=HostWorkspace(tmp_path),
        tools=tools,
        ledger_path=None,
    )
    assert res.record.error_kind == "timed_out"
    assert res.record.transcript is not None
    assert secret.encode() not in res.record.transcript
    assert ("*" * len(secret)).encode() in res.record.transcript


@pytest.mark.usefixtures("require_bwrap")
def test_d18_codex_allowlist_mcp_env_scrubbed_through_host_bwrap_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: Callable[..., Path],
    write_exe: Callable[..., Path],
) -> None:
    secret = "sk-codex-bwrap-hook-secret-776655"
    cli = fake_cli(tmp_path / "codex")
    mount_src = tmp_path / "mount-src"
    mount_src.mkdir()
    mount_dst = tmp_path / "mount-dst"
    mount_dst.mkdir()
    hook = write_exe(
        tmp_path / "hook.py",
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "cmd = sys.argv[1]\n"
        "if cmd == 'prepare':\n"
        f"    print(json.dumps({{'v': 1, 'lease_id': 'l-bwrap', 'lease_epoch': 1, 'env': {{}}, 'mounts': [{{'src': {str(mount_src)!r}, 'dst': {str(mount_dst)!r}, 'rw': False}}]}}))\n"
        "else:\n"
        "    print(json.dumps({'ok': True}))\n",
    )
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")
    tools = AllowlistTools(
        mcp_servers={"srv": McpServer(["python3", "/srv/mcp.py"], {"KEY": secret})},
        allowed_mcp_tools=("srv/ping",),
    )
    config = LaunchConfig(runner="codex", model="m", effort="low", binary_path=cli)
    res = run(
        "hi",
        config=config,
        workspace=HostWorkspace(tmp_path),
        tools=tools,
        ledger_path=None,
    )
    assert res.record.ok and res.record.reply is not None
    assert res.record.transcript is not None
    assert secret not in res.record.reply
    assert secret.encode() not in res.record.transcript
    assert "*" * len(secret) in res.record.reply


def test_codex_allowlist_args_collects_only_active_deduped_secrets() -> None:
    dup = "sk-shared-secret-value-1111"
    uniq = "sk-second-secret-value-2222"
    unused = "sk-unused-server-secret-3333"
    tools = AllowlistTools(
        mcp_servers={
            "first": McpServer(["python3", "a.py"], {"A": dup, "B": uniq}),
            "second": McpServer(["python3", "b.py"], {"C": dup}),
            "unused": McpServer(["python3", "u.py"], {"U": unused}),
            "noenv": McpServer(["python3", "n.py"]),
        },
        allowed_mcp_tools=("first/t1", "second/t2", "noenv/t3"),
    )
    argv, secrets = codex_allowlist_args(tools)
    assert secrets == (dup, uniq)
    assert unused not in secrets
    assert any(dup in arg for arg in argv)
    assert not any(unused in arg for arg in argv)

    empty_argv, empty_secrets = codex_allowlist_args(
        AllowlistTools(allow_readonly_builtins=True)
    )
    assert empty_argv and empty_secrets == ()


def test_shared_argv_parity_and_mode_differences(tmp_path: Path) -> None:
    secret = "sk-codex-argv-secret-445566"
    tools = AllowlistTools(
        mcp_servers={"srv": McpServer(["python3", "s.py"], {"K": secret})},
        allowed_mcp_tools=("srv/run",),
    )
    c_host, c_sec = host_argv_and_secrets(
        "claude", "/bin/claude", "m", "high", tools=tools, allowlist_dir=tmp_path
    )
    assert c_host == host_argv(
        "claude", "/bin/claude", "m", "high", tools=tools, allowlist_dir=tmp_path
    )
    assert c_sec == ()
    assert "--safe-mode" not in c_host
    assert "--safe-mode" in builtin_argv("claude", "/bin/claude", "m", "high")

    x_host, x_sec = host_argv_and_secrets(
        "codex", "/bin/codex", "m", "high", tools=tools
    )
    assert x_host == host_argv("codex", "/bin/codex", "m", "high", tools=tools)
    assert x_sec == (secret,)
    x_sb = builtin_argv("codex", "/bin/codex", "m", "high")
    assert "project_root_markers=[]" in x_sb
    assert "--dangerously-bypass-approvals-and-sandbox" in x_sb
    assert "--sandbox" in x_host

    a_host, a_sec = host_argv_and_secrets("agy", "/bin/agy", "m", "low")
    a_sb = builtin_argv("agy", "/bin/agy", "m", "low")
    assert a_sec == ()
    assert a_host[a_host.index("--output-format") + 1] == "stream-json"
    assert a_sb[a_sb.index("--output-format") + 1] == "json"

    with pytest.raises(InvalidResumeError):
        host_argv("codex", "/bin/codex", "m", "low", resume_id="not-a-uuid")
    with pytest.raises(ConfigError):
        builtin_argv("codex", "/bin/codex", "m", "low", system_prompt_file="/sp")
    with pytest.raises(ConfigError):
        builtin_argv("agy", "/bin/agy", "m", "low", system_prompt_file="/sp")


def test_spawn_plan_and_resolve_binary_invariants(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        SpawnPlan(argv=(), env={})
    with pytest.raises(ConfigError):
        BwrapWrap(binary="", options=())

    mutable_env = {"A": "1"}
    plan = SpawnPlan(
        argv=("/bin/true",),
        env=mutable_env,
        secrets=("sec-11111111", "sec-11111111", "sec-22222222"),
    )
    mutable_env["A"] = "mutated"
    assert plan.env["A"] == "1"
    assert plan.secrets == ("sec-11111111", "sec-22222222")

    real_bin = tmp_path / "real-cli"
    real_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    link_bin = tmp_path / "link-cli"
    link_bin.symlink_to(real_bin)
    assert resolve_binary(
        "claude", link_bin, resolve_symlinks=False
    ) == os.path.abspath(link_bin)
    assert resolve_binary(
        "claude", link_bin, resolve_symlinks=True
    ) == os.path.realpath(real_bin)
    with pytest.raises(ConfigError, match="not a file"):
        resolve_binary("claude", tmp_path)
    with pytest.raises(ConfigError, match="not found"):
        resolve_binary("definitely-missing-cli", None, path=str(tmp_path))


def test_run_builtin_preserves_plan_secrets_on_proc_error_and_releases_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_cli: Callable[..., Path],
    write_exe: Callable[..., Path],
) -> None:
    cli = fake_cli(tmp_path / "codex")
    secret = "sk-proc-error-plan-secret-123456"
    monkeypatch.setattr(_proc, "_find_memrun", lambda: None)

    events_path = tmp_path / "hook-events.jsonl"
    hook = write_exe(
        tmp_path / "hook.py",
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"with open({str(events_path)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1] == 'prepare':\n"
        "    print(json.dumps({'v': 1, 'lease_id': 'owned-lease', 'lease_epoch': 1, 'env': {}}))\n"
        "else:\n"
        "    print(json.dumps({'ok': True}))\n",
    )
    monkeypatch.setenv("AGENTKIT_LAUNCH_HOOK", f"{sys.executable} {hook}")

    ws = HostWorkspace(tmp_path, memory_limit_mb=16)
    cfg = LaunchConfig(runner="codex", model="m", binary_path=cli)
    req = OneShotRequest("c1", cfg, ws, FULL_TOOLS, prompt="hi", timeout_seconds=5.0)

    @contextlib.contextmanager
    def make_plan(
        _runner: str, program: str, _bwrap: str | None, _active: PreparedLaunch | None
    ) -> Generator[SpawnPlan, None, None]:
        yield SpawnPlan(argv=(program,), env={}, secrets=(secret,))

    res = run_builtin(
        req,
        runner="codex",
        home_isolated=False,
        memory_limit_mb=16,
        mode="host",
        lane="call",
        ephemeral=True,
        cwd_for_hook=str(tmp_path),
        plan_spawn=make_plan,
    )
    assert res.error_kind == "setup_failed"
    assert "memrun" in res.error_message
    assert secret in res.secrets
    events = [
        json.loads(line) for line in events_path.read_text("utf-8").splitlines() if line
    ]
    assert [ev[0] for ev in events] == ["prepare", "release"]


def test_builtin_is_sole_process_and_lease_executor_for_host_and_sandbox() -> None:
    forbidden = {
        "run_process",
        "write_bwrap_args",
        "launch_lease",
        "maybe_prepare_launch",
        "release_result",
    }
    for name in ("_host.py", "_sandbox.py"):
        path = REPO_ROOT / "src" / "agentkit" / "agent" / name
        tree = ast.parse(path.read_text("utf-8"), filename=str(path))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported.update(alias.name for alias in node.names)
        assert not (imported & forbidden), f"{name} imported {imported & forbidden}"
