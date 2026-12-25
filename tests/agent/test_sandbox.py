from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path, PurePosixPath

import pytest

from agentkit.agent import ConfigError, LaunchConfig, SandboxWorkspace, _proc, run
from agentkit.agent._allowlist import toml_str
from agentkit.agent._argv import builtin_argv
from agentkit.agent._builtin import classify_error
from agentkit.agent._sandbox import (
    _collect_program_binds,
    auth_file_secrets,
    read_auth_files,
    shebang_interpreter,
    tool_roots_for_binary,
    wrapper_exec_targets,
)

HOME = Path(os.path.realpath(Path.home()))


def test_builtin_argv_shapes() -> None:
    claude = builtin_argv("claude", "/x/claude", "m", "high")
    assert claude[:2] == ["/x/claude", "-p"] and "--no-session-persistence" in claude
    codex = builtin_argv("codex", "/x/codex", "m", 'h"i')
    assert 'model_reasoning_effort="h\\"i"' in codex and codex[-1] == "-"
    assert "--ephemeral" in codex
    agy = builtin_argv("agy", "/x/agy", "m", "low")
    assert agy[agy.index("--effort") + 1] == "low"
    with pytest.raises(ConfigError):
        builtin_argv("other", "/x", "m", "high")


@pytest.mark.parametrize("bad", ["a\nb", "a\x7f", "a\ud800", "\0"])
def test_toml_str_rejects_control_and_surrogates(bad: str) -> None:
    with pytest.raises(ConfigError):
        toml_str(bad)
    assert toml_str("a\\b") == '"a\\\\b"'


@pytest.mark.parametrize(
    ("binary", "expected"),
    [
        ("/usr/bin/claude", []),
        ("/opt/claude", ["/opt/claude"]),
        ("/opt/tool/bin/claude", ["/opt/tool"]),
        ("/opt/bin/claude", ["/opt/bin"]),
        (f"{HOME}/.local/bin/claude", [f"{HOME}/.local/bin"]),
        (f"{HOME}/.cargo/bin/codex", [f"{HOME}/.cargo/bin"]),
        (f"{HOME}/.local/lib/agy/agy", [f"{HOME}/.local/lib/agy"]),
        (f"{HOME}/claude", [f"{HOME}/claude"]),
        ("/var/tmp/claude", ["/var/tmp/claude"]),
    ],
)
def test_tool_roots_for_binary(binary: str, expected: list[str]) -> None:
    assert tool_roots_for_binary(binary) == [Path(p) for p in expected]


def test_shebang_interpreter(tmp_path: Path) -> None:
    bindir = tmp_path / "pybin"
    bindir.mkdir()
    (bindir / "python3").symlink_to(os.path.realpath(shutil.which("python3") or ""))
    script = tmp_path / "s"
    script.write_text("#!/usr/bin/env -S python3 -u\n")
    assert shebang_interpreter(str(script), str(bindir)) == str(bindir / "python3")
    script.write_text("#!/bin/sh -e\n")
    assert shebang_interpreter(str(script), "") == "/bin/sh"
    for head in ("#!/usr/bin/env\n", "#!\n", "#!relative\n", "plain\n"):
        script.write_text(head)
        assert shebang_interpreter(str(script), str(bindir)) is None
    assert shebang_interpreter(str(tmp_path / "missing"), "") is None


def test_auth_file_secrets() -> None:
    token = "t" * 20
    assert auth_file_secrets(json.dumps({"a": {"b": [token, "short"]}}).encode()) == [
        token
    ]
    text = f'KEY={token}\nOTHER="{"q" * 25}"\nshort=x\n'.encode()
    assert auth_file_secrets(text) == [token, "q" * 25]


def test_read_auth_files_keeps_dest_inside_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    outside = tmp_path / "creds.json"
    outside.write_text("{}")
    dotted = Path("~/../creds.json")
    found = read_auth_files(
        [
            outside,
            dotted,
            tmp_path / "missing",
            tmp_path,
            Path("~no_such_user_agentkit_test/creds.json"),
        ]
    )
    assert [rel for rel, _ in found] == [Path("creds.json"), Path("creds.json")]
    unreadable = tmp_path / "locked.json"
    unreadable.write_text("{}")
    unreadable.chmod(0)
    if os.access(unreadable, os.R_OK):
        pytest.skip("running with permission override")
    assert read_auth_files([unreadable]) == []


def test_classify_error() -> None:
    assert classify_error("bwrap: Can't mount") == "sandbox_failed"
    assert classify_error("Error: Not logged in") == "setup_failed"
    assert classify_error("FATAL: JavaScript heap out of memory") == "memory_limit"
    assert classify_error("HTTP 429") == "model_busy"
    assert classify_error("503 Service Unavailable") == "model_busy"
    assert classify_error("HTTP 429: Quota exceeded") == "quota_exhausted"
    assert (
        classify_error("429 RESOURCE_EXHAUSTED: insufficient_quota")
        == "quota_exhausted"
    )
    assert classify_error("usage limit reached") == "quota_exhausted"
    assert classify_error("req_5034 failed in 4291ms") is None
    assert classify_error("OSError: [Errno 26] Text file busy") is None
    assert classify_error("Killed") is None


FAKE = """#!/usr/bin/env python3
import json, os, sys
prompt = sys.stdin.read()
if prompt.startswith("exit:"):
    print(prompt[5:], file=sys.stderr)
    sys.exit(3)
if prompt == "reported-nonzero":
    print(json.dumps({"type": "result", "subtype": "error_during_execution",
                      "is_error": True, "result": "tool failed"}))
    sys.exit(1)
if prompt == "sleep":
    import time
    time.sleep(60)
try:
    open("/code/new.txt", "w")
    writable = True
except OSError:
    writable = False
info = {
    "argv": sys.argv[1:],
    "cwd": os.getcwd(),
    "env": dict(os.environ),
    "pid1": open("/proc/1/environ", "rb").read().decode(),
    "mounted": open("/code/a.txt").read(),
    "auth": open(os.path.expanduser("~/auth.json")).read(),
    "writable": writable,
    "home_dir": os.path.isdir("HOST_HOME"),
    "prompt": prompt,
}
usage = {"input_tokens": 1, "cache_read_input_tokens": 2,
         "cache_creation_input_tokens": 3, "output_tokens": 4}
print(json.dumps({"type": "result", "subtype": "success", "is_error": False,
                  "result": json.dumps(info), "session_id": "sid-1",
                  "num_turns": 1, "usage": usage}))
"""


@pytest.fixture
def fake_setup(
    tmp_path: Path, write_exe: Callable[..., Path]
) -> tuple[LaunchConfig, SandboxWorkspace]:
    script = write_exe(
        tmp_path / "tool" / "bin" / "claude", FAKE.replace("HOST_HOME", str(HOME))
    )
    code = tmp_path / "code"
    code.mkdir()
    (code / "a.txt").write_text("mounted text")
    auth = tmp_path / "home-auth" / "auth.json"
    auth.parent.mkdir()
    auth.write_text(json.dumps({"token": "AUTHSECRET-" + "x" * 20}))
    config = LaunchConfig(
        runner="claude",
        model="m",
        binary_path=script,
        timeout_seconds=30,
        secret_env=["MY_SECRET"],
        extra_env={"MY_SECRET": "ENVSECRET-abcdefgh", "PLAIN": "p"},
    )
    workspace = SandboxWorkspace(
        {PurePosixPath("/code"): code},
        scratch_dir=tmp_path / "scratch",
        auth_files=[auth],
        pass_env=["PATH", "HOME"],
    )
    return config, workspace


@pytest.mark.usefixtures("require_bwrap")
def test_sandbox_end_to_end_with_fake_cli(
    fake_setup: tuple[LaunchConfig, SandboxWorkspace], tmp_path: Path
) -> None:
    config, workspace = fake_setup
    ledger = tmp_path / "calls.sqlite"
    result = run("hello", config=config, workspace=workspace, ledger_path=ledger)
    record = result.record
    assert record.ok, record.error_message
    assert record.home_isolated and record.native_session_id == "sid-1"
    assert record.usage.context_tokens == 6
    assert "AUTHSECRET" not in (record.reply or "")
    assert "ENVSECRET" not in (record.reply or "")
    assert b"ENVSECRET" not in (record.transcript or b"")
    info = json.loads(record.reply or "")
    assert info["cwd"] == "/work" and info["pid1"] == ""
    assert info["mounted"] == "mounted text" and not info["writable"]
    assert not info["home_dir"] and info["prompt"] == "hello"
    assert info["env"]["HOME"] == "/tmp/sandbox-home"
    assert info["env"]["PLAIN"] == "p" and "PATH" in info["env"]
    assert "--no-session-persistence" in info["argv"]
    assert not list((tmp_path / "scratch").iterdir())


@pytest.mark.usefixtures("require_bwrap")
def test_sandbox_cwd_inside_mount(
    fake_setup: tuple[LaunchConfig, SandboxWorkspace],
) -> None:
    config, workspace = fake_setup
    inside = SandboxWorkspace(
        workspace.mounts, cwd=PurePosixPath("/code"), auth_files=workspace.auth_files
    )
    record = run("hi", config=config, workspace=inside, ledger_path=None).record
    assert record.ok, record.error_message
    assert json.loads(record.reply or "")["cwd"] == "/code"


@pytest.mark.usefixtures("require_bwrap")
@pytest.mark.parametrize(
    ("prompt", "kind"),
    [
        ("exit:boom", "cli_exit_nonzero"),
        ("exit:Error: Not logged in", "setup_failed"),
        ("exit:FATAL ERROR: JavaScript heap out of memory", "memory_limit"),
    ],
)
def test_sandbox_failures(
    fake_setup: tuple[LaunchConfig, SandboxWorkspace], prompt: str, kind: str
) -> None:
    config, workspace = fake_setup
    record = run(prompt, config=config, workspace=workspace, ledger_path=None).record
    assert record.error_kind == kind and prompt[5:] in record.error_message


@pytest.mark.usefixtures("require_bwrap")
def test_sandbox_reported_error_with_nonzero_exit(
    fake_setup: tuple[LaunchConfig, SandboxWorkspace],
) -> None:
    config, workspace = fake_setup
    record = run(
        "reported-nonzero", config=config, workspace=workspace, ledger_path=None
    ).record
    assert (
        record.error_kind == "cli_reported_error"
        and "tool failed" in record.error_message
    )


@pytest.mark.usefixtures("require_bwrap")
def test_sandbox_absolute_symlink_shebang(
    tmp_path: Path, fake_cli: Callable[..., Path]
) -> None:
    hop_bin = tmp_path / "hop" / "bin"
    hop_bin.mkdir(parents=True)
    mid_link = hop_bin / "python3"
    mid_link.symlink_to(os.path.realpath(shutil.which("python3") or ""))
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    py_link = venv_bin / "python3"
    py_link.symlink_to(mid_link)
    script = fake_cli(
        tmp_path / "wrappers" / "claude", reply="ok", shebang=f"#!{py_link}"
    )
    config = LaunchConfig(runner="claude", model="m", binary_path=script)
    record = run(
        "hi", config=config, workspace=SandboxWorkspace({}), ledger_path=None
    ).record
    assert record.ok and record.reply == "ok"


def test_wrapper_exec_targets(tmp_path: Path, write_exe: Callable[..., Path]) -> None:
    real = write_exe(tmp_path / "target" / "bin" / "real", "#!/bin/sh\n")
    spaced = write_exe(tmp_path / "with space" / "real", "#!/bin/sh\n")
    wrapper = write_exe(
        tmp_path / "wrap.sh",
        f'#!/bin/sh\n# exec {real}\nFOO=1 exec {real} "$@"\n',
    )
    assert wrapper_exec_targets(str(wrapper), "") == [str(real)]

    env_wrap = write_exe(
        tmp_path / "env_wrap.sh",
        f'#!/usr/bin/env sh\nexec env -u SECRET BAR=2 "{spaced}" "$@"\n',
    )
    assert wrapper_exec_targets(str(env_wrap), "/usr/bin:/bin") == [str(spaced)]

    flag_wrap = write_exe(
        tmp_path / "flag_wrap.sh",
        f'#!/bin/sh\nexec -a alias -- {real} "$@"\n',
    )
    assert wrapper_exec_targets(str(flag_wrap), "") == [str(real)]

    cont_wrap = write_exe(
        tmp_path / "cont_wrap.sh",
        f'#!/bin/sh\nexec env A=1 \\\n  {real} "$@"\n',
    )
    assert wrapper_exec_targets(str(cont_wrap), "") == [str(real)]

    missing_wrap = write_exe(
        tmp_path / "missing.sh",
        f'#!/bin/sh\nexec {tmp_path / "nope"} "$@"\n',
    )
    assert wrapper_exec_targets(str(missing_wrap), "") == []

    py_script = write_exe(
        tmp_path / "not_shell.py",
        f"#!/usr/bin/env python3\nexec {real}\n",
    )
    assert wrapper_exec_targets(str(py_script), "/usr/bin:/bin") == []

    nvm_bin = tmp_path / "nvm" / "bin"
    write_exe(nvm_bin / "node", "#!/bin/sh\n")
    node_cli = write_exe(tmp_path / "cli" / "bin" / "tool", "#!/usr/bin/env node\n")
    sh_wrap = write_exe(
        tmp_path / "wrap" / "tool", f'#!/bin/sh\nexec {node_cli} "$@"\n'
    )
    binds, extra_dirs = _collect_program_binds(str(sh_wrap), f"{nvm_bin}:/usr/bin:/bin")
    assert tmp_path / "nvm" in binds
    assert tmp_path / "cli" in binds
    assert extra_dirs == []


@pytest.mark.usefixtures("require_bwrap")
def test_sandbox_shell_wrapper_mounts_exec_target(
    tmp_path: Path, fake_cli: Callable[..., Path], write_exe: Callable[..., Path]
) -> None:
    real = fake_cli(tmp_path / "real-root" / "lib" / "claude", reply="wrapped-ok")
    link = tmp_path / "link-root" / "claude"
    link.parent.mkdir(parents=True)
    link.symlink_to(real)
    wrapper = write_exe(
        tmp_path / "sys-wrap" / "claude",
        f'#!/bin/sh\nAGY_CLI_DISABLE_AUTO_UPDATE=true exec {link} "$@"\n',
    )
    config = LaunchConfig(runner="claude", model="m", binary_path=wrapper)
    record = run(
        "hi", config=config, workspace=SandboxWorkspace({}), ledger_path=None
    ).record
    assert record.ok, record.error_message
    assert record.reply == "wrapped-ok"


def test_missing_host_home_does_not_crash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def no_home() -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", staticmethod(no_home))
    assert read_auth_files([]) == []
    auth = tmp_path / "auth.json"
    auth.write_text("{}")
    assert read_auth_files([auth]) == [(Path("auth.json"), b"{}")]
    assert tool_roots_for_binary(str(tmp_path / "tool" / "bin" / "claude")) == [
        tmp_path / "tool"
    ]


@pytest.mark.usefixtures("require_bwrap")
def test_sandbox_timeout(fake_setup: tuple[LaunchConfig, SandboxWorkspace]) -> None:
    config, workspace = fake_setup
    short = replace(config, timeout_seconds=1)
    record = run("sleep", config=short, workspace=workspace, ledger_path=None).record
    assert record.error_kind == "timed_out"


@pytest.mark.usefixtures("require_bwrap")
def test_memory_limit_without_memrun_fails_before_launch(
    fake_setup: tuple[LaunchConfig, SandboxWorkspace],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, workspace = fake_setup
    monkeypatch.setattr(_proc, "_find_memrun", lambda: None)
    capped = SandboxWorkspace(workspace.mounts, memory_limit_mb=16)
    record = run("hi", config=config, workspace=capped, ledger_path=None).record
    assert record.error_kind == "setup_failed" and "memrun" in record.error_message


def test_missing_binaries_are_setup_failures(
    fake_setup: tuple[LaunchConfig, SandboxWorkspace],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, workspace = fake_setup
    missing = LaunchConfig(runner="claude", model="m", binary_path=tmp_path / "nope")
    record = run("hi", config=missing, workspace=workspace, ledger_path=None).record
    assert record.error_kind == "setup_failed" and record.home_isolated
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    plain = LaunchConfig(runner="codex", model="m")
    record = run("hi", config=plain, workspace=workspace, ledger_path=None).record
    assert record.error_kind == "setup_failed" and "codex" in record.error_message


def test_secrets_from_auth_files_reach_the_scrubber(
    fake_setup: tuple[LaunchConfig, SandboxWorkspace], tmp_path: Path
) -> None:
    _, workspace = fake_setup
    missing = LaunchConfig(runner="claude", model="m", binary_path=tmp_path / "nope")
    prompt = "my token is AUTHSECRET-" + "x" * 20
    record = run(prompt, config=missing, workspace=workspace, ledger_path=None).record
    assert record.prompt == "my token is " + "*" * 31


@pytest.mark.usefixtures("require_bwrap")
def test_sandbox_memrun_forwards_pass_fd_and_records_peak_memory(
    fake_setup: tuple[LaunchConfig, SandboxWorkspace],
    tmp_path: Path,
    install_fake_memrun: Callable[..., Path],
) -> None:
    config, workspace = fake_setup
    install_fake_memrun(default_peak_bytes=64 * 1024 * 1024)
    capped = replace(workspace, memory_limit_mb=256)
    ledger = tmp_path / "calls.sqlite"
    res = run("hello", config=config, workspace=capped, ledger_path=ledger)
    assert res.record.ok, res.record.error_message
    assert res.peak_memory_mb == 64 and res.record.peak_memory_mb == 64
