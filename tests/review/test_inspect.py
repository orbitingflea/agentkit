"""Tests for the read-only tools of built-in reviewers, alone and started by each CLI."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
from fakes import write_exe
from workspace_support import freeze_workspace

from agentkit._mcp import McpToolReply
from agentkit.agent import _builtin
from agentkit.review import CODE_MOUNT, PathTarget, SeatProfile
from agentkit.review._inspect import PAGE_BYTES, TOOL_NAMES, Inspector, call_tool
from agentkit.review._runner import run_attempt

pytestmark = pytest.mark.skipif(shutil.which("rg") is None, reason="rg unavailable")


@pytest.fixture
def inspector(git_repo: Any, tmp_path: Path) -> Inspector:
    git_repo.commit("base", files={"src/a.py": "x = 1\n", ".gitignore": "*.log\n"})
    git_repo.write("src/a.py", "x = 2\n")
    git_repo.write("src/deep/b.txt", "needle one\nNEEDLE two\n")
    git_repo.write("run.log", "needle in an ignored file\n")
    git_repo.git("add", "src")
    note = tmp_path / "note"
    note.write_text("ctx\n", encoding="utf-8")
    (tmp_path / "secret").write_text("private\n", encoding="utf-8")
    (git_repo.path / "escape").symlink_to(tmp_path / "secret")
    rg = shutil.which("rg", path="/usr/bin:/bin") or shutil.which("rg")
    assert rg is not None
    return Inspector({str(p): p for p in (git_repo.path, note)}, rg=rg)


def _ok(inspector: Inspector, name: str, **arguments: Any) -> str:
    reply = call_tool(inspector, name, arguments)
    assert not reply.is_error, reply.text
    return reply.text


def _error(inspector: Inspector, name: str, **arguments: Any) -> str:
    reply: McpToolReply = call_tool(inspector, name, arguments)
    assert reply.is_error, reply.text
    return reply.text


def test_file_tools_read_list_match_and_search(
    inspector: Inspector, tmp_path: Path
) -> None:
    assert _ok(inspector, "read_file", path="src/a.py") == "1\tx = 2\n"
    assert _ok(inspector, "read_file", path=str(tmp_path / "note")) == "1\tctx\n"
    assert (
        _ok(inspector, "read_file", path="src/deep/b.txt", start_line=2, line_count=1)
        == "2\tNEEDLE two\n"
    )
    assert _ok(inspector, "list_directory", path="src") == "a.py\ndeep/\n"

    code = inspector.code
    assert _ok(inspector, "find_files", glob="src/**/*.txt") == (
        f"{code}/src/deep/b.txt\n"
    )
    assert _ok(inspector, "search_text", pattern="needle (one|in)") == (
        f"{code}/run.log:1:needle in an ignored file\n"
        f"{code}/src/deep/b.txt:1:needle one\n"
    )
    assert _ok(
        inspector, "search_text", pattern="needle", glob="*.txt", ignore_case=True
    ).splitlines() == [
        f"{code}/src/deep/b.txt:1:needle one",
        f"{code}/src/deep/b.txt:2:NEEDLE two",
    ]
    assert _ok(inspector, "search_text", pattern="absent") == "(no output)"
    assert "regex parse error" in _error(inspector, "search_text", pattern="(")


def test_git_tools_show_the_staged_change_and_the_base(inspector: Inspector) -> None:
    diff = _ok(inspector, "git_diff")
    assert "-x = 1\n+x = 2\n" in diff and "+needle one\n" in diff
    assert "needle" not in _ok(inspector, "git_diff", paths=["src/a.py"])
    assert _ok(inspector, "git_show", object="HEAD:src/a.py") == "x = 1\n"
    assert "base" in _ok(inspector, "git_log", max_count=1)
    assert "M  src/a.py\n" in _ok(inspector, "git_status")
    summary = _ok(inspector, "git_diff", stat=True)
    assert "2 files changed" in summary and "@@" not in summary


def test_tools_reject_escapes_options_and_bad_arguments(
    inspector: Inspector, tmp_path: Path
) -> None:
    for path in ("../secret", "escape", "/etc/passwd"):
        assert "outside the review input" in _error(inspector, "read_file", path=path)
        assert "outside the review input" in _error(
            inspector, "search_text", pattern="private", path=path
        )
    written = tmp_path / "written"
    for name, key in (("git_diff", "base"), ("git_show", "object")):
        assert "not a revision" in _error(
            inspector, name, **{key: f"--output={written}"}
        )
    assert "not a revision" in _error(inspector, "git_log", revision="--all")
    assert not written.exists()
    assert "missing argument: path" in _error(inspector, "read_file")
    assert "unknown argument" in _error(inspector, "git_status", command="id")
    assert "invalid integer" in _error(inspector, "git_status", cursor=-1)


def test_long_output_is_paged_without_loss(inspector: Inspector) -> None:
    lines = "".join(f"line {i}\n" for i in range(2_000))
    content = f"{lines}{'é' * PAGE_BYTES}\nend\n"
    (inspector.code / "big.txt").write_text(content, encoding="utf-8")
    note = re.compile(r"\n\[More output follows\. .*cursor=(\d+)\.\]$")

    pages: list[str] = []
    cursor = 0
    while True:
        page = _ok(inspector, "search_text", pattern="", path="big.txt", cursor=cursor)
        assert len(page.encode("utf-8")) < PAGE_BYTES + 200
        more = note.search(page)
        pages.append(page[: more.start()] if more else page)
        if more is None:
            break
        cursor = int(more[1])
    prefix = re.compile(
        rf"^{re.escape(str(inspector.code))}/big\.txt:\d+:", re.MULTILINE
    )
    assert prefix.sub("", "".join(pages)) == content


_PYTHON = os.path.realpath(getattr(sys, "_base_executable", None) or sys.executable)

# Starts the tool server from the configuration that each real CLI would read.
_FAKE_CLI = (
    f"#!{_PYTHON}\n"
    + r"""import json, os, subprocess, sys, tomllib
from pathlib import Path

argv = sys.argv[1:]
sys.stdin.read()
name = Path(sys.argv[0]).name
if name == "claude":
    config = json.loads(Path(argv[argv.index("--mcp-config") + 1]).read_text())
    server = config["mcpServers"]["review"]
    shell = argv[argv.index("--tools") + 1] != "" or "--safe-mode" in argv
elif name == "agy":
    root = Path(os.environ["HOME"])
    config = json.loads((root / ".gemini/config/mcp_config.json").read_text())
    server = config["mcpServers"]["review"]
    denied = json.loads((root / "settings.json").read_text())["permissions"]["deny"]
    shell = "command(*)" not in denied
else:
    pairs = [argv[i + 1] for i, arg in enumerate(argv) if arg == "-c"]
    config = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        config[key] = tomllib.loads("v=" + value)["v"]
    server = {k: config["mcp_servers.review." + k] for k in ("command", "args")}
    shell = ("--disable", "shell_tool") not in list(zip(argv, argv[1:]))

calls = [
    ("tools/list", {}),
    ("tools/call", {"name": "git_diff", "arguments": {}}),
    ("tools/call", {"name": "search_text", "arguments": {"pattern": "x = "}}),
    ("tools/call", {"name": "read_file", "arguments": {"path": "/attachments/note"}}),
]
lines = [
    json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params})
    for i, (method, params) in enumerate(calls)
]
done = subprocess.run(
    [server["command"], *server["args"]],
    input="\n".join(lines) + "\n",
    capture_output=True,
    text=True,
)
if done.returncode:
    sys.exit(done.stderr)
tools, *replies = [json.loads(line)["result"] for line in done.stdout.splitlines()]
tmp = os.statvfs("/tmp")
reply = json.dumps(
    {
        "python": os.path.realpath(sys.executable),
        "shell": shell,
        "tools": [tool["name"] for tool in tools["tools"]],
        "texts": [reply["content"][0]["text"] for reply in replies],
        "tmp_bytes": tmp.f_blocks * tmp.f_frsize,
        "cwd": os.path.realpath(os.getcwd()),
        "bypass": any("bypass" in arg for arg in argv),
        "cwd_entries": os.listdir(),
    }
)
if name == "claude":
    print(json.dumps({"type": "system", "subtype": "init", "session_id": "s-1", "mcp_servers": [{"name": "review", "status": "connected"}]}))
    print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": reply}))
elif name == "agy":
    print(json.dumps({"status": "SUCCESS", "response": reply}))
else:
    item = {"type": "agent_message", "text": reply}
    print(json.dumps({"type": "item.completed", "item": item}))
    print(json.dumps({"type": "turn.completed", "usage": {}}))
"""
)


@pytest.mark.parametrize(
    "sandbox",
    [
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                shutil.which("bwrap") is None, reason="bwrap unavailable"
            ),
        ),
        False,
    ],
)
@pytest.mark.parametrize("runner", ["claude", "codex", "agy"])
def test_built_in_runners_get_the_same_tools_and_no_shell(
    runner: str,
    sandbox: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    git_repo: Any,
) -> None:
    git_repo.commit("base", files={"a.py": "x = 1\n"})
    git_repo.branch("feat")
    git_repo.commit("change", files={"a.py": "x = 2\n"})
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("AGENTKIT_LAUNCH_HOOK", raising=False)
    monkeypatch.delenv("AGENT_LAUNCH_HOOK", raising=False)
    fake_bin = tmp_path / "cli" / "bin"
    write_exe(fake_bin / runner, _FAKE_CLI)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ['PATH']}")

    if not sandbox:
        monkeypatch.setattr(_builtin, "_find_sandbox_program", pytest.fail)

    with freeze_workspace(
        git_repo.target(), {"note": "ctx"}, staging_dir=tmp_path / "stage"
    ) as ws:
        # The push gate can start a review with GIT_DIR set to the pushed repository.
        monkeypatch.setenv("GIT_DIR", str(tmp_path / "other.git"))
        record = run_attempt(
            seat=SeatProfile("s", runner, "m", "high"),
            attempt=1,
            mounts=ws.mounts,
            cwd=CODE_MOUNT,
            prompt="review this",
            timeout_seconds=30.0,
            memory_limit_mb=0,
            scratch_dir=tmp_path / "scratch",
            custom_runners={},
            sandbox=sandbox,
        ).record
    assert record.ok and record.reply is not None, record.error_message
    seen = json.loads(record.reply)
    diff, search, note = seen["texts"]
    assert "-x = 1\n+x = 2\n" in diff
    assert search == "/code/a.py:1:x = 2\n"
    assert note == "1\tctx"
    assert seen["python"] == _PYTHON
    assert seen["tools"] == list(TOOL_NAMES)
    assert seen["shell"] is False
    assert seen["cwd_entries"] == []
    assert record.home_isolated is sandbox
    if sandbox:
        assert seen["tmp_bytes"] == 64 * 1024 * 1024
        assert seen["cwd"] == "/work"
    else:
        assert Path(seen["cwd"]).parent == Path(os.path.realpath(tmp_path / "scratch"))
        assert record.workspace_kind == "host"
        assert seen["bypass"] is False
        assert list((tmp_path / "scratch").iterdir()) == []


def test_plain_file_review_git_tools_ignore_parent_repo(
    tmp_path: Path, git_repo: Any
) -> None:
    git_repo.commit("outer-secret", files={"secret.txt": "outer\n"})
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "doc.txt").write_text("hello\n", encoding="utf-8")
    rg = shutil.which("rg", path="/usr/bin:/bin") or shutil.which("rg")
    assert rg is not None

    with freeze_workspace(
        PathTarget(plain), staging_dir=git_repo.path / "staging"
    ) as ws:
        tools = Inspector({str(CODE_MOUNT): ws.mounts[CODE_MOUNT]}, rg=rg)
        assert _ok(tools, "read_file", path="doc.txt") == "1\thello\n"
        for name, args in (
            ("git_status", {}),
            ("git_log", {}),
            ("git_diff", {}),
            ("git_show", {"object": "HEAD"}),
        ):
            err = _error(tools, name, **args)
            assert "not a git repository" in err
            assert "outer-secret" not in err
            assert "secret.txt" not in err
