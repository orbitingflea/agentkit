from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import _proc

CODEX_TID = "019d0000-0000-7000-8000-000000000001"
NOOP_SH = "#!/bin/sh\nexit 0\n"
_EMPTY_MAP: Mapping[str, str] = {}

_FAKE_MEMRUN_BODY = """#!/usr/bin/env python3
import argparse, json, os, signal, subprocess, sys

DEFAULT_PEAK = {default_peak!r}
mem_args = sys.argv[1 : sys.argv.index("--")] if "--" in sys.argv else sys.argv[1:]

p = argparse.ArgumentParser()
p.add_argument("--mem", required=True)
p.add_argument("--quiet", action="store_true")
p.add_argument("--stats-file")
p.add_argument("--pass-fd", type=int, action="append", default=[])
p.add_argument("rest", nargs=argparse.REMAINDER)
args = p.parse_args()
cmd = args.rest[1:] if args.rest[:1] == ["--"] else args.rest

if log_path := os.environ.get("FAKE_MEMRUN_LOG"):
    with open(log_path, "w", encoding="utf-8") as fh:
        json.dump(
            {{
                "mem": args.mem,
                "quiet": args.quiet,
                "pass_fd": args.pass_fd,
                "cmd": cmd,
                "mem_args": mem_args,
                "inner_cmd0": os.path.basename(cmd[0]) if cmd else "",
                "inner_has_args_fd": "--args" in cmd,
                "memrun_dbus": os.environ.get("DBUS_SESSION_BUS_ADDRESS"),
            }},
            fh,
        )

if infra := os.environ.get("FAKE_MEMRUN_INFRA_EXIT"):
    print(os.environ.get("FAKE_MEMRUN_STDERR", "infra failure"), file=sys.stderr)
    sys.exit(int(infra))


def _write_stats(oom):
    raw_peak = os.environ.get("FAKE_MEMRUN_PEAK_BYTES")
    peak = DEFAULT_PEAK if raw_peak is None else (None if raw_peak in ("", "null") else int(raw_peak))
    with open(args.stats_file, "w", encoding="utf-8") as fh:
        json.dump({{"peak_bytes": peak, "oom_killed": oom}}, fh)


class _Term(BaseException):
    pass


def _on_term(_signum, _frame):
    raise _Term()


signal.signal(signal.SIGTERM, _on_term)
child = subprocess.Popen(cmd, pass_fds=tuple(args.pass_fd))
try:
    rc = child.wait()
except _Term:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child.terminate()
    try:
        child.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
    if args.stats_file and os.environ.get("FAKE_MEMRUN_WRITE_ON_TERM"):
        _write_stats(False)
    sys.exit(143)
oom = os.environ.get("FAKE_MEMRUN_OOM") == "1"
if args.stats_file and os.environ.get("FAKE_MEMRUN_SKIP_STATS") != "1":
    _write_stats(oom)
sys.exit(99 if oom else rc)
"""

_FAKE_CLI_BODY = """{shebang}
import json, os, stat, sys
from pathlib import Path

CFG = {cfg!r}
runner = os.path.basename(sys.argv[0])
prompt = sys.stdin.read()
args = sys.argv[1:]

def _opt(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


if CFG["touch"]:
    Path(CFG["touch"]).write_text("ran", encoding="utf-8")

quota_acct = CFG["quota_account"]
if quota_acct and "QUOTA" in prompt and os.environ.get("MOCK_ACCOUNT") == quota_acct:
    sys.stderr.write(f"quota exceeded on {{quota_acct}}\\n")
    sys.exit(1)

sp_path = _opt("--system-prompt-file")
if CFG["fail_prompt"] is not None and prompt == CFG["fail_prompt"]:
    print(sp_path or "", file=sys.stderr)
    sys.exit(2)

if runner == "claude":
    sid = _opt("--resume", CFG["claude_sid"])
    if CFG["missing_sid"] and sid == CFG["missing_sid"]:
        print(f"No conversation found with session ID: {{sid}}", file=sys.stderr)
        sys.exit(1)
elif runner == "codex":
    sid = _opt("resume", CFG["codex_tid"])
else:
    sid = _opt("--conversation", CFG["agy_cid"])

if CFG["reply"] is not None:
    payload = CFG["reply"]
else:
    info = {{"argv": args, "cwd": os.getcwd(), "prompt": prompt}}
    for field, key in CFG["env_fields"].items():
        info[field] = os.environ.get(key)
    if (cfg_path := _opt("--mcp-config")) is not None:
        info["cfg_path"] = cfg_path
        info["cfg"] = json.loads(Path(cfg_path).read_text("utf-8"))
    if sp_path is not None:
        info["sp_path"] = sp_path
        info["sp_text"] = Path(sp_path).read_text("utf-8")
        info["sp_mode"] = stat.S_IMODE(os.stat(sp_path).st_mode)
        info["dir_mode"] = stat.S_IMODE(os.stat(os.path.dirname(sp_path)).st_mode)
    payload = json.dumps(info)

if runner == "claude":
    res = {{
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": payload,
        "session_id": sid,
        "num_turns": 1,
    }}
    if CFG["usage"] is not None:
        res["usage"] = CFG["usage"]
    print(json.dumps(res))
elif runner == "codex":
    print(json.dumps({{"type": "thread.started", "thread_id": sid}}))
    print(json.dumps({{"type": "item.completed", "item": {{"type": "agent_message", "text": payload}}}}))
    print(json.dumps({{"type": "turn.completed", "usage": CFG["usage"] or {{"input_tokens": 1, "output_tokens": 1}}}}))
else:
    inner = {{"conversation_id": sid, "status": "SUCCESS", "response": payload}}
    if _opt("--output-format") == "json":
        print(json.dumps(inner))
    else:
        print(json.dumps({{"event": "result", "result": inner}}))
"""


def write_exe(path: Path, body: str = NOOP_SH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def write_fake_memrun(path: Path, *, default_peak_bytes: int | None = None) -> Path:
    return write_exe(path, _FAKE_MEMRUN_BODY.format(default_peak=default_peak_bytes))


def write_fake_cli(
    path: Path,
    *,
    reply: str | None = None,
    env_fields: Mapping[str, str] = _EMPTY_MAP,
    claude_sid: str = "claude-s1",
    codex_tid: str = CODEX_TID,
    agy_cid: str = "agy-c1",
    usage: Mapping[str, int] | None = None,
    touch: Path | None = None,
    shebang: str = "#!/usr/bin/env python3",
    missing_sid: str | None = None,
    quota_account: str | None = None,
    fail_prompt: str | None = None,
) -> Path:
    cfg: dict[str, Any] = {
        "reply": reply,
        "env_fields": dict(env_fields),
        "claude_sid": claude_sid,
        "codex_tid": codex_tid,
        "agy_cid": agy_cid,
        "usage": None if usage is None else dict(usage),
        "touch": None if touch is None else str(touch),
        "missing_sid": missing_sid,
        "quota_account": quota_account,
        "fail_prompt": fail_prompt,
    }
    return write_exe(path, _FAKE_CLI_BODY.format(shebang=shebang, cfg=cfg))


@pytest.fixture(name="write_exe")
def _write_exe_fixture() -> Callable[..., Path]:
    return write_exe


@pytest.fixture(name="fake_cli")
def _fake_cli_fixture() -> Callable[..., Path]:
    return write_fake_cli


@pytest.fixture(name="fake_memrun")
def _fake_memrun_fixture() -> Callable[..., Path]:
    return write_fake_memrun


@pytest.fixture(name="install_fake_memrun")
def _install_fake_memrun_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., Path]:
    def _install(*, default_peak_bytes: int | None = None) -> Path:
        script = write_fake_memrun(
            tmp_path / "memrun", default_peak_bytes=default_peak_bytes
        )
        monkeypatch.setattr(_proc, "_find_memrun", lambda: str(script))
        return script

    return _install
