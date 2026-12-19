"""Subprocess CLI runners for `agentkit-chat` and `agentkit-chat-t3` tests."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from agentkit.chat._types import ENV_SOCKET, ENV_TOKEN
from agentkit.chat.t3code import ENV_T3_SOCKET, ENV_T3_THREAD_ID

SRC_DIR = str(Path(__file__).resolve().parents[2] / "src")
_T3_CLI = (
    "import sys; from agentkit.chat.t3code import cli_entrypoint; sys.exit(cli_entrypoint())"
)


def run_cli(
    args: list[str],
    env_extra: Mapping[str, str],
    stdin_text: str | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run `python -m agentkit-chat` with isolated IPC env vars."""
    env = dict(os.environ)
    env.pop(ENV_SOCKET, None)
    env.pop(ENV_TOKEN, None)
    env["PYTHONPATH"] = SRC_DIR
    env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "agentkit-chat", *args],
        input=stdin_text,
        text=True,
        capture_output=True,
        env=env,
        check=False,
        cwd=cwd,
    )


def run_t3_cli(
    args: list[str],
    *,
    thread_id: str | None,
    env_extra: Mapping[str, str] | None = None,
    stdin_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run `agentkit.chat.t3code.cli_entrypoint` with isolated T3 env vars."""
    env = dict(os.environ)
    for name in (ENV_SOCKET, ENV_TOKEN, ENV_T3_SOCKET, ENV_T3_THREAD_ID):
        env.pop(name, None)
    env["PYTHONPATH"] = SRC_DIR
    if thread_id is not None:
        env[ENV_T3_THREAD_ID] = thread_id
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, "-c", _T3_CLI, *args],
        input=stdin_text,
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )
