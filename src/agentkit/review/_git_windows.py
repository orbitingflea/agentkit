"""Git wrapper for Windows: agentkit's own launcher under the name ``git.exe``.

A program that starts ``git`` finds only an ``.exe``, and script wrappers change
arguments. A pip or uv launcher starts agentkit under any file name, so a copy of it
named ``git.exe`` hands its arguments to ``run_as_git`` unchanged.
"""

from __future__ import annotations

import json
import shutil
import signal
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from agentkit.agent import find_program
from agentkit.review import InputError
from agentkit.review._git import GIT_WRAPPER_NOTE, git_program


def write_git_wrapper(folder: Path, *, host_config: Path | None = None) -> Path:
    """Write ``git.exe`` and its note to ``folder`` and return the program path."""
    launcher = find_program("agentkit")
    if launcher is None:
        raise InputError("agentkit.exe not found on PATH")
    host = None if host_config is None else str(host_config.expanduser().resolve())
    wrapper = folder / "git.exe"
    if wrapper.exists() and not (folder / GIT_WRAPPER_NOTE).exists():
        raise InputError(f"{folder} already holds another git.exe; use an empty folder")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        note = json.dumps({"host": host})
        (folder / GIT_WRAPPER_NOTE).write_text(note, encoding="utf-8")
        shutil.copyfile(launcher, wrapper)
    except OSError as exc:
        raise InputError(f"cannot write the git wrapper: {exc}") from exc
    return wrapper


def run_as_git(args: Sequence[str], folder: Path) -> int:
    """Act as the wrapper in ``folder``: gate ``git push``, pass on everything else."""
    try:
        real_git = git_program(wrapper=folder)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 127
    # The gate is slow to import, so load it only for a command that can be a push.
    if "push" in args and _is_push(args):
        from agentkit.review._cli import entrypoint

        try:
            note = (folder / GIT_WRAPPER_NOTE).read_text(encoding="utf-8")
            host = json.loads(note)["host"]
        except (OSError, ValueError, KeyError) as exc:
            print(f"error: git push blocked: bad wrapper note: {exc}", file=sys.stderr)
            return 1
        host_args = [] if host is None else ["--host", host]
        gate = ["git-push-gate", *host_args, "--real-git", real_git, "--exec", "--"]
        return entrypoint([*gate, *args])
    # Ctrl+C reaches git too, which decides itself how to end.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    return subprocess.call([real_git, *args])


def _is_push(args: Sequence[str]) -> bool:
    from agentkit.review._egress.git_push_args import parse_git_push_args

    try:
        parse_git_push_args(args)
    except InputError:
        return False
    return True
