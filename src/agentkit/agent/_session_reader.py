"""Pages of session content from the native session reader."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Generator, Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

from agentkit.agent._errors import SessionViewError, _T3UnavailableError
from agentkit.agent._proc import ManagedProcess, spawn_process
from agentkit.agent._view_types import SessionEvent

PROGRAM = "agentkit-session-reader"


def t3_server_dir(base_dir: str | None) -> str:
    """Return the absolute data directory of the local T3 server."""
    if base_dir is None:
        return str(Path.home() / ".t3")
    return os.path.normpath(os.path.abspath(os.path.expanduser(base_dir)))


def read_pages(request: Mapping[str, Any]) -> Generator[Mapping[str, Any]]:
    """Yield the pages for one request, each read only when the caller asks for it."""
    program = os.environ.get("AGENTKIT_SESSION_READER_BIN") or shutil.which(PROGRAM)
    if not program:
        raise SessionViewError(f"{PROGRAM} is not installed")
    try:
        process = spawn_process([program], env=os.environ, pipe_stdout=True)
    except OSError as exc:
        raise SessionViewError(f"could not start {PROGRAM}: {exc}") from exc
    try:
        process.write_stdin(json.dumps(request).encode() + b"\n")
        while (answer := _read_answer(process)) is not None:
            yield answer["page"]
            process.write_stdin(b"\n")
    finally:
        process.stop()


def read_answer(request: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the one page that answers a request."""
    with closing(read_pages(request)) as pages:
        return next(pages)


def decode_events(answer: Mapping[str, Any]) -> tuple[SessionEvent, ...]:
    """Return the events of one answer."""
    return tuple(SessionEvent(**event) for event in answer["events"])


def _read_answer(process: ManagedProcess) -> Mapping[str, Any] | None:
    line = process.read_line()
    if not line.endswith(b"\n"):
        raise SessionViewError(f"{PROGRAM} stopped before the end")
    answer = json.loads(line)
    if answer is None or "error" not in answer:
        return answer
    error = answer["error"]
    if error["type"] == "unavailable":
        raise _T3UnavailableError(error["message"])
    raise SessionViewError(error["message"])
