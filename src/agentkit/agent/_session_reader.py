"""Pages of session content from the native session reader."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Generator, Iterable, Mapping
from contextlib import closing, suppress
from itertools import chain
from pathlib import Path
from typing import IO, Any

from agentkit.agent._errors import (
    SessionViewError,
    _MissingFileError,
    _T3UnavailableError,
)
from agentkit.agent._proc import open_program
from agentkit.agent._view_types import SessionEvent

PROGRAM = "agentkit-session-reader"
_ERRORS = {"missing": _MissingFileError, "unavailable": _T3UnavailableError}


def t3_server_dir(base_dir: str | None) -> str:
    """Return the absolute data directory of the local T3 server."""
    if base_dir is None:
        return str(Path.home() / ".t3")
    return os.path.normpath(os.path.abspath(os.path.expanduser(base_dir)))


def read_pages(
    request: Mapping[str, Any], body: Iterable[bytes] = ()
) -> Generator[Any]:
    """Yield the pages for one request, each read only when the caller asks for it."""
    program = os.environ.get("AGENTKIT_SESSION_READER_BIN") or shutil.which(PROGRAM)
    if not program:
        raise SessionViewError(f"{PROGRAM} is not installed")
    try:
        with open_program(program) as (requests, answers):
            _send(requests, chain([json.dumps(request).encode() + b"\n"], body))
            while (answer := _read_answer(answers)) is not None:
                yield answer["page"]
                _send(requests, [b"\n"])
    except OSError as exc:
        raise SessionViewError(f"could not run {PROGRAM}: {exc}") from exc


def read_answer(request: Mapping[str, Any], body: Iterable[bytes] = ()) -> Any:
    """Return the one page that answers a request."""
    with closing(read_pages(request, body)) as pages:
        return next(pages)


def decode_event(fields: Mapping[str, Any]) -> SessionEvent:
    """Return one event with the work that the reader estimated for it."""
    known = dict(fields)
    work = known.pop("work_tokens")
    event = SessionEvent(**known)
    object.__setattr__(event, "work_tokens", work)
    return event


def decode_events(answer: Mapping[str, Any]) -> tuple[SessionEvent, ...]:
    """Return the events of one answer."""
    return tuple(map(decode_event, answer["events"]))


def _send(stream: IO[bytes], parts: Iterable[bytes]) -> None:
    with suppress(BrokenPipeError):
        for part in parts:
            stream.write(part)
        stream.flush()


def _read_integer(digits: str) -> int | str:
    """Return the digits themselves when Python refuses to convert so many."""
    try:
        return int(digits)
    except ValueError:
        return digits


def _read_answer(stream: IO[bytes]) -> Mapping[str, Any] | None:
    line = stream.readline().decode()
    if not line.endswith("\n"):
        raise SessionViewError(f"{PROGRAM} stopped before the end")
    answer = json.loads(line, parse_int=_read_integer)
    if answer is None or "error" not in answer:
        return answer
    error = answer["error"]
    raise _ERRORS.get(error["type"], SessionViewError)(error["message"])
