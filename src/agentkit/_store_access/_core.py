"""Decisions of the store, made by the separate program in `store-core/`."""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Iterable, Sequence
from typing import IO
from urllib.parse import quote, unquote

from agentkit._store_access._types import StoreError

PROGRAM = "agentkit-store-core"
_SAFE_WIRE_RE = re.compile(r"^[A-Za-z0-9_./:~-]*\Z")


def _program() -> str:
    program = os.environ.get("AGENTKIT_STORE_CORE_BIN") or shutil.which(PROGRAM)
    if not program:
        raise StoreError(f"{PROGRAM} is not installed")
    return program


def _line(fields: Sequence[str]) -> bytes:
    is_safe = _SAFE_WIRE_RE.match
    return (
        "\t".join(
            [field if is_safe(field) else quote(field, safe="/:") for field in fields]
        )
        + "\n"
    ).encode()


def _fields(line: bytes) -> list[str]:
    return [unquote(field) for field in line.decode().removesuffix("\n").split("\t")]


def _failure(returncode: int, stderr: bytes) -> StoreError:
    detail = stderr.decode(errors="replace").strip()
    return StoreError(f"{PROGRAM} failed with {returncode}: {detail}")


def unknown_answer(answer: Sequence[str]) -> StoreError:
    """Return the error for an answer that does not fit the question."""
    return StoreError(f"unknown answer from the store program: {answer}")


def ask(lines: Iterable[Sequence[str]]) -> list[str]:
    """Return the fields of the program's answer to one question."""
    question = b"".join(map(_line, lines))
    try:
        proc = subprocess.run(
            [_program()], input=question, capture_output=True, check=False
        )
    except OSError as exc:
        raise StoreError(f"could not run {PROGRAM}: {exc}") from exc
    if proc.returncode != 0:
        raise _failure(proc.returncode, proc.stderr)
    return _fields(proc.stdout)


def follow(
    start: Sequence[str], act: Callable[[list[str]], Sequence[str] | None]
) -> None:
    """Do what the program asks for and report it, until `act` returns no report."""
    try:
        proc = subprocess.Popen(
            [_program()],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError as exc:
        raise StoreError(f"could not run {PROGRAM}: {exc}") from exc
    with proc:
        assert proc.stdin and proc.stdout and proc.stderr
        report: Sequence[str] | None = start
        while report is not None:
            directive = _turn(proc.stdin, proc.stdout, report)
            if directive is None:
                stderr = proc.stderr.read()
                raise _failure(proc.wait(), stderr)
            report = act(directive)


def _turn(
    stdin: IO[bytes], stdout: IO[bytes], report: Sequence[str]
) -> list[str] | None:
    try:
        stdin.write(_line(report))
        stdin.flush()
    except BrokenPipeError:
        with contextlib.suppress(OSError):
            stdin.close()
        return None
    line = stdout.readline()
    return _fields(line) if line else None
