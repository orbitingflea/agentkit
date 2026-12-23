"""Decisions of the store, made by the separate program in `store-core/`."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Iterable, Sequence

from agentkit.store._types import StoreError

PROGRAM = "agentkit-store-core"


def _line(fields: Sequence[str]) -> str:
    line = "\t".join(fields)
    if line.count("\t") != len(fields) - 1 or "\n" in line:
        raise StoreError("a store value contains a tab or a line break")
    return f"{line}\n"


def ask(lines: Iterable[Sequence[str]]) -> list[str]:
    """Return the fields of the program's answer to one question."""
    program = os.environ.get("AGENTKIT_STORE_CORE_BIN") or shutil.which(PROGRAM)
    if not program:
        raise StoreError(f"{PROGRAM} is not installed")
    question = "".join(map(_line, lines)).encode()
    try:
        proc = subprocess.run(
            [program], input=question, capture_output=True, check=False
        )
    except OSError as exc:
        raise StoreError(f"could not run {PROGRAM}: {exc}") from exc
    if proc.returncode != 0:
        detail = proc.stderr.decode(errors="replace").strip()
        raise StoreError(f"{PROGRAM} failed with {proc.returncode}: {detail}")
    return proc.stdout.decode().removesuffix("\n").split("\t")
