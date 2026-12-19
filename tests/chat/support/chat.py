"""Shared Core + Router context helper and message-ID matchers."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from agentkit.chat import Adapter, Core, Router, Runtime

MSG_ID_RE = re.compile(r"^m-(\d+)-[0-9a-f]{6}$")
_BRACKET_ID_RE = re.compile(r"\[(m-\d+(?:-[0-9a-f]{6})?)(?:\s|\])")


def is_msg_id(value: str, seq: int | None = None) -> bool:
    """Return whether `value` is an unguessable `m-<seq>-<6hex>` ID (optionally at `seq`)."""
    match = MSG_ID_RE.match(value)
    return match is not None and (seq is None or int(match.group(1)) == seq)


def last_prompt_id(prompt: str) -> str:
    """Return the last `[msg_id]` tag appearing in a wake prompt."""
    matches = _BRACKET_ID_RE.findall(prompt)
    assert matches, f"No message ID found in prompt: {prompt!r}"
    return matches[-1]


def wait_until(
    predicate: Callable[[], bool],
    *,
    timeout: float = 5.0,
    interval: float = 0.01,
) -> None:
    """Poll `predicate` until it returns truthy or `timeout` seconds elapse."""
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(interval)


@contextmanager
def chat(
    data_dir: str | Path, adapter: Adapter, runtime: Runtime, **router_kw: Any
) -> Generator[tuple[Core, Router]]:
    """Yield `(core, router)` and close the router before the core."""
    with (
        Core(data_dir=data_dir, adapter=adapter) as core,
        Router(core, runtime=runtime, data_dir=data_dir, **router_kw) as router,
    ):
        yield core, router
