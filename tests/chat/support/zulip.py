"""Run a `ZulipAdapter` against the fake Zulip server."""

from __future__ import annotations

import threading
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from agentkit.chat import Core, MockRuntime, Router
from agentkit.chat.zulip import ZulipAdapter
from support.chat import chat
from support.zulip_server import FakeZulipServer


@contextmanager
def connected(adapter: ZulipAdapter) -> Generator[None]:
    """Run `adapter` in a thread, from the end of its first sync to the block's end."""
    thread = threading.Thread(target=adapter.run, daemon=True)
    thread.start()
    assert adapter.wait_ready(timeout=5.0)
    try:
        yield
    finally:
        adapter.stop()
        thread.join(timeout=5.0)


@contextmanager
def running(
    tmp_path: Path,
    srv: FakeZulipServer,
    *,
    runtime: MockRuntime | None = None,
    streams: Any = (10,),
    **options: Any,
) -> Generator[tuple[Core, Router, ZulipAdapter, MockRuntime]]:
    """Run a chat on a connected `ZulipAdapter(streams=streams, **options)`."""
    runtime = runtime or MockRuntime()
    adapter = ZulipAdapter(
        credentials=srv.credentials, streams=streams, poll_timeout=2.0, **options
    )
    externals = (adapter.read_backend,) if adapter.read_backend is not None else ()
    with chat(tmp_path, adapter, runtime, externals=externals) as (core, router):
        adapter.bind(router)
        with connected(adapter):
            yield core, router, adapter, runtime
