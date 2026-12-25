"""Shared CLI runtime wiring: T3 stack lifecycle, autotitle startup, and signals."""

from __future__ import annotations

import contextlib
import logging
import signal
import threading
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any

from agentkit.chat._core import Core
from agentkit.chat._external import ExternalBackend
from agentkit.chat._router import Router
from agentkit.chat._types import Adapter

if TYPE_CHECKING:
    from agentkit.chat.autotitle import AutoTitleWatcher

__all__ = [
    "T3Stack",
    "install_signals",
    "open_t3_stack",
    "start_autotitle",
    "start_logging",
]


@dataclass(frozen=True, slots=True)
class T3Stack:
    """Running `Core`, `Router`, `T3Bridge`, and `T3FailureWatcher` handles."""

    core: Core
    router: Router
    bridge: Any
    watcher: Any


@contextlib.contextmanager
def open_t3_stack(
    *,
    data_dir: str | Path,
    adapter: Adapter,
    runtime: Any,
    socket_path: str | Path,
    system_prompt: str,
    max_open_threads: int | None = None,
    externals: Sequence[ExternalBackend] = (),
    resolve_open_project: Callable[[str | None], str] | None = None,
    validate_bind_session: Callable[[str], None] | None = None,
    core_factory: Callable[..., AbstractContextManager[Any]] = Core,
    router_factory: Callable[..., AbstractContextManager[Any]] = Router,
    bridge_factory: Callable[..., AbstractContextManager[Any]] | None = None,
    watcher_factory: Callable[..., AbstractContextManager[Any]] | None = None,
) -> Generator[T3Stack]:
    """Open `Core -> Router -> T3Bridge -> T3FailureWatcher` and unwind in reverse.

    Shutdown order is strictly `watcher -> bridge -> router -> core`, including
    on partial initialization failures. Optional `agentkit.chat.t3code` imports stay
    lazy until this helper is called.
    """
    if bridge_factory is None or watcher_factory is None:
        from agentkit.chat.t3code import T3Bridge, T3FailureWatcher

        if bridge_factory is None:
            bridge_factory = T3Bridge
        if watcher_factory is None:
            watcher_factory = T3FailureWatcher

    with contextlib.ExitStack() as stack:
        core = stack.enter_context(core_factory(data_dir=data_dir, adapter=adapter))
        router = stack.enter_context(
            router_factory(
                core,
                runtime=runtime,
                data_dir=data_dir,
                system_prompt=system_prompt,
                max_open_threads=max_open_threads,
                externals=externals,
            )
        )
        bridge = stack.enter_context(
            bridge_factory(
                router,
                socket_path=socket_path,
                resolve_open_project=resolve_open_project,
                validate_bind_session=validate_bind_session,
            )
        )
        watcher = stack.enter_context(watcher_factory(router, runtime))
        yield T3Stack(core=core, router=router, bridge=bridge, watcher=watcher)


def start_autotitle(
    stack: contextlib.ExitStack,
    core: Core,
    data_dir: str | Path,
    config: Mapping[str, Any],
    *,
    project_filter: Callable[[str], bool] | None = None,
) -> AutoTitleWatcher:
    """Lazily start an `AutoTitleWatcher` from a parsed `autotitle` config mapping."""
    from agentkit.chat.autotitle import AutoTitleWatcher, CommandTitleGenerator

    options = dict(config)
    options.pop("title_hold", None)
    limit: dict[str, Any] = {}
    if "max_title_chars" in options:
        limit["max_title_chars"] = options.pop("max_title_chars")
    generator = CommandTitleGenerator(
        options.pop("command"),
        timeout=options.pop("timeout", 30.0),
        **limit,
    )
    return stack.enter_context(
        AutoTitleWatcher(
            core,
            data_dir,
            generate=generator,
            project_filter=project_filter,
            **options,
        )
    )


def install_signals(
    stack: contextlib.ExitStack,
    stop: threading.Event,
    *,
    signals: Sequence[int] = (signal.SIGINT, signal.SIGTERM),
) -> None:
    """Register signal handlers that set `stop` and restore previous handlers on exit."""

    def handle(_signum: int, _frame: FrameType | None) -> None:
        stop.set()

    for signum in signals:
        previous = signal.signal(signum, handle)
        stack.callback(signal.signal, signum, previous)


def start_logging() -> None:
    """Write log lines of level INFO and above to stderr."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
