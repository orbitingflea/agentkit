"""What the chat commands share: options, errors, signals, and the T3 stack."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import logging
import os
import signal
import sys
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any, Protocol

from agentkit.chat._core import Core
from agentkit.chat._external import ExternalBackend
from agentkit.chat._prompts import t3_reply_hint
from agentkit.chat._router import Router
from agentkit.chat._types import Adapter

if TYPE_CHECKING:
    from agentkit.chat.autotitle import AutoTitleWatcher
    from agentkit.chat.t3code import T3Runtime

ENV_T3_TOKEN = "AGENTKIT_CHAT_T3_TOKEN"

__all__ = [
    "ENV_T3_TOKEN",
    "CliError",
    "T3Stack",
    "chat_command",
    "cli_errors",
    "install_signals",
    "open_runtime",
    "open_t3_stack",
    "run_bridge",
    "start_autotitle",
    "start_logging",
]


class BridgeConfig(Protocol):
    """The settings that every bridge command has."""

    @property
    def data_dir(self) -> str: ...
    @property
    def socket_path(self) -> str: ...
    @property
    def t3code(self) -> dict[str, Any]: ...


class BridgeAdapter(Adapter, Protocol):
    """An adapter with its own receive loop."""

    def bind(self, router: Router) -> None: ...
    def run(self) -> None: ...
    def stop(self) -> None: ...


class CliError(Exception):
    """An expected failure. The command prints it and ends with status 2."""


@contextlib.contextmanager
def cli_errors() -> Generator[None]:
    """Raise the failures that a user can cause as `CliError`."""
    try:
        yield
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise CliError(exc) from exc


def chat_command(
    prog: str, description: str, env_config: str
) -> Callable[[Callable[[str], None]], Callable[[Sequence[str] | None], int]]:
    """Make a function of a config path a command that returns its exit status."""

    def wrap(serve: Callable[[str], None]) -> Callable[[Sequence[str] | None], int]:
        def run(argv: Sequence[str] | None = None) -> int:
            parser = argparse.ArgumentParser(prog=prog, description=description)
            parser.add_argument(
                "--config",
                help=f"Path to the JSON config file (defaults to {env_config}).",
            )
            path = parser.parse_args(argv).config or os.environ.get(env_config, "")
            try:
                if not path:
                    raise CliError(f"pass --config or set {env_config}")
                serve(path)
            except CliError as exc:
                print(f"{prog}: {exc}", file=sys.stderr)
                return 2
            return 0

        return run

    return wrap


def open_runtime(
    config: BridgeConfig, prompt: str, *, supports_edit: bool = True
) -> T3Runtime:
    """Make the `T3Runtime` of a bridge from its `t3code` and `socket_path` settings.

    Chat users drive this agent, so tool approval stays on unless configured off.
    """
    if importlib.util.find_spec("websockets") is None:
        raise CliError("requires agentkit[t3code] (websockets>=15)")
    from agentkit.chat.t3code import T3Runtime

    options: dict[str, Any] = {"runtime_mode": "approval-required", **config.t3code}
    return T3Runtime(
        **options,
        token=os.environ.get(ENV_T3_TOKEN, ""),
        system_prompt=prompt,
        reply_hint=t3_reply_hint(config.socket_path, supports_edit=supports_edit),
    )


@dataclass(frozen=True, slots=True)
class T3Stack:
    """Running `Core` and `Router` handles."""

    core: Core
    router: Router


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
    voice_prompt: str = "",
) -> Generator[T3Stack]:
    """Open `Core -> Router -> T3Bridge -> T3FailureWatcher` and unwind in reverse.

    A meeting passes `voice_prompt` to add `T3Voice`, so T3 Code's fast agent takes
    part. Shutdown order is strictly `voice -> watcher -> bridge -> router -> core`,
    including on partial initialization failures. Optional `agentkit.chat.t3code`
    imports stay lazy until this helper is called.
    """
    from agentkit.chat.t3code import T3Bridge, T3FailureWatcher, T3Voice

    with contextlib.ExitStack() as stack:
        core = stack.enter_context(Core(data_dir=data_dir, adapter=adapter))
        router = stack.enter_context(
            Router(
                core,
                runtime=runtime,
                data_dir=data_dir,
                system_prompt=system_prompt,
                max_open_threads=max_open_threads,
                externals=externals,
                recover=False,
            )
        )
        stack.enter_context(
            T3Bridge(
                router,
                socket_path=socket_path,
                resolve_open_project=resolve_open_project,
                validate_bind_session=validate_bind_session,
            )
        )
        stack.enter_context(T3FailureWatcher(router, runtime))
        if voice_prompt:
            stack.enter_context(T3Voice(router, runtime, prompt=voice_prompt))
        router.start_recovery()
        yield T3Stack(core=core, router=router)


def run_bridge(
    config: BridgeConfig,
    adapter: BridgeAdapter,
    runtime: T3Runtime,
    prompt: str,
    *,
    start: Callable[[contextlib.ExitStack, Core], None] = lambda _stack, _core: None,
    handle_signals: bool = False,
    externals: Sequence[ExternalBackend] = (),
    resolve_open_project: Callable[[str | None], str] | None = None,
    voice_prompt: str = "",
) -> None:
    """Run `adapter` on a T3 stack until it stops. `start` adds helpers to the stack.

    With `handle_signals`, SIGINT and SIGTERM stop the adapter. Leave it off for an
    adapter that handles them in its own event loop.
    """
    start_logging()
    with contextlib.ExitStack() as stack:
        if handle_signals:
            install_signals(stack, adapter.stop)
        t3 = stack.enter_context(
            open_t3_stack(
                data_dir=config.data_dir,
                adapter=adapter,
                runtime=runtime,
                socket_path=config.socket_path,
                system_prompt=prompt,
                externals=externals,
                resolve_open_project=resolve_open_project,
                validate_bind_session=runtime.validate_session,
                voice_prompt=voice_prompt,
            )
        )
        adapter.bind(t3.router)
        with cli_errors():
            start(stack, t3.core)
        try:
            with contextlib.suppress(KeyboardInterrupt):
                adapter.run()
        except RuntimeError as exc:
            raise CliError(exc) from exc


def start_autotitle(
    stack: contextlib.ExitStack,
    core: Core,
    config: Mapping[str, Any],
    *,
    project_filter: Callable[[str], bool] | None = None,
) -> AutoTitleWatcher:
    """Lazily start an `AutoTitleWatcher` from a parsed `autotitle` config mapping."""
    from agentkit.chat.autotitle import AutoTitleWatcher, CommandTitleGenerator

    options = dict(config)
    options.pop("title_hold", None)
    generator = CommandTitleGenerator(
        options.pop("command"),
        **{
            key: options.pop(key)
            for key in ("timeout", "max_title_chars")
            if key in options
        },
    )
    return stack.enter_context(
        AutoTitleWatcher(
            core,
            generate=generator,
            project_filter=project_filter,
            **options,
        )
    )


def install_signals(stack: contextlib.ExitStack, stop: Callable[[], object]) -> None:
    """Call `stop` on SIGINT and SIGTERM until `stack` closes."""

    def handle(_signum: int, _frame: FrameType | None) -> None:
        stop()

    for signum in (signal.SIGINT, signal.SIGTERM):
        stack.callback(signal.signal, signum, signal.signal(signum, handle))


def start_logging() -> None:
    """Write log lines of level INFO and above to stderr."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
