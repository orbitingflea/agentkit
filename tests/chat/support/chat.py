"""Shared Core + Router context helper and message-ID matchers."""

from __future__ import annotations

import re
import socket
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from agentkit.chat import Adapter, Core, MockRuntime, Router, Runtime
from agentkit.chat._attachments import Attachment
from agentkit.chat._rpc import send_command
from agentkit.chat._types import ENV_SOCKET, ENV_TOKEN, Subscription
from agentkit.chat.testing import TurnCallback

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


def socket_closed(sock_path: str) -> bool:
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.connect(sock_path)
    except OSError:
        return True
    return False


def thread_id_for(core: Core, key: str, project: str = "p1") -> str:
    thread = core.find_thread_by_key(project, key)
    assert thread is not None
    return thread.id


def subscription_of(router: Router, core: Core, key: str, sid: str) -> Subscription:
    subs = router.subscribers_of(thread_id_for(core, key))
    [found] = [sub for sub in subs if sub.session_id == sid]
    return found


def cursor_of(router: Router, core: Core, key: str, sid: str) -> str | None:
    return subscription_of(router, core, key, sid).cursor_msg_id


def start_thread(
    target: Callable[..., object], *args: object, **kwargs: object
) -> threading.Thread:
    worker = threading.Thread(target=target, args=args, kwargs=kwargs)
    worker.start()
    return worker


def join_thread(worker: threading.Thread, timeout: float = 30.0) -> None:
    worker.join(timeout)
    assert not worker.is_alive()


def send_cli(env: Mapping[str, str], cmd: str, **args: object) -> dict[str, object]:
    return send_command(env[ENV_SOCKET], env[ENV_TOKEN], cmd, dict(args))


def catch(
    errors: list[Any],
    exc_type: type[BaseException],
    fn: Callable[..., object],
    *args: object,
    **kwargs: object,
) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        errors.append(exc)


class PartialAdapter:
    """Adapter that pops planned replies or raises planned errors on send/edit/delete."""

    supports_files = True
    supports_reply = True

    def __init__(self) -> None:
        self.send_plan: list[str | BaseException] = []
        self.edit_plan: list[str | None | BaseException] = []
        self.delete_plan: list[BaseException | None] = []
        self.edit_calls: list[tuple[str, str, bool]] = []
        self.delete_calls: list[str] = []
        self.changes: list[tuple[str, str]] = []

    def send(
        self,
        project: str,
        key: str,
        text: str,
        *,
        reply_to: str | None = None,
        files: Any = (),
    ) -> str:
        _ = (project, key, text, reply_to, files)
        item = self.send_plan.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def edit(
        self,
        project: str,
        key: str,
        msg_id: str,
        text: str,
        *,
        has_files: bool = False,
    ) -> str | None:
        _ = (project, key)
        self.edit_calls.append((msg_id, text, has_files))
        item = self.edit_plan.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def delete(self, project: str, key: str, msg_id: str) -> None:
        _ = (project, key)
        self.delete_calls.append(msg_id)
        item = self.delete_plan.pop(0)
        if isinstance(item, BaseException):
            raise item

    def on_change(self, project: str, key: str) -> None:
        self.changes.append((project, key))


class PausedStart(MockRuntime):
    """Runtime whose `start()` pauses on a gate (optionally only on the first call)."""

    def __init__(
        self,
        entered: threading.Event,
        release: threading.Event,
        *,
        on_turn: TurnCallback | None = None,
        once: bool = False,
        on_release: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(on_turn)
        self._entered = entered
        self._release = release
        self._once = once
        self._on_release = on_release

    def start(self, system_prompt: str) -> str:
        if not self._once or not self._entered.is_set():
            self._entered.set()
            assert self._release.wait(5)
            if self._on_release is not None:
                self._on_release()
        return super().start(system_prompt)


class HearingRuntime(MockRuntime):
    """Mock runtime that reads and records audio attachments."""

    max_file_bytes = 10_000_000

    def __init__(self, on_turn: TurnCallback | None = None) -> None:
        super().__init__(on_turn)
        self.audio: list[tuple[str, bytes]] = []

    def turn(
        self,
        session_id: str,
        input_text: str,
        env: Mapping[str, str],
        files: Sequence[Attachment] = (),
    ) -> None:
        self.audio += [(name, fp.read()) for name, fp in files]
        super().turn(session_id, input_text, env)
