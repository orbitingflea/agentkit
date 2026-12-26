"""Shared Core + Router context helper and message-ID matchers."""

from __future__ import annotations

import re
import socket
import threading
import time
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO, TypeVar

from agentkit.chat import Adapter, Channel, Core, MockRuntime, Router, Runtime, Thread
from agentkit.chat._attachments import Attachment
from agentkit.chat._rpc import send_command
from agentkit.chat._store import ThreadStore
from agentkit.chat._types import ENV_SOCKET, ENV_TOKEN, Subscription
from agentkit.chat.testing import RecordedMessage, TurnCallback

_T = TypeVar("_T")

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


def thread_for(root: Path, key: str, project: str = "proj") -> Thread:
    thread = ThreadStore(root).find_by_key(project, key)
    assert thread is not None
    return thread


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


class RecordingAdapter:
    """Full-capability in-memory Adapter recording every optional Core hook."""

    def __init__(
        self,
        *,
        supports_reply: bool = True,
        supports_files: bool = True,
        channels: Sequence[Channel] = (),
        hidden_projects: Collection[str] = (),
        fail_after: int | None = None,
        next_thread_key: str | None = None,
        on_send: Callable[[str, str, str], None] | None = None,
        on_edit: Callable[[str, str, str, str], str | None] | None = None,
        on_notify: Callable[[str, str, str], None] | None = None,
        on_set_busy: Callable[[str, str, bool], None] | None = None,
        on_set_status: Callable[[str, str, str | None], None] | None = None,
        on_change_hook: Callable[[str, str], None] | None = None,
        on_create_thread: Callable[[str, str, str], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._seq = 0
        self._thread_seq = 0
        self.messages: list[RecordedMessage] = []
        self.edits: list[RecordedMessage] = []
        self.edit_has_files: list[bool] = []
        self.deletes: list[RecordedMessage] = []
        self.supports_reply = supports_reply
        self.supports_files = supports_files
        self.channels: list[Channel] = list(channels)
        self.hidden_projects: set[str] = set(hidden_projects)
        self.fail_after = fail_after
        self.next_thread_key = next_thread_key
        self.on_send = on_send
        self.on_edit = on_edit
        self.on_notify = on_notify
        self.on_set_busy = on_set_busy
        self.on_set_status = on_set_status
        self.on_change_hook = on_change_hook
        self.on_create_thread = on_create_thread
        self.reply_tos: list[str | None] = []
        self.files: list[tuple[tuple[str, bytes], ...]] = []
        self.notices: list[tuple[str, str, str]] = []
        self.busy: list[tuple[str, str, bool]] = []
        self.statuses: list[tuple[str, str, str | None]] = []
        self.live_statuses: dict[tuple[str, str], str | None] = {}
        self.changes: list[tuple[str, str]] = []
        self.title_changes: list[tuple[str, str]] = []
        self.opened: list[tuple[str, str, str]] = []
        self.create_log: list[str] = []

    def send(
        self,
        project: str,
        key: str,
        text: str = "",
        *,
        reply_to: str | None = None,
        files: Sequence[tuple[str, BinaryIO]] = (),
    ) -> str:
        if self.on_send is not None:
            self.on_send(project, key, text)
        attached = tuple((name, fp.read()) for name, fp in files)
        with self._cond:
            if self.fail_after is not None and self._seq >= self.fail_after:
                raise RuntimeError("send failed")
            self._seq += 1
            msg_id = f"m-{self._seq}"
            self.messages.append(
                RecordedMessage(msg_id=msg_id, project=project, key=key, text=text)
            )
            self.reply_tos.append(reply_to)
            self.files.append(attached)
            self._cond.notify_all()
            return msg_id

    def edit(
        self,
        project: str,
        key: str,
        msg_id: str,
        text: str,
        *,
        has_files: bool = False,
    ) -> str | None:
        rewritten = (
            self.on_edit(project, key, msg_id, text)
            if self.on_edit is not None
            else None
        )
        with self._cond:
            for item in self.messages:
                if item.msg_id == msg_id and item.project == project:
                    final_id = rewritten if rewritten is not None else msg_id
                    item.msg_id = final_id
                    item.key = key
                    item.text = text
                    self.edits.append(
                        RecordedMessage(
                            msg_id=final_id, project=project, key=key, text=text
                        )
                    )
                    self.edit_has_files.append(has_files)
                    self._cond.notify_all()
                    return rewritten
            raise KeyError(f"Unknown message {msg_id!r} in project {project!r}")

    def delete(self, project: str, key: str, msg_id: str) -> None:
        with self._cond:
            for idx, item in enumerate(self.messages):
                if item.msg_id == msg_id and item.project == project:
                    removed = self.messages.pop(idx)
                    self.deletes.append(
                        RecordedMessage(
                            msg_id=removed.msg_id,
                            project=removed.project,
                            key=key,
                            text=removed.text,
                        )
                    )
                    self._cond.notify_all()
                    return
            raise KeyError(f"Unknown message {msg_id!r} in project {project!r}")

    def notify(self, project: str, key: str, text: str) -> None:
        if self.on_notify is not None:
            self.on_notify(project, key, text)
        with self._cond:
            self.notices.append((project, key, text))
            self._cond.notify_all()

    def set_busy(self, project: str, key: str, busy: bool) -> None:
        with self._cond:
            self.busy.append((project, key, busy))
            self._cond.notify_all()
        if self.on_set_busy is not None:
            self.on_set_busy(project, key, busy)

    def set_status(self, project: str, key: str, status: str | None) -> None:
        with self._cond:
            self.statuses.append((project, key, status))
            self.live_statuses[(project, key)] = status
            self._cond.notify_all()
        if self.on_set_status is not None:
            self.on_set_status(project, key, status)

    def on_change(self, project: str, key: str) -> None:
        with self._cond:
            self.changes.append((project, key))
            self._cond.notify_all()
        if self.on_change_hook is not None:
            self.on_change_hook(project, key)

    def title_changed(self, project: str, key: str) -> None:
        with self._cond:
            self.title_changes.append((project, key))
            self._cond.notify_all()

    def list_channels(self) -> list[Channel]:
        with self._lock:
            return list(self.channels)

    def owns_project(self, project: str) -> bool:
        with self._lock:
            return project not in self.hidden_projects

    @contextmanager
    def create_thread(self, project: str, title: str) -> Generator[str]:
        with self._cond:
            self._thread_seq += 1
            key = self.next_thread_key or f"t-{self._thread_seq}"
            self.opened.append((project, title, key))
            self.create_log.append(f"enter {title}")
            self._cond.notify_all()
        try:
            if self.on_create_thread is not None:
                self.on_create_thread(project, title, key)
            yield key
        finally:
            with self._cond:
                self.create_log.append("exit")
                self._cond.notify_all()

    def _wait_for(
        self, items: list[_T], count: int, what: str, timeout: float
    ) -> list[_T]:
        with self._cond:
            if not self._cond.wait_for(lambda: len(items) >= count, timeout):
                raise TimeoutError(
                    f"Timed out waiting for {count} {what} (got {len(items)})"
                )
            return list(items)

    def wait_notices(
        self, count: int, *, timeout: float = 5.0
    ) -> list[tuple[str, str, str]]:
        return self._wait_for(self.notices, count, "notices", timeout)

    def wait_busy(
        self, count: int, *, timeout: float = 5.0
    ) -> list[tuple[str, str, bool]]:
        return self._wait_for(self.busy, count, "busy events", timeout)
