"""In-memory mock Adapter and Runtime for v0 tests and local prototyping."""

from __future__ import annotations

import threading
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import BinaryIO

from agentkit.chat._types import Channel

TurnCallback = Callable[[str, str, Mapping[str, str]], None]


@dataclass(slots=True)
class RecordedMessage:
    """Message captured by MockAdapter."""

    msg_id: str
    project: str
    key: str
    text: str


class MockAdapter:
    """Thread-safe in-memory Adapter recording sends, edits, and deletes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self.messages: list[RecordedMessage] = []
        self.edits: list[RecordedMessage] = []
        self.deletes: list[RecordedMessage] = []

    def send(self, project: str, key: str, text: str) -> str:
        with self._lock:
            self._seq += 1
            msg_id = f"m-{self._seq}"
            self.messages.append(
                RecordedMessage(msg_id=msg_id, project=project, key=key, text=text)
            )
            return msg_id

    def edit(self, project: str, key: str, msg_id: str, text: str) -> None:
        with self._lock:
            for item in self.messages:
                if item.msg_id == msg_id and item.project == project:
                    item.key = key
                    item.text = text
                    self.edits.append(
                        RecordedMessage(
                            msg_id=msg_id, project=project, key=key, text=text
                        )
                    )
                    return
            raise KeyError(f"Unknown message {msg_id!r} in project {project!r}")

    def delete(self, project: str, key: str, msg_id: str) -> None:
        with self._lock:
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
                    return
            raise KeyError(f"Unknown message {msg_id!r} in project {project!r}")


class MockRuntime:
    """Scripted Runtime tracking started sessions and recorded prompts."""

    def __init__(self, on_turn: TurnCallback | None = None) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._on_turn = on_turn
        self.started: list[tuple[str, str]] = []
        self.calls: list[tuple[str, str, dict[str, str]]] = []

    def start(self, system_prompt: str) -> str:
        with self._lock:
            self._seq += 1
            session_id = f"sess-{self._seq}"
            self.started.append((session_id, system_prompt))
            return session_id

    def turn(
        self,
        session_id: str,
        input_text: str,
        env: Mapping[str, str],
    ) -> None:
        env_copy = dict(env)
        with self._lock:
            self.calls.append((session_id, input_text, env_copy))
        if self._on_turn is not None:
            self._on_turn(session_id, input_text, env_copy)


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
        on_delete: Callable[[str, str, str], None] | None = None,
        on_notify: Callable[[str, str, str], None] | None = None,
        on_set_busy: Callable[[str, str, bool], None] | None = None,
        on_set_status: Callable[[str, str, str | None], None] | None = None,
        on_change_hook: Callable[[str, str], None] | None = None,
        on_title_changed: Callable[[str, str], None] | None = None,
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
        self.on_delete = on_delete
        self.on_notify = on_notify
        self.on_set_busy = on_set_busy
        self.on_set_status = on_set_status
        self.on_change_hook = on_change_hook
        self.on_title_changed = on_title_changed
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
        if not isinstance(has_files, bool):
            raise TypeError("has_files must be a bool")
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
        if self.on_delete is not None:
            self.on_delete(project, key, msg_id)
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
        if self.on_title_changed is not None:
            self.on_title_changed(project, key)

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

    def wait_messages(
        self, count: int, *, timeout: float = 5.0
    ) -> list[RecordedMessage]:
        with self._cond:
            if not self._cond.wait_for(
                lambda: len(self.messages) >= count, timeout=timeout
            ):
                raise TimeoutError(
                    f"Timed out waiting for {count} messages (got {len(self.messages)})"
                )
            return list(self.messages)

    def wait_notices(
        self, count: int, *, timeout: float = 5.0
    ) -> list[tuple[str, str, str]]:
        with self._cond:
            if not self._cond.wait_for(
                lambda: len(self.notices) >= count, timeout=timeout
            ):
                raise TimeoutError(
                    f"Timed out waiting for {count} notices (got {len(self.notices)})"
                )
            return list(self.notices)

    def wait_busy(
        self, count: int, *, timeout: float = 5.0
    ) -> list[tuple[str, str, bool]]:
        with self._cond:
            if not self._cond.wait_for(
                lambda: len(self.busy) >= count, timeout=timeout
            ):
                raise TimeoutError(
                    f"Timed out waiting for {count} busy events (got {len(self.busy)})"
                )
            return list(self.busy)
