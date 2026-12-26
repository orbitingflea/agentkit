"""In-memory mock Adapter and Runtime for v0 tests and local prototyping."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass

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
