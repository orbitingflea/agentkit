"""Local web frontend adapter: attachment storage, busy state, and SSE fan-out."""

from __future__ import annotations

import collections
import contextlib
import hashlib
import io
import os
import threading
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentkit.chat._attachments import Attachment, FileInput, resolve_attachments
from agentkit.chat._bounded import BoundedDict
from agentkit.chat._validate import is_valid_segment, segment

DEFAULT_MAX_FILE_BYTES = 25 * 1024 * 1024
DEFAULT_QUEUE_SIZE = 64
MAX_NOTICES = 20
MAX_NOTICE_THREADS = 1024
_COPY_CHUNK = 64 * 1024
_MAX_NAME_BYTES = 255

Event = tuple[str, dict[str, Any]]


def is_safe_filename(name: object) -> bool:
    """Return True for a single UTF-8 basename without separators or controls."""
    if not isinstance(name, str) or not is_valid_segment(name):
        return False
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in name):
        return False
    try:
        return len(name.encode("utf-8")) <= _MAX_NAME_BYTES
    except UnicodeEncodeError:
        return False


def stored_name(ext_id: str, idx: int, name: str) -> str:
    """Return the immutable on-disk name of attachment `idx` of message `ext_id`."""
    return f"{ext_id[:12]}-{idx}-{name}"


class Subscriber:
    """Bounded per-connection event queue that closes itself when it overflows."""

    def __init__(self, key: tuple[str, str], max_events: int) -> None:
        self.key = key
        self._max_events = max_events
        self._cond = threading.Condition(threading.Lock())
        self._events: collections.deque[Event] = collections.deque()
        self._closed = False

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    def push(self, event: Event) -> bool:
        """Queue `event`; return False once the subscriber is closed or overflowed."""
        with self._cond:
            if self._closed:
                return False
            if len(self._events) >= self._max_events:
                # A slow reader loses its stream; the client reconnects and refetches.
                self._closed = True
                self._events.clear()
                self._cond.notify_all()
                return False
            self._events.append(event)
            self._cond.notify_all()
            return True

    def get(self, timeout: float) -> Event | None:
        """Return the next event, or None on timeout or once closed."""
        with self._cond:
            if not self._events and not self._closed:
                self._cond.wait(timeout)
            if self._events and not self._closed:
                return self._events.popleft()
            return None

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._events.clear()
            self._cond.notify_all()


class WebAdapter:
    """`Adapter` for a local HTTP/SSE frontend that reads messages back from Core."""

    supports_files = True

    def __init__(
        self,
        data_dir: str | Path,
        *,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
        queue_size: int = DEFAULT_QUEUE_SIZE,
    ) -> None:
        for value, name in (
            (max_file_bytes, "max_file_bytes"),
            (queue_size, "queue_size"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self._root = Path(data_dir)
        self._max_file_bytes = max_file_bytes
        self._queue_size = queue_size
        self._lock = threading.Lock()
        self._busy: set[tuple[str, str]] = set()
        self._subscribers: dict[tuple[str, str], set[Subscriber]] = {}
        self._notices: BoundedDict[
            tuple[str, str], collections.deque[dict[str, Any]]
        ] = BoundedDict(MAX_NOTICE_THREADS)
        self._closed = False

    def attachment_dir(self, project: str, key: str) -> Path:
        """Return `<data_dir>/<project>/attachments/<sha256(key)[:16]>`."""
        segment(project, "project")
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        return self._root / project / "attachments" / digest

    def send(
        self,
        project: str,
        key: str,
        text: str = "",
        *,
        files: Sequence[FileInput] = (),
    ) -> str:
        """Store `files` under `stored_name` names and return a unique `ext_id`."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        ext_id = uuid.uuid4().hex
        with contextlib.ExitStack() as stack:
            attachments = resolve_attachments(files, stack)
            if attachments:
                self._store_files(project, key, ext_id, attachments)
        return ext_id

    def notify(self, project: str, key: str, text: str) -> None:
        """Keep a system notice in memory (last `MAX_NOTICES`) and signal `sync`."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        notice = {
            "id": f"notice-{uuid.uuid4().hex[:12]}",
            "role": "system",
            "text": text,
            "ts": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "reply_to": "",
            "files": [],
        }
        with self._lock:
            queue = self._notices.get((project, key))
            if queue is None:
                queue = collections.deque(maxlen=MAX_NOTICES)
                self._notices[(project, key)] = queue
            queue.append(notice)
        self.on_change(project, key)

    def list_notices(self, project: str, key: str) -> list[dict[str, Any]]:
        """Return copies of the in-memory system notices for `(project, key)`."""
        with self._lock:
            notices = self._notices.peek((project, key), ())
            return [{**n, "files": list(n["files"])} for n in notices]

    def edit(
        self,
        project: str,
        key: str,
        msg_id: str,
        text: str,
        *,
        has_files: bool = False,
    ) -> None:
        """Accept the edit; Core persists it and fires `on_change`."""
        if not isinstance(has_files, bool):
            raise TypeError("has_files must be a bool")

    def delete(self, project: str, key: str, msg_id: str) -> None:
        """Accept the deletion and best-effort unlink attachments stored for `msg_id`."""
        if not isinstance(msg_id, str):
            raise TypeError("msg_id must be a string")
        base = self.attachment_dir(project, key)
        if not msg_id or not is_valid_segment(msg_id):
            return
        prefix = f"{msg_id[:12]}-"
        try:
            entries = list(base.iterdir())
        except OSError:
            return
        for entry in entries:
            if not entry.name.startswith(prefix):
                continue
            rest = entry.name[len(prefix) :]
            idx_part, sep, _ = rest.partition("-")
            if not sep or not idx_part.isdigit():
                continue
            with contextlib.suppress(OSError):
                if not entry.is_symlink() and entry.is_file():
                    entry.unlink()

    def set_busy(self, project: str, key: str, busy: bool) -> None:
        if not isinstance(busy, bool):
            raise TypeError("busy must be a bool")
        with self._lock:
            if busy:
                self._busy.add((project, key))
            else:
                self._busy.discard((project, key))
        self._publish(project, key, ("busy", {"busy": busy}))

    def is_busy(self, project: str, key: str) -> bool:
        with self._lock:
            return (project, key) in self._busy

    def on_change(self, project: str, key: str) -> None:
        self._publish(project, key, ("sync", {"project": project, "key": key}))

    def subscribe(self, project: str, key: str) -> Subscriber:
        """Register an SSE listener for `(project, key)`; closed after `close()`."""
        sub = Subscriber((project, key), self._queue_size)
        with self._lock:
            if self._closed:
                sub.close()
                return sub
            self._subscribers.setdefault(sub.key, set()).add(sub)
        return sub

    def unsubscribe(self, sub: Subscriber) -> None:
        sub.close()
        with self._lock:
            subs = self._subscribers.get(sub.key)
            if subs is not None:
                subs.discard(sub)
                if not subs:
                    del self._subscribers[sub.key]

    def resolve_file(self, project: str, key: str, filename: str) -> Path | None:
        """Return the stored attachment path for a safe `filename`, else None."""
        if not is_safe_filename(filename) or not is_valid_segment(project):
            return None
        base = self.attachment_dir(project, key)
        path = base / filename
        if path.is_symlink() or not path.is_file():
            return None
        if path.resolve().parent != base.resolve():
            return None
        return path

    def close(self) -> None:
        """Close every SSE subscriber so streaming handlers return promptly."""
        with self._lock:
            self._closed = True
            subs = [sub for group in self._subscribers.values() for sub in group]
            self._subscribers.clear()
        for sub in subs:
            sub.close()

    def _publish(self, project: str, key: str, event: Event) -> None:
        with self._lock:
            subs = list(self._subscribers.get((project, key), ()))
        dropped = [sub for sub in subs if not sub.push(event)]
        for sub in dropped:
            self.unsubscribe(sub)

    def _store_files(
        self, project: str, key: str, ext_id: str, attachments: list[Attachment]
    ) -> None:
        names = [
            stored_name(ext_id, i, name) for i, (name, _) in enumerate(attachments)
        ]
        for (name, _), dest_name in zip(attachments, names, strict=True):
            if not is_safe_filename(name) or not is_safe_filename(dest_name):
                raise ValueError(f"Invalid attachment name: {name!r}")
        base = self.attachment_dir(project, key)
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        staged: list[tuple[Path, Path]] = []
        try:
            for (name, fp), dest_name in zip(attachments, names, strict=True):
                tmp = base / f".tmp-{uuid.uuid4().hex}"
                staged.append((tmp, base / dest_name))
                self._copy_capped(fp, tmp, name)
            # Names carry the fresh ext_id and index, so no earlier file is replaced.
            for tmp, dest in staged:
                os.replace(tmp, dest)
        finally:
            for tmp, _ in staged:
                with contextlib.suppress(FileNotFoundError):
                    tmp.unlink()

    def _copy_capped(self, fp: io.BufferedIOBase, dest: Path, name: str) -> None:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(dest, flags, 0o600)
        with os.fdopen(fd, "wb") as out:
            fp.seek(0)
            total = 0
            while chunk := fp.read(_COPY_CHUNK):
                total += len(chunk)
                if total > self._max_file_bytes:
                    raise ValueError(
                        f"Attachment {name!r} exceeds {self._max_file_bytes} bytes"
                    )
                out.write(chunk)
