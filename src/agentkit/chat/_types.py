"""Core data types and adapter/runtime protocols."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

ThreadStatus = Literal["open", "done"]
MessageRole = Literal["user", "agent"]

ENV_SOCKET = "AGENTKIT_CHAT_SOCKET"
ENV_TOKEN = "AGENTKIT_CHAT_TOKEN"


class SessionInvalidError(RuntimeError):
    """Raised by Runtime.turn when a session_id cannot be resumed."""


class PostConflict(RuntimeError):
    """Raised by `Core.post` when newer messages arrived after `expected_last_msg_id`.

    `unread` holds those newer messages in order; nothing was sent.
    """

    def __init__(self, unread: Iterable[Message], message: str | None = None) -> None:
        self.unread: tuple[Message, ...] = tuple(unread)
        super().__init__(
            f"{len(self.unread)} newer message(s) arrived; not posted"
            if message is None
            else message
        )


class PartialDelivery(RuntimeError):
    """Raised by Adapter.send/edit/delete when platform state mutated before failure.

    `ext_id` names what remains visible on the platform ("" when nothing).
    """

    def __init__(self, ext_id: str, cause: BaseException) -> None:
        if not isinstance(ext_id, str):
            raise TypeError("ext_id must be a string")
        if not isinstance(cause, BaseException):
            raise TypeError("cause must be a BaseException")
        self.ext_id: str = ext_id
        self.cause: BaseException = cause
        super().__init__(f"Partial delivery (ext_id={ext_id!r}): {cause}")


class DeliveryUnknown(RuntimeError):
    """Raised by Adapter writes when platform outcome is uncertain.

    `visible_ext_id` names possibly-still-live platform IDs in chronological order,
    or None when none are known. Distinct from `PartialDelivery`.
    """

    def __init__(self, cause: BaseException, visible_ext_id: str | None = None) -> None:
        if not isinstance(cause, BaseException):
            raise TypeError("cause must be a BaseException")
        if visible_ext_id is not None and not isinstance(visible_ext_id, str):
            raise TypeError("visible_ext_id must be a string or None")
        self.cause: BaseException = cause
        self.visible_ext_id: str | None = visible_ext_id
        super().__init__(
            f"Delivery outcome unknown (visible_ext_id={visible_ext_id!r}): {cause}"
        )


@dataclass(slots=True)
class Thread:
    """Persistent thread metadata.

    `session_id` is a legacy binding that only seeds router subscriptions; Core
    stores `""` for new threads and never reads it.

    `title_auto` records title ownership: `None` means a fixed title (legacy
    records, opened or adopted threads, or after a manual rename), `0` means a
    bot-owned title before the first auto-title, and `n > 0` means confirmed up
    to reply-block milestone `n`.

    `title_prev` is a deprecated legacy field preserved only so older files can
    migrate into `title_shown`; saves always clear it to `None`.

    `title_shown` is an ordered unique tuple of full untruncated base titles
    that may currently be displayed on the platform due to bot or Core writes.

    `adoption_floor` is the lowest platform snowflake ID eligible for catch-up
    backfill, or `None` when not persisted.

    `follow` controls whether adapters follow non-mention updates in this thread
    (`True` by default; persisted only when `False`).
    """

    id: str
    key: str
    title: str
    session_id: str = ""
    status: ThreadStatus = "open"
    title_auto: int | None = None
    title_prev: str | None = None
    title_shown: tuple[str, ...] = ()
    adoption_floor: int | None = None
    follow: bool = True

    def to_summary(self) -> ThreadSummary:
        return ThreadSummary(key=self.key, title=self.title, status=self.status)


@dataclass(frozen=True, slots=True)
class Channel:
    """A place that holds threads, such as a Discord text channel.

    `id` is the agentkit chat project name; `label` is an optional human-readable name.
    """

    id: str
    label: str = ""


@dataclass(frozen=True, slots=True)
class ThreadSummary:
    """Adapter-facing view of a Thread (never exposes internal id)."""

    key: str
    title: str
    status: ThreadStatus


@dataclass(frozen=True, slots=True)
class Message:
    """Materialized message from a thread's append-only JSONL log."""

    id: str
    role: MessageRole
    text: str
    ts: str
    reply_to: str = ""
    files: tuple[str, ...] = ()
    author_id: str | None = None
    reply_hint: str | None = None
    addressed: bool = True


@dataclass(frozen=True, slots=True)
class LogEntry:
    """One materialized message slot in a thread's log, tombstones included."""

    message: Message
    deleted: bool = False
    ext_id: str = ""


def _check_non_negative_limit(limit: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer")
    return limit


@dataclass(frozen=True, slots=True)
class ThreadLog:
    """Immutable snapshot of a thread's log in write order, deleted entries included."""

    entries: tuple[LogEntry, ...] = ()

    @property
    def live(self) -> list[Message]:
        """Return undeleted messages in chronological write order."""
        return [entry.message for entry in self.entries if not entry.deleted]

    @property
    def ids(self) -> tuple[str, ...]:
        """Return every message ID ever written, including deleted ones."""
        return tuple(entry.message.id for entry in self.entries)

    @property
    def last_id(self) -> str | None:
        """Return the newest live message ID, or None when no live messages exist."""
        for entry in reversed(self.entries):
            if not entry.deleted:
                return entry.message.id
        return None

    def pos(self, msg_id: str | None) -> int | None:
        """Return the 0-based index of `msg_id` (counting deleted entries), or None."""
        if msg_id is None:
            return None
        for idx, entry in enumerate(self.entries):
            if entry.message.id == msg_id:
                return idx
        return None

    def after(self, anchor: str | None) -> list[Message]:
        """Return live messages strictly after `anchor` (all live if None or empty)."""
        if not anchor:
            return self.live
        idx = self.pos(anchor)
        if idx is None:
            raise ValueError(f"Unknown message id: {anchor!r}")
        return [entry.message for entry in self.entries[idx + 1 :] if not entry.deleted]

    def before(self, anchor: str, limit: int) -> list[Message]:
        """Return up to `limit` newest live messages strictly before `anchor`."""
        _check_non_negative_limit(limit)
        idx = self.pos(anchor)
        if idx is None:
            raise ValueError(f"Unknown message id: {anchor!r}")
        if limit == 0:
            return []
        prior = [entry.message for entry in self.entries[:idx] if not entry.deleted]
        return prior[-limit:]

    def through(self, anchor: str, limit: int) -> list[Message]:
        """Return up to `limit` newest live messages at or before `anchor`."""
        _check_non_negative_limit(limit)
        idx = self.pos(anchor)
        if idx is None:
            raise ValueError(f"Unknown message id: {anchor!r}")
        if limit == 0:
            return []
        upto = [entry.message for entry in self.entries[: idx + 1] if not entry.deleted]
        return upto[-limit:]

    def last_by(self, author_id: str) -> str | None:
        """Return the newest message ID by `author_id` (deleted included), or None."""
        for entry in reversed(self.entries):
            if entry.message.author_id == author_id:
                return entry.message.id
        return None


@dataclass(frozen=True, slots=True)
class ListedThread:
    """One structured thread row returned by local or external list sources."""

    channel_id: str
    channel_label: str
    id: str
    key: str
    status: str
    title: str
    active_at: float
    busy: bool = False


@dataclass(frozen=True, slots=True)
class ThreadPage:
    """One page of `ListedThread` rows; `complete` is False when source-capped."""

    threads: Sequence[ListedThread]
    complete: bool = True


@dataclass(frozen=True, slots=True)
class Subscription:
    """Router record: `session_id` wakes on new messages in `thread_id`.

    `cursor_msg_id` is the last message the session has seen, or None for none.
    `sub_gen` distinguishes successive subscriptions of the same `(session_id, thread_id)`.
    """

    thread_id: str
    session_id: str
    cursor_msg_id: str | None = None
    sub_gen: int = 0


class Adapter(Protocol):
    """Outbound platform adapter contract (`key`-only)."""

    def send(self, project: str, key: str, text: str) -> str:
        """Deliver a message and return an opaque platform msg_id."""
        ...

    def edit(self, project: str, key: str, msg_id: str, text: str) -> str | None:
        """Edit a previously delivered message identified by msg_id.

        May return a replacement platform msg_id, or None when it is unchanged.
        """
        ...


class Runtime(Protocol):
    """Lower-level agent harness contract (no tool wiring).

    A runtime that takes user attachments sets `max_file_bytes` to its per-file
    limit and accepts `files: Sequence[Attachment]` in `turn`; the open files are
    valid only during the call. Router refuses attachments for other runtimes.
    """

    def start(self, system_prompt: str) -> str:
        """Start a new persistent agent session and return its session_id."""
        ...

    def turn(
        self,
        session_id: str,
        input_text: str,
        env: Mapping[str, str],
    ) -> None:
        """Run one turn against an existing agent session."""
        ...
