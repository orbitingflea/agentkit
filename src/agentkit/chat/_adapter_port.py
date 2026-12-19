"""Adapter boundary wrapper: one-time capability resolution and outbound leak guard."""

from __future__ import annotations

import contextlib
import inspect
import logging
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import AbstractContextManager
from typing import Any

from agentkit.chat._attachments import Attachment
from agentkit.chat._leak_guard import check_outbound_text
from agentkit.chat._types import Adapter, Channel

logger = logging.getLogger(__name__)


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    """Return whether `fn` accepts keyword argument `name`."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    for param in params:
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


@contextlib.contextmanager
def _open_context(
    create: Callable[[str, str], AbstractContextManager[str]],
    project: str,
    title: str,
) -> Generator[str]:
    with create(project, title) as key:
        if not isinstance(key, str) or not key:
            raise ValueError("create_thread must yield a non-empty key")
        yield key


class AdapterPort:
    """Core's boundary to an `Adapter`: resolves capabilities once and guards outbound text."""

    __slots__ = (
        "_can_edit",
        "_create_thread",
        "_delete",
        "_edit",
        "_list_channels",
        "_notify",
        "_on_change",
        "_owns_project",
        "_send",
        "_set_busy",
        "_set_status",
        "_title_changed",
        "has_change_hook",
        "supports_delete",
        "supports_edit_append",
        "supports_edit_has_files",
        "supports_files",
        "supports_open",
        "supports_reply",
        "supports_status",
    )

    def __init__(self, adapter: Adapter) -> None:
        raw: Any = adapter
        self.supports_reply: bool = bool(getattr(raw, "supports_reply", False))
        self.supports_files: bool = bool(getattr(raw, "supports_files", False))
        self.supports_edit_append: bool = bool(
            getattr(raw, "supports_edit_append", False)
        )
        self._send: Callable[..., str] = raw.send
        self._edit: Callable[..., str | None] = raw.edit
        self._can_edit: Callable[..., Any] | None = getattr(raw, "can_edit", None)
        self.supports_edit_has_files: bool = _accepts_kwarg(self._edit, "has_files")
        self._delete: Callable[[str, str, str], None] | None = getattr(
            raw, "delete", None
        )
        self.supports_delete: bool = self._delete is not None
        notify = getattr(raw, "notify", None)
        self._notify: Callable[[str, str, str], Any] = (
            notify if notify is not None else self._send
        )
        self._create_thread: (
            Callable[[str, str], AbstractContextManager[str]] | None
        ) = getattr(raw, "create_thread", None)
        self.supports_open: bool = self._create_thread is not None
        self._set_busy: Callable[[str, str, bool], None] | None = getattr(
            raw, "set_busy", None
        )
        self._set_status: Callable[[str, str, str | None], None] | None = getattr(
            raw, "set_status", None
        )
        self.supports_status: bool = self._set_status is not None
        self._owns_project: Callable[[str], object] | None = getattr(
            raw, "owns_project", None
        )
        self._list_channels: Callable[[], Iterable[Channel]] | None = getattr(
            raw, "list_channels", None
        )
        self._on_change: Callable[[str, str], None] | None = getattr(
            raw, "on_change", None
        )
        self.has_change_hook: bool = self._on_change is not None
        self._title_changed: Callable[[str, str], None] | None = getattr(
            raw, "title_changed", None
        )

    def check_title(self, title: str) -> None:
        """Enforce the outbound leak guard on a thread title before persistence or send."""
        if not isinstance(title, str):
            raise TypeError("title must be a string")
        check_outbound_text(title, field="title")

    def send(
        self,
        project: str,
        key: str,
        text: str,
        *,
        reply_to: str | None = None,
        files: Sequence[Attachment] = (),
    ) -> str:
        """Guard outbound `text` and forward to `adapter.send` using supported kwargs."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if reply_to is not None and not self.supports_reply:
            raise ValueError("Adapter does not support replies")
        if files and not self.supports_files:
            raise ValueError("Adapter does not support file attachments")
        check_outbound_text(text, field="text")
        kwargs: dict[str, Any] = {}
        if reply_to is not None:
            kwargs["reply_to"] = reply_to
        if files:
            kwargs["files"] = files
        ext_id = self._send(project, key, text, **kwargs)
        if not isinstance(ext_id, str):
            raise TypeError("adapter.send must return a string")
        return ext_id

    def edit(
        self,
        project: str,
        key: str,
        ext_id: str,
        text: str,
        *,
        has_files: bool = False,
        allow_append: bool = False,
    ) -> str | None:
        """Guard outbound `text` and forward to `adapter.edit`, passing supported kwargs."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not isinstance(has_files, bool):
            raise TypeError("has_files must be a bool")
        if not isinstance(allow_append, bool):
            raise TypeError("allow_append must be a bool")
        check_outbound_text(text, field="text")
        kwargs: dict[str, Any] = {}
        if self.supports_edit_has_files:
            kwargs["has_files"] = has_files
        if self.supports_edit_append:
            kwargs["allow_append"] = allow_append
        new_ext_id = self._edit(project, key, ext_id, text, **kwargs)
        if new_ext_id is not None and not isinstance(new_ext_id, str):
            raise TypeError("adapter.edit must return a string or None")
        return new_ext_id

    def can_edit(self, ext_id: str, text: str, *, allow_append: bool = False) -> bool:
        """Return whether the adapter can replace `ext_id` in place."""
        if not isinstance(allow_append, bool):
            raise TypeError("allow_append must be a bool")
        if self._can_edit is None:
            return True
        return bool(self._can_edit(ext_id, text, allow_append=allow_append))

    def delete(self, project: str, key: str, ext_id: str) -> None:
        """Forward deletion to `adapter.delete`, or raise when unsupported."""
        if self._delete is None:
            raise ValueError("Adapter does not support deleting messages")
        self._delete(project, key, ext_id)

    def notify(self, project: str, key: str, text: str) -> None:
        """Guard outbound `text` and send via `adapter.notify` (falling back to `send`)."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        check_outbound_text(text, field="text")
        self._notify(project, key, text)

    def open(self, project: str, title: str) -> AbstractContextManager[str]:
        """Guard outbound `title` and open a platform thread via `adapter.create_thread`."""
        if self._create_thread is None:
            raise ValueError("Adapter does not support opening threads")
        self.check_title(title)
        return _open_context(self._create_thread, project, title)

    def changed(self, project: str, key: str) -> None:
        """Invoke optional `adapter.on_change`, logging and suppressing adapter errors."""
        if self._on_change is None:
            return
        try:
            self._on_change(project, key)
        except Exception:
            logger.warning(
                "Adapter on_change failed for %r/%r", project, key, exc_info=True
            )

    def title_changed(
        self, project: str, key: str, *, title: str | None = None
    ) -> None:
        """Guard optional `title` and invoke `adapter.title_changed`, logging hook errors."""
        if title is not None:
            self.check_title(title)
        if self._title_changed is None:
            return
        try:
            self._title_changed(project, key)
        except Exception:
            logger.warning(
                "Adapter title_changed failed for %r/%r", project, key, exc_info=True
            )

    def set_busy(self, project: str, key: str, busy: bool) -> None:
        """Forward typing state to optional `adapter.set_busy`."""
        if self._set_busy is not None:
            self._set_busy(project, key, busy)

    def set_status(self, project: str, key: str, status: str | None) -> None:
        """Forward display status to optional `adapter.set_status`."""
        if self._set_status is not None:
            self._set_status(project, key, status)

    def owns(self, project: str) -> bool:
        """Return whether the adapter owns `project` (True when no `owns_project` hook)."""
        if self._owns_project is None:
            return True
        return bool(self._owns_project(project))

    def channels(self) -> list[Channel]:
        """Return validated `Channel` items from optional `adapter.list_channels`."""
        if self._list_channels is None:
            return []
        items = list(self._list_channels())
        for item in items:
            if not isinstance(item, Channel):
                raise TypeError("adapter.list_channels must return Channel items")
        return items
