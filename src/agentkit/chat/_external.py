"""External chat backend protocol, channel-prefix matching, and unified list merge."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from typing import Any, Protocol

from agentkit.chat._attachments import FileInput
from agentkit.chat._leak_guard import check_outbound_text
from agentkit.chat._listing import (
    MAX_LIST_LIMIT,
    ListQuery,
    ListStatus,
    UnavailableChannel,
    render_list,
)
from agentkit.chat._types import Channel, ListedThread, Thread, ThreadPage
from agentkit.chat._validate import check_str

logger = logging.getLogger(__name__)


class ExternalNotFoundError(ValueError):
    """Raised by an `ExternalBackend` when a requested thread does not exist."""


class ExternalBackend(Protocol):
    """Direct external chat channel backend (no local JSONL mirroring)."""

    @property
    def prefix(self) -> str:
        """Unique channel prefix such as `'t3'` (matches `'t3'` and `'t3:<subchannel>'`)."""
        ...

    def list_channels(self) -> list[Channel]:
        """Return channels advertised by this backend."""
        ...

    def list_threads(
        self,
        channel: str | None = None,
        *,
        status: ListStatus = "open",
        limit: int | None = None,
    ) -> ThreadPage:
        """List structured thread rows in `channel` (or across this backend when None)."""
        ...

    def read_thread(
        self,
        ref: str,
        channel: str | None = None,
        *,
        limit: int | None = None,
    ) -> str:
        """Format messages in thread `ref`; raise `ExternalNotFoundError` if absent."""
        ...

    def open_thread(
        self,
        channel: str,
        *,
        title: str,
        text: str = "",
        request_id: str | None = None,
    ) -> Thread:
        """Open a thread in `channel` and return a `Thread` with its native ID."""
        ...

    def post(
        self,
        ref: str,
        channel: str,
        *,
        text: str,
        author: str | None = None,
        request_id: str | None = None,
    ) -> str:
        """Post a message to thread `ref` and return its native message ID."""
        ...


def validate_prefix(prefix: object) -> str:
    """Validate that an external channel prefix is non-empty with no whitespace or ':'."""
    if not isinstance(prefix, str):
        raise TypeError("prefix must be a string")
    if (
        not prefix
        or ":" in prefix
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in prefix)
    ):
        raise ValueError(f"Invalid external channel prefix: {prefix!r}")
    return prefix


def validate_externals(
    externals: Sequence[ExternalBackend],
) -> tuple[ExternalBackend, ...]:
    """Validate external backends and ensure each has a unique valid prefix."""
    seen: set[str] = set()
    validated: list[ExternalBackend] = []
    for backend in externals:
        prefix = validate_prefix(backend.prefix)
        if prefix in seen:
            raise ValueError(f"Duplicate external backend prefix: {prefix!r}")
        seen.add(prefix)
        validated.append(backend)
    return tuple(validated)


def parse_external_channel(prefix: str, channel: str | None) -> str | None:
    """Return optional sub-channel after `f'{prefix}:'`, or None for `None`/`prefix`."""
    validate_prefix(prefix)
    if channel is None or channel == prefix:
        return None
    if not isinstance(channel, str):
        raise TypeError("channel must be a string")
    if channel.startswith(f"{prefix}:"):
        sub = channel[len(prefix) + 1 :]
        if not sub.strip():
            raise ValueError(
                f"Invalid external channel {channel!r}: missing sub-channel after ':'"
            )
        return sub
    raise ValueError(f"Channel {channel!r} does not match external prefix {prefix!r}")


def match_external(
    externals: Sequence[ExternalBackend], channel: str | None
) -> ExternalBackend | None:
    """Return the external backend matching `channel` (`prefix` or `prefix:<subchannel>`)."""
    if channel is None:
        return None
    if not isinstance(channel, str):
        raise TypeError("channel must be a string")
    for backend in externals:
        prefix = backend.prefix
        if channel == prefix:
            return backend
        if channel.startswith(f"{prefix}:"):
            parse_external_channel(prefix, channel)
            return backend
    return None


def open_external(
    enter_action: Callable[[], AbstractContextManager[None]],
    backend: ExternalBackend,
    channel: str,
    title: str,
    text: str,
    files: Sequence[FileInput],
    prompt: str,
    subscribe: bool,
    request_id: str | None,
) -> Thread:
    """Validate and open a thread on an external backend inside `enter_action`."""
    checked_title = check_str(title, "title")
    checked_text = check_str(text, "text")
    checked_prompt = check_str(prompt, "prompt")
    if subscribe:
        raise ValueError("--subscribe is not supported for external channels")
    if files:
        raise ValueError("--file is not supported for external channels")
    if checked_prompt.strip():
        raise ValueError("--prompt is not supported for external channels")
    check_outbound_text(checked_title, field="title")
    check_outbound_text(checked_text, field="text")
    with enter_action():
        return backend.open_thread(
            channel, title=checked_title, text=checked_text, request_id=request_id
        )


def _fetch_page(
    backend: ExternalBackend,
    channel: str | None,
    *,
    status: ListStatus,
    limit: int,
) -> ThreadPage:
    result: Any = backend.list_threads(channel, status=status, limit=limit)
    if not isinstance(result, ThreadPage):
        raise TypeError(f"{backend.prefix}.list_threads must return ThreadPage")
    return result


def _backend_label(backend: ExternalBackend) -> str:
    try:
        channels = backend.list_channels()
    except Exception:
        logger.debug(
            "External backend %r list_channels failed", backend.prefix, exc_info=True
        )
        return ""
    for ch in channels:
        if ch.id == backend.prefix and ch.label:
            return ch.label
    return ""


def _source_name(backend: ExternalBackend) -> str:
    label = _backend_label(backend)
    return f"{label} ({backend.prefix})" if label else backend.prefix


def list_external_channel(
    backend: ExternalBackend,
    channel: str,
    query: ListQuery,
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """List threads for one targeted external channel."""
    page = _fetch_page(backend, channel, status=query.status, limit=MAX_LIST_LIMIT)
    return _format_single_page(backend, channel, page, query, now=now)


def _format_single_page(
    backend: ExternalBackend,
    channel: str,
    page: ThreadPage,
    query: ListQuery,
    *,
    now: float | None = None,
) -> dict[str, Any]:
    rows = list(page.threads)
    channels: list[Channel] = []
    if rows:
        seen: dict[str, str] = {}
        for row in rows:
            seen.setdefault(row.channel_id, row.channel_label)
        channels = [Channel(cid, lbl) for cid, lbl in seen.items()]
    elif channel == backend.prefix:
        channels = list(backend.list_channels()) or [Channel(channel)]
    else:
        channels = [Channel(channel)]
    capped_channels = (
        frozenset(ch.id for ch in channels) if not page.complete else frozenset()
    )
    capped_sources = (_source_name(backend),) if not page.complete else ()
    text, notes, _ = render_list(
        channels,
        rows,
        query,
        capped_channels=capped_channels,
        capped_sources=capped_sources,
        now=now,
    )
    result: dict[str, Any] = {"text": text}
    if notes:
        result["notes"] = notes
    return result


def list_with_externals_rows(
    local_channels: Sequence[Channel],
    local_rows: Sequence[ListedThread],
    externals: Sequence[ExternalBackend],
    query: ListQuery,
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """Merge local and external channels on a unified recency timeline."""
    channels = list(local_channels)
    rows = list(local_rows)
    capped_channels: set[str] = set()
    capped_sources: list[str] = []
    unavailable: list[UnavailableChannel] = []

    for backend in externals:
        try:
            page = _fetch_page(backend, None, status=query.status, limit=MAX_LIST_LIMIT)
            ext_channels: Sequence[Channel] = (
                () if page.threads else backend.list_channels()
            )
        except Exception as exc:
            logger.warning(
                "External backend %r failed during list", backend.prefix, exc_info=True
            )
            unavailable.append(
                UnavailableChannel(backend.prefix, _backend_label(backend), str(exc))
            )
            continue
        ext_rows = list(page.threads)
        rows.extend(ext_rows)
        ext_channel_ids: set[str] = set()
        if ext_rows:
            for row in ext_rows:
                ext_channel_ids.add(row.channel_id)
                channels.append(Channel(row.channel_id, row.channel_label))
        else:
            for ch in ext_channels:
                ext_channel_ids.add(ch.id)
                channels.append(ch)
        if not page.complete:
            capped_channels.update(ext_channel_ids)
            capped_sources.append(_source_name(backend))

    # Deduplicate channels preserving first non-empty label.
    merged_channels: dict[str, str] = {}
    for ch in channels:
        if ch.id not in merged_channels or (ch.label and not merged_channels[ch.id]):
            merged_channels[ch.id] = ch.label
    dedup_channels = [Channel(cid, lbl) for cid, lbl in merged_channels.items()]

    text, notes, _ = render_list(
        dedup_channels,
        rows,
        query,
        capped_channels=frozenset(capped_channels),
        capped_sources=capped_sources,
        unavailable=unavailable,
        now=now,
    )
    result: dict[str, Any] = {"text": text}
    if notes:
        result["notes"] = notes
    return result


def collect_available_channels(
    local_channels: Sequence[Channel], externals: Sequence[ExternalBackend]
) -> list[Channel]:
    """Collect local + external channels for unknown-channel suggestions."""
    found: dict[str, str] = {ch.id: ch.label for ch in local_channels}
    for backend in externals:
        try:
            for ch in backend.list_channels():
                found.setdefault(ch.id, ch.label)
        except Exception:
            logger.debug(
                "External backend %r list_channels failed",
                backend.prefix,
                exc_info=True,
            )
            found.setdefault(backend.prefix, "")
    return [Channel(cid, lbl) for cid, lbl in sorted(found.items())]
