"""`SessionActions` handle and session-scoped channel/thread helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

from agentkit.chat._attachments import FileInput
from agentkit.chat._external import open_external
from agentkit.chat._listing import ListStatus
from agentkit.chat._types import Thread, ThreadStatus, ThreadSummary
from agentkit.chat._validate import check_str

if TYPE_CHECKING:
    from agentkit.chat._router import Router

ChannelResolver = Callable[[str | None], str | None]
ProjectResolver = Callable[[str | None], str]
SessionValidator = Callable[[str], None]
_Item = TypeVar("_Item")


def open_for(
    router: Router,
    session_id: str,
    title: str,
    text: str,
    files: Sequence[FileInput],
    prompt: str,
    channel: str | None,
    subscribe: bool,
    resolve_open_project: ProjectResolver | None,
    validate_session: SessionValidator | None,
) -> Thread:
    """Open a thread for `session_id` in `channel`, its only channel, or the default."""
    with router._enter_action():
        if subscribe:
            if prompt.strip():
                raise ValueError("--subscribe cannot be combined with --prompt")
            if not session_id:
                raise ValueError("--subscribe needs a session ID")
            if validate_session is not None:
                validate_session(session_id)
        if channel is not None:
            if resolve_open_project is not None:
                project = resolve_open_project(channel)
            elif any(item.id == channel for item in router.core.list_channels()):
                project = channel
            else:
                raise ValueError(f"Unknown channel: {channel!r}")
        elif len(channels := _visible_channels(router, session_id)) == 1:
            project = next(iter(channels))
        elif channels:
            raise ValueError(
                "open-thread needs --channel: "
                "this session subscribes to threads in multiple channels"
            )
        elif resolve_open_project is not None:
            project = resolve_open_project(None)
        else:
            raise ValueError("open-thread needs --channel: no default channel is set")
        return router._open_thread(
            project, title, text, files, prompt, session_id if subscribe else None
        )


def sole(subs: Sequence[_Item], cmd: str) -> _Item:
    """Return the only subscription, or raise ValueError naming `cmd`."""
    if len(subs) != 1:
        raise ValueError(
            f"{cmd} needs --thread: this session subscribes to {len(subs)} threads"
        )
    return subs[0]


def sole_channel(router: Router, session_id: str) -> str | None:
    """Return the one channel of all the session's visible subscribed threads, else None."""
    channels = _visible_channels(router, session_id)
    return channels.pop() if len(channels) == 1 else None


def _visible_channels(router: Router, session_id: str) -> set[str]:
    subs = router._membership_rows("session", session_id) if session_id else []
    return {
        found[0]
        for sub in subs
        if (found := router.core.find_thread_by_id(sub.thread_id)) is not None
    }


def _drop_none(**fields: Any) -> dict[str, Any]:
    return {name: value for name, value in fields.items() if value is not None}


class SessionActions:
    """Agent actions for one runtime session, scoped to its subscriptions.

    Calls without `thread` act on the session's only subscribed thread.
    """

    __slots__ = ("_router", "_session_id")

    def __init__(self, router: Router, session_id: str) -> None:
        self._router = router
        self._session_id = session_id

    @property
    def session_id(self) -> str:
        """Return the runtime session ID."""
        return self._session_id

    @property
    def thread_id(self) -> str:
        """Return the only subscribed thread's ID; raise ValueError otherwise."""
        subs = self._router._membership_rows("session", self._session_id)
        return sole(subs, "thread-id").thread_id

    def _run(self, cmd: str, args: dict[str, Any]) -> dict[str, Any]:
        return self._router.dispatch_command(self._session_id, cmd, args)

    def post(
        self,
        text: str = "",
        *,
        after: str | None = None,
        reply_to: str | None = None,
        files: Sequence[FileInput] = (),
        force_no_edit: bool = False,
        thread: str | None = None,
        channel: str | None = None,
    ) -> str:
        """Deliver an agent message and return its internal `msg_id`."""
        check_str(text, "text")
        if not isinstance(force_no_edit, bool):
            raise TypeError("force_no_edit must be a bool")
        args = _drop_none(
            text=text,
            after=after,
            reply_to=reply_to,
            thread=thread,
            channel=channel,
            force_no_edit=True if force_no_edit else None,
        )
        return self._run("post", {**args, "files": files})["msg_id"]

    def edit(
        self,
        msg_id: str | None = None,
        text: str = "",
        *,
        last: bool = False,
        thread: str | None = None,
        channel: str | None = None,
    ) -> str:
        """Edit a previously posted agent message (or the latest with `last=True`)."""
        if not isinstance(last, bool):
            raise TypeError("last must be a bool")
        if last and msg_id is not None:
            raise ValueError("--last cannot be combined with msg_id")
        if not last and msg_id is None:
            raise ValueError("edit requires msg_id or last=True")
        args = _drop_none(
            msg_id=msg_id,
            text=text,
            last=True if last else None,
            thread=thread,
            channel=channel,
        )
        return str(self._run("edit", args)["msg_id"])

    def delete(
        self,
        msg_id: str,
        *,
        thread: str | None = None,
        channel: str | None = None,
    ) -> None:
        """Delete a previously posted agent message."""
        args = _drop_none(msg_id=msg_id, thread=thread, channel=channel)
        self._run("delete", args)

    def update_thread(
        self,
        *,
        status: ThreadStatus | None = None,
        follow: bool | None = None,
        thread: str | None = None,
        channel: str | None = None,
    ) -> None:
        """Update a subscribed thread's `status` and/or `follow` setting."""
        args = _drop_none(status=status, follow=follow, thread=thread, channel=channel)
        self._run("update-thread", args)

    def read(
        self,
        *,
        target_key: str | None = None,
        channel: str | None = None,
        limit: int | None = None,
    ) -> str:
        """Format the subscribed thread, or `target_key` in any visible channel."""
        if target_key is not None:
            check_str(target_key, "target_key")
        args = _drop_none(thread=target_key, channel=channel, limit=limit)
        return self._run("read", args)["text"]

    def list_threads(
        self,
        *,
        channel: str | None = None,
        all_channels: bool = False,
        status: ListStatus = "open",
        limit: int | None = None,
        search: str | None = None,
        since: str | None = None,
        until: str | None = None,
    ) -> str:
        """List threads in the subscribed channel, in `channel`, or in all channels."""
        args = _drop_none(
            channel=channel,
            all=all_channels,
            status=status,
            limit=limit,
            search=search,
            since=since,
            until=until,
        )
        return self._run("list", args)["text"]

    def open_thread(
        self,
        title: str,
        text: str = "",
        *,
        files: Sequence[FileInput] = (),
        prompt: str = "",
        channel: str | None = None,
        subscribe: bool = False,
    ) -> ThreadSummary:
        """Open a thread in `channel` or in the subscribed thread's channel."""
        if (
            channel is not None
            and (backend := self._router.match_external(channel)) is not None
        ):
            thread = open_external(
                self._router._enter_action,
                backend,
                channel,
                title,
                text,
                files,
                prompt,
                subscribe,
                None,
            )
            return thread.to_summary()
        return open_for(
            self._router,
            self._session_id,
            check_str(title, "title"),
            check_str(text, "text"),
            files,
            check_str(prompt, "prompt"),
            channel,
            subscribe,
            None,
            None,
        ).to_summary()

    def notify(self, text: str) -> None:
        """Post an unlogged notice to every subscribed thread."""
        self._router.notify_session(self._session_id, text)

    def set_busy(self, busy: bool) -> None:
        """Report whether this session is currently working."""
        self._router.set_session_busy(self._session_id, busy)
