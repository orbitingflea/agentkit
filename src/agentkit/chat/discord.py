"""Optional Discord frontend adapter (`DiscordAdapter`) and `agentkit-chat-discord` runner."""

from __future__ import annotations

import asyncio
import contextlib
import signal
import threading
import time
from collections.abc import Callable, Collection, Coroutine, Generator, Sequence
from pathlib import Path
from typing import Any, TypeVar

from agentkit.chat._attachments import FileInput, resolve_attachments
from agentkit.chat._discord_chunks import ChunkIO, close_attachments, dup_attachments
from agentkit.chat._discord_create import ThreadCreator
from agentkit.chat._discord_directory import ThreadIndex
from agentkit.chat._discord_ingest import ThreadIngest
from agentkit.chat._discord_loop import LoopBridge, TypingLoops, wrap_http_timeout
from agentkit.chat._discord_names import DiscordCodec, DiscordPort, status_prefix
from agentkit.chat._discord_ready import ReadySync
from agentkit.chat._discord_settings import (
    ENV_DISCORD_CONFIG,
    ENV_DISCORD_TOKEN,
    ENV_T3_TOKEN,
    DiscordSettings,
    RespondMode,
    check_snowflake,
)
from agentkit.chat._discord_wire import (
    DISCORD_MAX_CONTENT,
    DISCORD_MAX_FILES,
    can_edit_chunks,
    parse_message_ids,
    parse_snowflake,
    require_text,
    split_message,
    thread_title,
)
from agentkit.chat._names import EntryView, Limits, NameSync
from agentkit.chat._router import Router
from agentkit.chat._types import Channel
from agentkit.chat._validate import require_str
from agentkit.chat.t3code import T3FailureWatcher

__all__ = [
    "DISCORD_MAX_CONTENT",
    "DISCORD_MAX_FILES",
    "ENV_DISCORD_CONFIG",
    "ENV_DISCORD_TOKEN",
    "ENV_T3_TOKEN",
    "DiscordAdapter",
    "DiscordPort",
    "RespondMode",
    "T3FailureWatcher",
    "cli_entrypoint",
]

_T = TypeVar("_T")


class DiscordAdapter:
    """Discord Gateway `Adapter` composed over `ThreadIngest`, `ThreadCreator`, `ReadySync`, and `ChunkIO`."""

    __slots__ = (
        "_bridge",
        "_chunks",
        "_codec",
        "_creator",
        "_drained",
        "_index",
        "_ingest",
        "_names",
        "_ready",
        "_settings",
        "_typing",
    )

    supports_reply = True
    supports_files = True
    supports_edit_append = True

    def __init__(
        self,
        *,
        token: str,
        guild_ids: Collection[int],
        allowed_user_ids: Collection[int] | None = None,
        respond: RespondMode = "all",
        project: str = "discord",
        default_channel_id: int | None = None,
        send_timeout: float = 30.0,
        reconcile_status: bool = False,
        status_delay: float = 30.0,
        status_unblock_delay: float = 60.0,
        status_cooldown_window: float = 600.0,
        status_max_renames: int = 2,
        title_hold: float = 0.0,
        data_dir: str | Path | None = None,
        taskboard: Any = None,
        client_factory: Callable[[], Any] | None = None,
        _clock: Callable[[], float] = time.time,
    ) -> None:
        s = DiscordSettings.from_kwargs(
            token=token,
            guild_ids=guild_ids,
            allowed_user_ids=allowed_user_ids,
            respond=respond,
            project=project,
            default_channel_id=default_channel_id,
            send_timeout=send_timeout,
            reconcile_status=reconcile_status,
            status_delay=status_delay,
            status_unblock_delay=status_unblock_delay,
            status_cooldown_window=status_cooldown_window,
            status_max_renames=status_max_renames,
            title_hold=title_hold,
            data_dir=data_dir,
            taskboard=taskboard,
            client_factory=client_factory,
            clock=_clock,
        )
        self._settings = s
        self._codec = DiscordCodec(strip=s.reconcile_status)
        self._index = ThreadIndex(
            project=s.project, guild_ids=s.guild_ids, adopt_fn=self._adopt_rename
        )
        self._names = NameSync(
            self._codec,
            self._index,
            limits=Limits(
                delay=s.status_delay,
                unblock_delay=s.status_unblock_delay,
                hold=s.title_hold,
                window=s.status_cooldown_window,
                cap=s.status_max_renames,
            ),
            data_dir=s.data_dir,
            clock=s.clock,
            reconcile_status=s.reconcile_status,
        )
        self._bridge = LoopBridge()
        self._chunks = ChunkIO()
        self._typing = TypingLoops(self._bridge)
        self._ingest = ThreadIngest(s, self._index, self._names, self._bridge)
        self._creator = ThreadCreator(
            s,
            self._index,
            self._names,
            lambda: self._ingest.epoch,
            self._ingest.mark_created,
        )
        self._ingest.attach_creator(self._creator)
        self._ready = ReadySync(s, self._index, self._names, self._bridge, self._ingest)
        self._drained = False

    async def _adopt_rename(
        self, key: str, base: str, keep_shown: Sequence[str] = ()
    ) -> None:
        await self._ingest.adopt_rename(key, base, keep_shown)

    def _submit(
        self,
        make: Callable[[Any, threading.Event], Coroutine[Any, Any, _T]],
        *,
        on_done: Callable[[], None] | None = None,
        visible: list[str | None] | None = None,
        unknown_on_timeout: bool = True,
    ) -> _T:
        return self._bridge.submit(
            make,
            timeout=self._settings.send_timeout,
            on_done=on_done,
            visible=visible,
            unknown_on_timeout=unknown_on_timeout,
        )

    def inspect_name(self, key: str) -> EntryView | None:
        return self._names.inspect(key)

    def is_name_busy(self, key: str) -> bool:
        return self._names.is_busy(key)

    def name_keys(self) -> frozenset[str]:
        return frozenset(self._names.entry_keys())

    def bind(self, router: Router) -> None:
        if self._index.bind(router):
            self._bridge.call_soon(self._ingest.clear_sync_state)

    def owns_project(self, project: str) -> bool:
        return self._index.owns_project(project)

    def send(
        self,
        project: str,
        key: str,
        text: str = "",
        *,
        reply_to: str | None = None,
        files: Sequence[FileInput] = (),
    ) -> str:
        guild_id = self._index.check_project_guild(project)
        tid = parse_snowflake(key, "thread key")
        first_id = (
            None
            if reply_to is None
            else parse_snowflake(reply_to.split(",", 1)[0], "reply_to message id")
        )
        if isinstance(files, str) or not isinstance(files, Sequence):
            raise TypeError(
                "files must be a sequence of path strings or (name, file) pairs"
            )
        if len(files) > DISCORD_MAX_FILES:
            raise ValueError(f"Discord allows at most {DISCORD_MAX_FILES} files")
        with contextlib.ExitStack() as stack:
            atts = resolve_attachments(files, stack)
            chunks = split_message(
                require_str(text, "text", non_empty=False)
                if atts
                else require_text(text)
            )
            loop_files = dup_attachments(atts)
            visible: list[str | None] = [None]
            return self._submit(
                lambda c, exp: self._chunks.send(
                    c, tid, chunks, guild_id, first_id, loop_files, exp, visible
                ),
                on_done=lambda: close_attachments(loop_files),
                visible=visible,
            )

    def can_edit(self, msg_id: str, text: str, *, allow_append: bool = False) -> bool:
        return can_edit_chunks(msg_id, text, allow_append=allow_append)

    def edit(
        self,
        project: str,
        key: str,
        msg_id: str,
        text: str,
        *,
        has_files: bool = False,
        allow_append: bool = False,
    ) -> str:
        self._index.check_project_guild(project)
        tid = parse_snowflake(key, "thread key")
        mids = parse_message_ids(msg_id)
        if not isinstance(has_files, bool):
            raise TypeError("has_files must be a bool")
        if not isinstance(allow_append, bool):
            raise TypeError("allow_append must be a bool")
        chunks = split_message(require_text(text))
        if len(chunks) > len(mids) and (not allow_append or has_files):
            raise ValueError(
                f"Discord edit text needs {len(chunks)} messages, "
                f"exceeding the original {len(mids)}; only the thread's newest text message can grow"
            )
        visible: list[str | None] = [",".join(map(str, mids))]
        return self._submit(
            lambda c, exp: self._chunks.edit(
                c, tid, mids, chunks, has_files, allow_append, exp, visible
            ),
            visible=visible,
        )

    def delete(self, project: str, key: str, msg_id: str) -> None:
        self._index.check_project_guild(project)
        tid, mids = parse_snowflake(key, "thread key"), parse_message_ids(msg_id)
        visible: list[str | None] = [",".join(map(str, mids))]
        self._submit(
            lambda c, exp: self._chunks.delete(c, tid, mids, exp, visible),
            visible=visible,
        )

    def set_busy(self, project: str, key: str, busy: bool) -> None:
        self._index.check_project_guild(project)
        tid = parse_snowflake(key, "thread key")
        if not isinstance(busy, bool):
            raise TypeError("busy must be a bool")
        self._typing.set_busy(tid, busy)

    def set_status(self, project: str, key: str, status: str | None) -> None:
        place, key = self._index.project_place(project), str(
            parse_snowflake(key, "thread key")
        )
        if status is not None and not isinstance(status, str):
            raise TypeError("status must be a string or None")
        if status == "":
            raise ValueError("status must be non-empty or None")
        if status is None and not self._names.wants(key):
            return
        self._index.remember_place(key, place)
        self._names.desire(key, status_prefix(status))

    def title_changed(self, project: str, key: str) -> None:
        if not self.owns_project(project):
            return
        place, key = self._index.project_place(project), str(
            parse_snowflake(key, "thread key")
        )
        self._index.remember_place(key, place)
        self._names.title_changed(key)

    @contextlib.contextmanager
    def create_thread(self, project: str, title: str) -> Generator[str]:
        place = self._index.project_place(project)
        if not require_str(title, "title", non_empty=False).strip():
            raise ValueError("title must be non-empty")
        name, gate = thread_title(title), asyncio.Event()
        try:
            yield self._submit(
                lambda c, exp: self._creator.create_thread(
                    c, project, place, name, gate, exp
                )
            )
        finally:
            self._bridge.call_soon(self._creator.release_gate, place[1], gate)

    def resolve_channel_project(self, channel_id: int | str | None = None) -> str:
        expected_guild: int | None = None
        if channel_id is None:
            if self._settings.default_channel_id is None:
                raise ValueError(
                    "Pass a channel ID; no default_channel_id is configured"
                )
            target = self._settings.default_channel_id
        elif isinstance(channel_id, str):
            if channel_id.startswith(f"{self._settings.project}-"):
                expected_guild, target = self._index.project_place(channel_id)
            else:
                target = parse_snowflake(channel_id, "channel id")
        else:
            check_snowflake(channel_id, "channel_id")
            target = channel_id
        resolved = self._submit(
            lambda c, _: self._creator.resolve_channel(c, target),
            unknown_on_timeout=False,
        )
        if expected_guild is not None and resolved != channel_id:
            raise ValueError(
                f"Discord channel does not belong to {channel_id!r}: {target}"
            )
        return resolved

    def list_channels(self) -> list[Channel]:
        try:
            return self._submit(
                lambda c, _: self._creator.list_channels(c), unknown_on_timeout=False
            )
        except RuntimeError:
            if not self._bridge.is_running:
                return []
            raise

    def run(self) -> None:
        asyncio.run(self._run_async())

    async def _drain_chunks(self) -> None:
        try:
            await self._chunks.wait_idle(timeout=self._settings.send_timeout)
        finally:
            self._drained = True

    def stop(self) -> None:
        self._bridge.stop_client(self._drain_chunks, on_stop=self._ingest.mark_stopping)

    def _create_client(self) -> Any:
        if self._settings.client_factory is not None:
            client = self._settings.client_factory()
        else:
            import discord

            intents = discord.Intents.default()
            intents.message_content = True
            client = discord.Client(
                intents=intents,
                allowed_mentions=discord.AllowedMentions(
                    everyone=False, roles=False, users=True
                ),
                max_ratelimit_timeout=max(self._settings.send_timeout, 30.0),
            )
        wrap_http_timeout(client, self._settings.send_timeout)
        return client

    def _setup_taskboard(self, client: Any) -> tuple[Any, Any]:
        import discord

        from agentkit.chat._discord_taskboard import TaskboardController

        cfg = self._settings.taskboard
        assert cfg is not None
        ctrl = TaskboardController(
            cfg,
            guild_ids=self._settings.guild_ids,
            allowed_user_ids=self._settings.allowed_user_ids,
            get_core=lambda: self._index.core,
            is_stopping=lambda: self._ingest.stopping,
        )
        tree = discord.app_commands.CommandTree(client)
        ctrl.register(tree)
        return tree, ctrl

    async def _run_async(self) -> None:
        client = self._create_client()
        self._drained = False
        self._creator.clear()
        self._ingest.reset()
        tree, taskboard = (
            self._setup_taskboard(client)
            if self._settings.taskboard is not None
            else (None, None)
        )
        if taskboard is not None:
            client.on_interaction = taskboard.on_interaction
        self._ready.reset(command_tree=tree)
        client.on_connect = self._ingest.handle_connect
        client.on_message = self._ingest.handle_message
        client.on_raw_thread_update = self._ingest.handle_raw_thread_update
        client.on_ready = self._ready.handle_ready
        loop = asyncio.get_running_loop()
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(signal.SIGTERM, self.stop)
        async with client:
            if (core := self._index.core) is not None:
                with contextlib.suppress(RuntimeError):
                    await asyncio.to_thread(self._index.preload_core_threads, core)
            self._bridge.attach(loop, client)
            self._typing.start_pending_on_loop()
            port = DiscordPort(
                client, self._index.place_of, io_timeout=self._names.limits.io_timeout
            )
            try:
                self._names.start(
                    port, wait_ready=lambda: self._ready.wait_ready(client)
                )
                await client.start(self._settings.token)
            finally:
                self._bridge.attach(None, None)
                try:
                    await self._ingest.aclose(
                        typing=self._typing,
                        names=self._names,
                        taskboard=taskboard,
                        ready_sync=self._ready,
                    )
                    if not self._drained:
                        await self._chunks.wait_idle(
                            timeout=self._settings.send_timeout
                        )
                finally:
                    self._creator.clear()


def cli_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Run the `agentkit-chat-discord` bridge connecting Discord threads to T3 Code."""
    from agentkit.chat._discord_cli import run

    return run(argv)
