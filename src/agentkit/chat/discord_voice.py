"""Optional Discord voice-channel frontend (`DiscordVoiceAdapter`) and `agentkit chat discord-voice` runner."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import signal
import threading
import time
from collections.abc import Callable, Collection, Coroutine, Sequence
from functools import partial
from typing import Any, TypeVar

from agentkit.chat._attachments import FileInput, resolve_attachments
from agentkit.chat._discord_chunks import ChunkIO, close_attachments, dup_attachments
from agentkit.chat._discord_loop import (
    LoopBridge,
    TypingLoops,
    create_client,
    wrap_http_timeout,
)
from agentkit.chat._discord_names import type_value
from agentkit.chat._discord_settings import (
    channel_project,
    check_snowflakes,
    project_place,
)
from agentkit.chat._discord_voice_room import ChannelFeed, VoiceRoom
from agentkit.chat._discord_wire import (
    DISCORD_MAX_CONTENT,
    DISCORD_MAX_FILES,
    USER_MESSAGE_TYPES,
    Inbound,
    can_edit_chunks,
    is_reply_to_agent,
    parse_inbound,
    parse_message_ids,
    parse_snowflake,
)
from agentkit.chat._outbound_text import require_text, split_message
from agentkit.chat._router import Ingested, Router
from agentkit.chat._validate import check_seconds, require_str, segment
from agentkit.chat._voice_connector import ingest_clip
from agentkit.chat._voice_segmenter import (
    AudioClip,
    MultiSpeakerSegmenter,
    TurnEndpointFn,
    VoiceSegmenterConfig,
)

__all__ = ["ENV_DISCORD_VOICE_CONFIG", "DiscordVoiceAdapter", "cli_entrypoint"]

ENV_DISCORD_VOICE_CONFIG = "AGENTKIT_CHAT_DISCORD_VOICE_CONFIG"
VOICE_CHANNEL_TYPE = 2

logger = logging.getLogger("agentkit.chat.discord_voice")
_T = TypeVar("_T")


class DiscordVoiceAdapter:
    """Discord `Adapter` that listens in voice channels and writes in their text chat."""

    supports_reply = True
    supports_files = True

    def __init__(
        self,
        *,
        token: str,
        guild_ids: Collection[int],
        allowed_user_ids: Collection[int] | None = None,
        project: str = "discord-voice",
        send_timeout: float = 30.0,
        voice_config: VoiceSegmenterConfig | None = None,
        turn_endpoint_fn: TurnEndpointFn | None = None,
        client_factory: Callable[[], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._token = require_str(token, "token", non_empty=True)
        self._guild_ids = check_snowflakes(guild_ids, "guild_ids")
        self._allowed_user_ids = (
            None
            if allowed_user_ids is None
            else check_snowflakes(allowed_user_ids, "allowed_user_ids")
        )
        self._project = segment(
            require_str(project, "project", non_empty=True), "project"
        )
        self._send_timeout = check_seconds(
            send_timeout, "send_timeout", allow_zero=False
        )
        if voice_config is not None and voice_config.sample_rate != 16_000:
            raise ValueError("voice sample_rate must be 16000")
        self._client_factory = client_factory or self._create_client
        self._clock = clock
        self._make_segmenter = partial(
            MultiSpeakerSegmenter,
            config=voice_config,
            turn_endpoint_fn=turn_endpoint_fn,
            clock=clock,
        )
        self._bridge = LoopBridge()
        self._typing = TypingLoops(self._bridge)
        self._chunks = ChunkIO()
        self._router: Router | None = None
        self._rooms: dict[int, tuple[int, asyncio.Task[None]]] = {}
        self._feeds: dict[int, ChannelFeed] = {}

    def bind(self, router: Router) -> None:
        self._router = router

    def _place(self, project: str) -> tuple[int, int]:
        return project_place(self._project, self._guild_ids, project)

    def owns_project(self, project: str) -> bool:
        try:
            self._place(project)
        except ValueError:
            return False
        return True

    def _target(self, project: str, key: str) -> tuple[int, int]:
        guild_id, channel_id = self._place(project)
        if parse_snowflake(key, "thread key") != channel_id:
            raise ValueError(f"Discord thread {key} is not the chat of {project!r}")
        return guild_id, channel_id

    def _submit(
        self,
        make: Callable[[Any, threading.Event], Coroutine[Any, Any, _T]],
        visible: list[str | None],
        on_done: Callable[[], None] | None = None,
    ) -> _T:
        return self._bridge.submit(
            make, timeout=self._send_timeout, on_done=on_done, visible=visible
        )

    def send(
        self,
        project: str,
        key: str,
        text: str = "",
        *,
        reply_to: str | None = None,
        files: Sequence[FileInput] = (),
    ) -> str:
        guild_id, tid = self._target(project, key)
        first_id = None if reply_to is None else parse_message_ids(reply_to)[0]
        if isinstance(files, str) or not isinstance(files, Sequence):
            raise TypeError(
                "files must be a sequence of path strings or (name, file) pairs"
            )
        if len(files) > DISCORD_MAX_FILES:
            raise ValueError(f"Discord allows at most {DISCORD_MAX_FILES} files")
        with contextlib.ExitStack() as stack:
            attachments = resolve_attachments(files, stack)
            chunks = split_message(
                text if attachments else require_text(text), limit=DISCORD_MAX_CONTENT
            )
            uploads = dup_attachments(attachments)
            visible: list[str | None] = [None]
            return self._submit(
                lambda c, exp: self._chunks.send(
                    c, tid, chunks, guild_id, first_id, uploads, exp, visible
                ),
                visible,
                lambda: close_attachments(uploads),
            )

    def can_edit(self, msg_id: str, text: str, *, allow_append: bool = False) -> bool:
        return can_edit_chunks(msg_id, text)

    def edit(
        self,
        project: str,
        key: str,
        msg_id: str,
        text: str,
        *,
        has_files: bool = False,
    ) -> str:
        _, tid = self._target(project, key)
        mids = parse_message_ids(msg_id)
        chunks = split_message(require_text(text), limit=DISCORD_MAX_CONTENT)
        visible: list[str | None] = [msg_id]
        return self._submit(
            lambda c, exp: self._chunks.edit(
                c, tid, mids, chunks, has_files, False, exp, visible
            ),
            visible,
        )

    def delete(self, project: str, key: str, msg_id: str) -> None:
        _, tid = self._target(project, key)
        mids = parse_message_ids(msg_id)
        visible: list[str | None] = [msg_id]
        self._submit(
            lambda c, exp: self._chunks.delete(c, tid, mids, exp, visible), visible
        )

    def set_busy(self, project: str, key: str, busy: bool) -> None:
        _, tid = self._target(project, key)
        self._typing.set_busy(tid, busy)

    def _accepts(self, user: Any) -> bool:
        return not user.bot and (
            self._allowed_user_ids is None or user.id in self._allowed_user_ids
        )

    async def handle_message(self, message: Any) -> None:
        """Forward voice-channel chat to the agent, and join when mentioned."""
        client, channel, guild = self._bridge.client, message.channel, message.guild
        if (
            client is None
            or self._bridge.is_stopping
            or guild is None
            or guild.id not in self._guild_ids
            or type_value(channel.type) != VOICE_CHANNEL_TYPE
            or type_value(message.type) not in USER_MESSAGE_TYPES
            or not self._accepts(message.author)
        ):
            return
        room = self._rooms.get(guild.id)
        inbound = parse_inbound(
            message,
            client.user.id,
            guild_ids=self._guild_ids,
            allowed_user_ids=self._allowed_user_ids,
        )
        if inbound is not None and (
            inbound.mentioned
            or inbound.replied_to_bot
            or (room is not None and room[0] == channel.id)
            or await self._is_reply_to_agent(channel, inbound)
        ):
            self._feed(channel).put(
                partial(self._ingest, channel, inbound.body, **inbound.fields)
            )
        if re.search(rf"<@!?{client.user.id}>", message.content or ""):
            await self._join(channel, message.author, bare=inbound is None)

    async def _is_reply_to_agent(self, channel: Any, inbound: Inbound) -> bool:
        """Look up the message that was answered when Discord did not resolve it."""
        if self._router is None or not inbound.reply_ref_unresolved:
            return False
        project = channel_project(self._project, channel.guild.id, channel.id)
        ext_id = inbound.fields["reply_to_ext_id"]
        return await asyncio.to_thread(
            is_reply_to_agent, self._router.core, project, str(channel.id), ext_id
        )

    async def _join(self, channel: Any, author: Any, *, bare: bool) -> None:
        guild_id = channel.guild.id
        if (room := self._rooms.get(guild_id)) is not None:
            if room[0] != channel.id:
                await self._notify(channel, f"I am already listening in <#{room[0]}>.")
        elif any(member.id == author.id for member in channel.members):
            task = asyncio.create_task(self._listen(channel))
            self._rooms[guild_id] = (channel.id, task)
        elif bare:
            await self._notify(channel, "Join this voice channel, then mention me.")

    async def _listen(self, channel: Any) -> None:
        guild = channel.guild

        def deliver(clips: list[AudioClip]) -> None:
            if clips:
                self._bridge.call_soon(self._put_clips, channel, clips)

        try:
            try:
                from agentkit.chat._discord_voice_audio import (
                    EncryptedVoiceClient,
                    SpeechSink,
                )

                voice = await channel.connect(cls=EncryptedVoiceClient, self_mute=True)
            except Exception:
                logger.exception("Failed to join Discord voice channel %s", channel.id)
                await self._notify(channel, "I could not join this voice channel.")
                return
            await VoiceRoom(
                channel.id,
                voice,
                get_channel=guild.get_channel,
                segmenter=self._make_segmenter(),
                make_sink=lambda v, seg: SpeechSink(v, seg, self._accepts, deliver),
                on_clips=deliver,
                clock=self._clock,
            ).run()
        except Exception:
            logger.exception("Stopped listening in Discord channel %s", channel.id)
        finally:
            try:
                if (active := guild.voice_client) is not None:
                    await active.disconnect(force=True)
            finally:
                self._rooms.pop(guild.id, None)

    def _put_clips(self, channel: Any, clips: list[AudioClip]) -> None:
        for clip in clips:
            self._feed(channel).put(
                partial(ingest_clip, partial(self._ingest, channel), clip)
            )

    def _feed(self, channel: Any) -> ChannelFeed:
        if (feed := self._feeds.get(channel.id)) is None:
            feed = self._feeds[channel.id] = ChannelFeed(
                self._dispatch,
                partial(
                    self._notify, channel, "I could not pass this on to the agent."
                ),
            )
        return feed

    def _bound_router(self) -> Router:
        if self._router is None:
            raise RuntimeError("Discord voice adapter is not bound to a Router")
        return self._router

    def _dispatch(self, ingested: Ingested) -> None:
        self._bound_router().dispatch_ingested(ingested)

    def _ingest(self, channel: Any, text: str, **opts: Any) -> Ingested:
        return self._bound_router().ingest_message(
            channel_project(self._project, channel.guild.id, channel.id),
            str(channel.id),
            text,
            channel.name,
            title_fixed=True,
            **opts,
        )

    async def _notify(self, channel: Any, text: str) -> None:
        try:
            await channel.send(text)
        except Exception:
            logger.exception("Failed to write in Discord channel %s", channel.id)

    def _create_client(self) -> Any:
        return create_client(self._send_timeout)

    def run(self) -> None:
        asyncio.run(self._run_async())

    def stop(self) -> None:
        self._bridge.stop_client(self._shutdown)

    async def _shutdown(self) -> None:
        """Leave every voice channel, then deliver what was already heard."""
        tasks = [task for _, task in self._rooms.values()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.gather(
            *(feed.drain(self._send_timeout) for feed in self._feeds.values())
        )
        await self._chunks.wait_idle(timeout=self._send_timeout)

    async def _run_async(self) -> None:
        client = self._client_factory()
        wrap_http_timeout(client, self._send_timeout)
        client.on_message = self.handle_message
        self._rooms.clear()
        self._feeds.clear()
        loop = asyncio.get_running_loop()
        with contextlib.suppress(NotImplementedError, RuntimeError):
            for signum in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(signum, self.stop)
        async with client:
            self._bridge.attach(loop, client)
            self._typing.start_pending_on_loop()
            try:
                await client.start(self._token)
            finally:
                try:
                    await self._shutdown()
                finally:
                    self._bridge.attach(None, None)
                    await self._typing.aclose()


def cli_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Run the `agentkit chat discord-voice` bridge connecting voice channels to T3 Code."""
    from agentkit.chat._discord_voice_cli import run

    return run(argv)
