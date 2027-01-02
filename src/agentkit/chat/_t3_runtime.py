"""T3 Code `Runtime` implementation over WebSocket RPC."""

from __future__ import annotations

import logging
import threading
import unicodedata
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from agentkit.chat._attachments import Attachment
from agentkit.chat._bounded import BoundedDict
from agentkit.chat._t3_client import T3Client, live_thread, rpc
from agentkit.chat._t3_failures import is_int_seq
from agentkit.chat._types import SessionInvalidError
from agentkit.chat._validate import check_str, positive_int, require_str
from agentkit.chat._voice_part import VoicePart

if TYPE_CHECKING:
    from agentkit.chat._t3_voice import T3Voice

# Matches JavaScript's String.prototype.trim() (WhiteSpace + LineTerminator).
_JS_WHITESPACE = (
    " \t\r\n\v\f\xa0\ufeff\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)
_SENT_PARTS_CAP = 4096
logger = logging.getLogger("agentkit.chat.t3code")


def _earlier_part_ids(messages: Sequence[Any], utterance_id: str) -> tuple[str, ...]:
    ids: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        msg_id = message.get("id")
        context = message.get("context")
        records = context.get("records") if isinstance(context, dict) else None
        if not isinstance(msg_id, str) or not msg_id or not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, dict) or record.get("kind") != "fork-live-voice":
                continue
            payload = record.get("payload")
            if (
                not isinstance(payload, dict)
                or payload.get("utteranceId") != utterance_id
                or payload.get("chunkRole") != "preliminary"
            ):
                continue
            preceding = payload.get("precedingMessageIds")
            if isinstance(preceding, list):
                for prev in preceding:
                    if isinstance(prev, str) and prev:
                        ids.append(prev)
            ids.append(msg_id)
    return tuple(dict.fromkeys(ids))


def _voice_context(part: VoicePart | None, earlier: Sequence[str]) -> dict[str, Any]:
    """Mark a message as meeting speech.

    T3 Code then lets its fast agent hear it too and tells the agents to answer with
    `voice_speak`. After a preliminary `part` they only prepare until the rest arrives.
    `earlier` are the T3 ids of the parts sent before, in the order they were spoken.
    """
    payload: dict[str, Any] = {"replyMode": "spoken", "surface": "meeting"}
    if part is not None:
        payload |= {"chunkRole": part.role, "utteranceId": part.utterance_id}
        if earlier:
            payload["precedingMessageIds"] = list(earlier)
    record = {
        "version": 1,
        "contextId": "fork_live_voice",
        "kind": "fork-live-voice",
        "label": "Live voice",
        "payload": payload,
    }
    return {"version": 1, "records": [record]}


def _has_message_id(messages: list[Any], message_id: str) -> bool:
    return any(
        isinstance(message, dict) and message.get("id") == message_id
        for message in messages
    )


def _has_any(messages: list[Any], prompts: Sequence[str]) -> bool:
    # A thread bound with T3 history never saw the system prompt; T3 returns
    # only a recent window, so long threads may see the hint again.
    return any(
        isinstance(message, dict)
        and isinstance(text := message.get("text"), str)
        and any(prompt and prompt in text for prompt in prompts)
        for message in messages
    )


class T3Runtime:
    """Dispatch-and-return `Runtime` backed by T3 Code threads over WebSocket RPC."""

    max_file_bytes = 10 * 1024 * 1024
    max_turn_files = 100
    async_turns = True
    takes_voice_parts = True

    def __init__(
        self,
        *,
        base_url: str,
        project_id: str | None = None,
        provider: str = "",
        model: str = "",
        token: str = "",
        model_options: Mapping[str, str | bool] | None = None,
        runtime_mode: str = "full-access",
        interaction_mode: str = "default",
        title_prefix: str = "agentkit-chat",
        timeout: float = 30.0,
        system_prompt: str = "",
        reply_hint: str = "",
        retry_delays: Sequence[float] = (1.0, 3.0, 6.0),
        tags: Sequence[str] = (),
        hidden: bool = True,
        prompt_cache_cap: int = 4096,
    ) -> None:
        self._client = T3Client(
            base_url=base_url,
            token=token,
            timeout=timeout,
            retry_delays=retry_delays,
        )
        cap = positive_int(prompt_cache_cap, "prompt_cache_cap")
        # Without `project_id` the runtime only attaches to existing T3 threads.
        strict = project_id is not None
        self._project_id = (
            None if project_id is None else require_str(project_id, "project_id")
        )
        self._runtime_mode = check_str(runtime_mode, "runtime_mode")
        self._interaction_mode = check_str(interaction_mode, "interaction_mode")
        self._title_prefix = check_str(title_prefix, "title_prefix")
        if isinstance(tags, (str, bytes)) or not isinstance(tags, Sequence):
            raise TypeError("tags must be a sequence of strings")
        stripped = [check_str(tag, "tags").strip(_JS_WHITESPACE) for tag in tags]
        for tag in stripped:
            # Matches T3 Code's ThreadTag: JS-trimmed, 1..64 UTF-16 units, no Cc.
            if not tag or len(tag.encode("utf-16-le")) // 2 > 64:
                raise ValueError("tags must be 1 to 64 UTF-16 code units")
            if any(unicodedata.category(ch) == "Cc" for ch in tag):
                raise ValueError("tags must not contain control characters")
        self._tags = tuple(dict.fromkeys(stripped))
        if not isinstance(hidden, bool):
            raise TypeError("hidden must be a boolean")
        self._hidden = hidden
        self._system_prompt = check_str(system_prompt, "system_prompt")
        self._reply_hint = check_str(reply_hint, "reply_hint")
        self._model_selection: dict[str, Any] = {
            "instanceId": require_str(provider, "provider", non_empty=strict),
            "model": require_str(model, "model", non_empty=strict),
        }
        if model_options:
            self._model_selection["options"] = [
                {"id": key, "value": value} for key, value in model_options.items()
            ]
        self._lock = threading.Lock()
        self._pending_prompts: BoundedDict[str, str] = BoundedDict(cap)
        self._sent_prompts: BoundedDict[str, str] = BoundedDict(cap)
        self._sent_parts: BoundedDict[tuple[str, str], tuple[str, ...]] = BoundedDict(
            _SENT_PARTS_CAP
        )
        self._watchers: set[object] = set()
        self._voice: T3Voice | None = None
        self._observed_snapshot_seq: int | None = None
        self._observed_thread_seq: BoundedDict[str, int] = BoundedDict(cap)
        self._pending_dispatches: BoundedDict[str, int] = BoundedDict(cap)

    @property
    def client(self) -> T3Client:
        """Underlying T3 HTTP/WebSocket transport client."""
        return self._client

    def close(self) -> None:
        """Abort in-flight T3 requests and reject new ones."""
        self._client.close()

    @property
    def can_start(self) -> bool:
        """Return whether this runtime is configured to create new T3 threads."""
        return self._project_id is not None

    def start(self, system_prompt: str) -> str:
        if self._project_id is None:
            raise RuntimeError(
                "T3Runtime cannot start new threads without project_id, provider, "
                "and model"
            )
        thread_id = str(uuid.uuid4())
        short_id = thread_id[:8]
        title = f"{self._title_prefix} {short_id}" if self._title_prefix else short_id
        command: dict[str, Any] = {
            "type": "thread.create",
            "commandId": str(uuid.uuid4()),
            "threadId": thread_id,
            "projectId": self._project_id,
            "title": title,
            "modelSelection": self._model_selection,
            "runtimeMode": self._runtime_mode,
            "interactionMode": self._interaction_mode,
            "branch": None,
            "worktreePath": None,
            "createdBy": "user",
            "creationSource": "web",
        }
        if self._hidden:
            command["hidden"] = True
        tag_commands = [
            {
                "type": "thread.tag.set",
                "commandId": str(uuid.uuid4()),
                "threadId": thread_id,
                "tag": tag,
                "tagged": True,
            }
            for tag in self._tags
        ]

        created = False
        next_tag = 0

        def attempt(deadline: float) -> None:
            nonlocal created, next_tag
            with self._client.connect(deadline) as ws:
                if not created:
                    rpc(ws, "orchestration.dispatchCommand", command, deadline)
                    created = True
                while next_tag < len(tag_commands):
                    rpc(
                        ws,
                        "orchestration.dispatchCommand",
                        tag_commands[next_tag],
                        deadline,
                    )
                    next_tag += 1

        try:
            self._client.with_retries(attempt)
        except RuntimeError as exc:
            if not created:
                raise
            logger.warning(
                "T3 thread %s created, but setting tags failed: %s", thread_id, exc
            )
        if system_prompt:
            with self._lock:
                self._pending_prompts[thread_id] = system_prompt
        return thread_id

    def turn(
        self,
        session_id: str,
        input_text: str,
        env: Mapping[str, str],
        files: Sequence[Attachment] = (),
        voice_part: VoicePart | None = None,
    ) -> None:
        # Retries reuse both ids so T3 replays the first receipt instead of
        # delivering the message twice.
        command_id = str(uuid.uuid4())
        message_id = str(uuid.uuid4())
        with self._lock:
            pending = self._pending_prompts.get(session_id, "")
            sent = self._sent_prompts.get(session_id, "")
            voice = self._voice
        initial_target = voice.target(session_id) if voice is not None else None
        attachments = [self._client.upload(file) for file in files]
        chat_thread_id = (
            voice.join(session_id, initial_target)
            if voice is not None and initial_target is not None
            else None
        )
        # Without a voice call the agent answers with `post`, which has its own prompt.
        plain_first, plain_later = self._system_prompt or pending, self._reply_hint
        plain_known = (self._system_prompt, sent, plain_later)
        earlier_parts = self._earlier_parts(session_id, voice_part)
        dispatched_command: dict[str, Any] | None = None
        dispatched_system_prompt = ""
        dispatched_earlier: tuple[str, ...] = ()
        used_voice = False
        finish_voice: Callable[[bool], None] | None = None
        accepted = False

        def attempt(deadline: float) -> None:
            nonlocal dispatched_command, dispatched_system_prompt, dispatched_earlier
            nonlocal used_voice, finish_voice, accepted
            with self._client.connect(deadline) as ws:
                _, messages = live_thread(ws, session_id, deadline)
                if (
                    dispatched_command is not None
                    and used_voice
                    and not _has_message_id(messages, message_id)
                    and (
                        voice is None
                        or chat_thread_id is None
                        or not voice.is_active(session_id, chat_thread_id)
                    )
                ):
                    if finish_voice is not None:
                        finish_voice(False)
                        finish_voice = None
                    dispatched_command = None
                    dispatched_earlier = ()
                if dispatched_command is None:
                    finish_voice = (
                        voice.begin_dispatch(session_id, chat_thread_id)
                        if voice is not None and chat_thread_id is not None
                        else None
                    )
                    used_voice = finish_voice is not None
                    first, later, known = (
                        (voice.prompt, voice.prompt, (voice.prompt,))
                        if used_voice and voice is not None
                        else (plain_first, plain_later, plain_known)
                    )
                    # An empty T3 history means the agent has not seen the system
                    # prompt yet; explicit runtime prompt overrides Core's default.
                    prompt = "" if messages else first
                    dispatched_system_prompt = (
                        prompt if not used_voice and "--after" in prompt else ""
                    )
                    if messages and later and not _has_any(messages, known):
                        prompt = later
                    text = f"{prompt}\n\n{input_text}" if prompt else input_text
                    command: dict[str, Any] = {
                        "type": "message.dispatch",
                        "commandId": command_id,
                        "threadId": session_id,
                        "messageId": message_id,
                        "text": text,
                        "attachments": attachments,
                        "dispatchMode": {"type": "start_immediately"},
                        "deliveryIntent": "auto",
                        "createdBy": "user",
                        "creationSource": "web",
                    }
                    if used_voice:
                        recovered = (
                            _earlier_part_ids(messages, voice_part.utterance_id)
                            if voice_part is not None
                            else ()
                        )
                        combined = tuple(
                            pid
                            for pid in dict.fromkeys((*recovered, *earlier_parts))
                            if pid != message_id
                        )
                        dispatched_earlier = combined
                        command["context"] = _voice_context(voice_part, combined)
                    else:
                        dispatched_earlier = ()
                    dispatched_command = command
                result = rpc(
                    ws, "orchestration.dispatchCommand", dispatched_command, deadline
                )
                accepted = True
                if dispatched_system_prompt:
                    with self._lock:
                        self._sent_prompts[session_id] = dispatched_system_prompt
                if isinstance(result, dict) and is_int_seq(
                    seq := result.get("sequence")
                ):
                    self._record_dispatch(session_id, seq)

        try:
            self._client.with_retries(attempt)
        except SessionInvalidError:
            self._drop_pending(session_id)
            with self._lock:
                self._sent_prompts.pop(session_id, None)
                self._pending_dispatches.pop(session_id, None)
            raise
        finally:
            if finish_voice is not None:
                finish_voice(accepted)
        self._drop_pending(session_id)
        if used_voice and voice_part is not None:
            self._note_part(session_id, voice_part, message_id, dispatched_earlier)

    def attach_voice(self, voice: T3Voice) -> None:
        """Send later turns as voice whenever `voice` can join the thread's call."""
        with self._lock:
            self._voice = voice

    def detach_voice(self, voice: T3Voice) -> None:
        with self._lock:
            if self._voice is voice:
                self._voice = None

    def attach_watcher(
        self, watcher: object, *, observed_seq: int | None = None
    ) -> None:
        """Register a live shell watcher and optionally advance the observed floor."""
        with self._lock:
            self._watchers.add(watcher)
            if observed_seq is not None:
                self._advance_snapshot_locked(observed_seq)

    def detach_watcher(self, watcher: object) -> None:
        """Unregister a watcher and clear pending handoff state when none remain."""
        with self._lock:
            self._watchers.discard(watcher)
            if not self._watchers:
                self._pending_dispatches.clear()
                self._observed_thread_seq.clear()
                self._observed_snapshot_seq = None

    def note_shell_snapshot(self, sequence: int) -> None:
        """Record that a shell snapshot through `sequence` has been applied."""
        with self._lock:
            if self._watchers:
                self._advance_snapshot_locked(sequence)

    def note_shell_thread(self, session_id: str, sequence: int) -> None:
        """Record that a shell update for `session_id` at `sequence` has been applied."""
        with self._lock:
            if not self._watchers:
                return
            obs = self._observed_seq_locked(session_id)
            if obs is None or sequence > obs:
                self._observed_thread_seq[session_id] = sequence
            pending = self._pending_dispatches.get(session_id)
            if pending is not None and pending <= sequence:
                self._pending_dispatches.pop(session_id, None)

    def has_pending_turn(self, session_id: str) -> bool:
        """Return whether a dispatched turn awaits its matching shell watcher event."""
        with self._lock:
            return bool(self._watchers) and session_id in self._pending_dispatches

    def validate_session(self, session_id: str) -> None:
        """Raise unless `session_id` is a live T3 thread allowed by this runtime's mode."""
        require_str(session_id, "session_id")

        def attempt(deadline: float) -> None:
            with self._client.connect(deadline) as ws:
                thread, _ = live_thread(ws, session_id, deadline)
            mode = thread.get("runtimeMode")
            if self._runtime_mode != "full-access" and mode != self._runtime_mode:
                raise ValueError(
                    f"Cannot bind T3 thread {session_id} with runtimeMode={mode!r} "
                    f"to a bridge configured with runtime_mode={self._runtime_mode!r}"
                )

        self._client.with_retries(attempt)

    def _earlier_parts(
        self, session_id: str, part: VoicePart | None
    ) -> tuple[str, ...]:
        if part is None:
            return ()
        with self._lock:
            return self._sent_parts.get((session_id, part.utterance_id), ())

    def _note_part(
        self,
        session_id: str,
        part: VoicePart,
        message_id: str,
        earlier: Sequence[str] = (),
    ) -> None:
        key = (session_id, part.utterance_id)
        with self._lock:
            if part.role == "final":
                self._sent_parts.pop(key, None)
            else:
                self._sent_parts[key] = tuple(
                    dict.fromkeys(
                        (*earlier, *self._sent_parts.get(key, ()), message_id)
                    )
                )

    def _drop_pending(self, session_id: str) -> None:
        with self._lock:
            self._pending_prompts.pop(session_id, None)

    def _observed_seq_locked(self, session_id: str) -> int | None:
        thread_seq = self._observed_thread_seq.get(session_id)
        if self._observed_snapshot_seq is None:
            return thread_seq
        if thread_seq is None:
            return self._observed_snapshot_seq
        return max(self._observed_snapshot_seq, thread_seq)

    def _advance_snapshot_locked(self, sequence: int) -> None:
        if (
            self._observed_snapshot_seq is None
            or sequence > self._observed_snapshot_seq
        ):
            self._observed_snapshot_seq = sequence
        floor = self._observed_snapshot_seq
        for sid in [s for s, seq in self._pending_dispatches.items() if seq <= floor]:
            del self._pending_dispatches[sid]
        for sid in [s for s, seq in self._observed_thread_seq.items() if seq <= floor]:
            del self._observed_thread_seq[sid]

    def _record_dispatch(self, session_id: str, sequence: int) -> None:
        with self._lock:
            if not self._watchers:
                return
            obs = self._observed_seq_locked(session_id)
            if obs is not None and sequence <= obs:
                return
            prev = self._pending_dispatches.get(session_id)
            if prev is None or sequence > prev:
                self._pending_dispatches[session_id] = sequence
