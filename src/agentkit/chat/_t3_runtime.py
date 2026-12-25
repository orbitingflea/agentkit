"""T3 Code `Runtime` implementation over WebSocket RPC."""

from __future__ import annotations

import logging
import sys
import threading
import unicodedata
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from agentkit.chat._attachments import Attachment
from agentkit.chat._bounded import BoundedDict
from agentkit.chat._t3_client import T3Client, _require_str, live_thread, rpc
from agentkit.chat._types import SessionInvalidError
from agentkit.chat._validate import positive_int

# Matches JavaScript's String.prototype.trim() (WhiteSpace + LineTerminator).
_JS_WHITESPACE = (
    " \t\r\n\v\f\xa0\ufeff\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)
_PROMPTS_CAP = 4096
logger = logging.getLogger("agentkit.chat.t3code")


class T3Runtime:
    """Dispatch-and-return `Runtime` backed by T3 Code threads over WebSocket RPC."""

    max_file_bytes = 50 * 1024 * 1024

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
        prompt_cache_cap: int | None = None,
    ) -> None:
        self._client = T3Client(
            base_url=base_url,
            token=token,
            timeout=timeout,
            retry_delays=retry_delays,
        )
        pending_cap = (
            _PROMPTS_CAP
            if prompt_cache_cap is None
            else positive_int(prompt_cache_cap, "prompt_cache_cap")
        )
        sent_cap = (
            _default_sent_prompts_cap() if prompt_cache_cap is None else pending_cap
        )
        # Without `project_id` the runtime only attaches to existing T3 threads.
        strict = project_id is not None
        self._project_id = (
            None
            if project_id is None
            else _require_str(project_id, "project_id", non_empty=True)
        )
        self._runtime_mode = _require_str(runtime_mode, "runtime_mode")
        self._interaction_mode = _require_str(interaction_mode, "interaction_mode")
        self._title_prefix = _require_str(title_prefix, "title_prefix")
        if isinstance(tags, (str, bytes)) or not isinstance(tags, Sequence):
            raise TypeError("tags must be a sequence of strings")
        stripped = [_require_str(tag, "tags").strip(_JS_WHITESPACE) for tag in tags]
        for tag in stripped:
            # Matches T3 Code's ThreadTag: JS-trimmed, 1..64 UTF-16 units, no Cc.
            if not tag or len(tag.encode("utf-16-le")) // 2 > 64:
                raise ValueError("tags must be 1 to 64 UTF-16 code units")
            if any(unicodedata.category(ch) == "Cc" for ch in tag):
                raise ValueError("tags must not contain control characters")
        self._tags = tuple(dict.fromkeys(stripped))
        self._system_prompt = _require_str(system_prompt, "system_prompt")
        self._reply_hint = _require_str(reply_hint, "reply_hint")
        self._model_selection: dict[str, Any] = {
            "instanceId": _require_str(provider, "provider", non_empty=strict),
            "model": _require_str(model, "model", non_empty=strict),
        }
        if model_options:
            self._model_selection["options"] = [
                {"id": key, "value": value} for key, value in model_options.items()
            ]
        self._lock = threading.Lock()
        self._pending_prompts: BoundedDict[str, str] = BoundedDict(pending_cap)
        self._sent_prompts: BoundedDict[str, str] = BoundedDict(sent_cap)

    @property
    def client(self) -> T3Client:
        """Underlying T3 HTTP/WebSocket transport client."""
        return self._client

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
        command = {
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
    ) -> None:
        with self._lock:
            pending = self._pending_prompts.get(session_id, "")
        # Retries reuse both ids so T3 replays the first receipt instead of
        # delivering the message twice.
        command_id = str(uuid.uuid4())
        message_id = str(uuid.uuid4())
        uploaded: list[dict[str, Any]] = []

        def attempt(deadline: float) -> None:
            with self._client.connect(deadline) as ws:
                _, messages = live_thread(ws, session_id, deadline)
                # An empty T3 history means the agent has not seen the system
                # prompt yet; explicit runtime prompt overrides Core's default.
                prompt = "" if messages else (self._system_prompt or pending)
                sent_system_prompt = prompt if prompt and "--after" in prompt else ""
                if (
                    not prompt
                    and messages
                    and self._needs_reply_hint(session_id, messages)
                ):
                    prompt = self._reply_hint
                text = f"{prompt}\n\n{input_text}" if prompt else input_text
                for file in files[len(uploaded) :]:
                    uploaded.append(self._client.upload(ws, file, deadline))
                command = {
                    "type": "message.dispatch",
                    "commandId": command_id,
                    "threadId": session_id,
                    "messageId": message_id,
                    "text": text,
                    "attachments": uploaded,
                    "dispatchMode": {"type": "start_immediately"},
                    "deliveryIntent": "auto",
                    "createdBy": "user",
                    "creationSource": "web",
                }
                rpc(ws, "orchestration.dispatchCommand", command, deadline)
                if sent_system_prompt:
                    with self._lock:
                        self._sent_prompts[session_id] = sent_system_prompt

        try:
            self._client.with_retries(attempt)
        except SessionInvalidError:
            self._drop_pending(session_id)
            with self._lock:
                self._sent_prompts.pop(session_id, None)
            raise
        self._drop_pending(session_id)

    def validate_session(self, session_id: str) -> None:
        """Raise unless `session_id` is a live T3 thread allowed by this runtime's mode."""
        _require_str(session_id, "session_id", non_empty=True)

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

    def _needs_reply_hint(self, session_id: str, messages: list[Any]) -> bool:
        # A thread bound with T3 history never saw the system prompt; T3 returns
        # only a recent window, so long threads may see the hint again.
        with self._lock:
            sent = self._sent_prompts.get(session_id, "")
        markers = [m for m in (self._system_prompt, sent, self._reply_hint) if m]
        return bool(self._reply_hint) and not any(
            isinstance(message, dict)
            and isinstance(text := message.get("text"), str)
            and any(marker in text for marker in markers)
            for message in messages
        )

    def _drop_pending(self, session_id: str) -> None:
        with self._lock:
            self._pending_prompts.pop(session_id, None)


def _default_sent_prompts_cap() -> int:
    facade = sys.modules.get("agentkit.chat.t3code")
    return positive_int(
        getattr(facade, "_SENT_PROMPTS_CAP", _PROMPTS_CAP), "_SENT_PROMPTS_CAP"
    )
