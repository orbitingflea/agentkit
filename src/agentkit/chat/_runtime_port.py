"""Runtime boundary wrapper: capability resolution and session ID checks."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from agentkit.chat._attachments import Attachment
from agentkit.chat._types import AttachmentRejected, Runtime
from agentkit.chat._voice_part import VoicePart

logger = logging.getLogger(__name__)


class RuntimePort:
    """Router's boundary to a `Runtime` and its optional capabilities."""

    def __init__(self, runtime: Runtime) -> None:
        self._runtime: Any = runtime
        self.max_file_bytes: int = getattr(runtime, "max_file_bytes", 0)
        self.max_turn_files: int = getattr(runtime, "max_turn_files", 0)
        self.async_turns: bool = getattr(runtime, "async_turns", False)
        self._takes_voice_parts = getattr(runtime, "takes_voice_parts", False)
        fn = getattr(runtime, "has_pending_turn", None)
        self._has_pending_turn: Callable[[str], object] | None = (
            fn if callable(fn) else None
        )

    @property
    def can_start(self) -> bool:
        return bool(getattr(self._runtime, "can_start", True))

    @property
    def tracks_pending_turns(self) -> bool:
        return self._has_pending_turn is not None

    def has_pending_turn(self, sid: str) -> bool:
        return bool(self._has_pending_turn(sid)) if self._has_pending_turn else False

    def start(self, system_prompt: str) -> str:
        """Start a session and return its validated ID."""
        sid = self._runtime.start(system_prompt)
        if not isinstance(sid, str) or not sid:
            raise ValueError("Runtime.start must return a non-empty string session_id")
        return sid

    def discard(self, sid: str) -> None:
        """Invoke optional `runtime.discard`, logging and suppressing its errors."""
        if callable(fn := getattr(self._runtime, "discard", None)):
            try:
                fn(sid)
            except Exception:
                logger.warning(
                    "Discarding unused session %s failed", sid, exc_info=True
                )

    def check_files(self, files: Sequence[Attachment]) -> None:
        """Raise unless the runtime can take every one of `files`."""
        if files and not self.max_file_bytes:
            raise AttachmentRejected("Runtime does not support file attachments")
        if self.max_turn_files and len(files) > self.max_turn_files:
            raise AttachmentRejected(
                f"Cannot attach {len(files)} files: runtime accepts at most "
                f"{self.max_turn_files} files per turn"
            )
        for name, fp in files:
            if not 0 < os.fstat(fp.fileno()).st_size <= self.max_file_bytes:
                raise AttachmentRejected(
                    f"Cannot attach {name!r}: size must be 1 to "
                    f"{self.max_file_bytes} bytes"
                )

    def turn(
        self,
        sid: str,
        prompt: str,
        env: Mapping[str, str],
        files: Sequence[Attachment],
        voice_part: VoicePart | None = None,
    ) -> None:
        """Run one turn, passing `files` and `voice_part` only when there are any."""
        kwargs: dict[str, Any] = {"files": files} if files else {}
        if voice_part is not None and self._takes_voice_parts:
            kwargs["voice_part"] = voice_part
        self._runtime.turn(sid, prompt, env, **kwargs)
