"""Prompt builder, response parser, and subprocess title generator for `agentkit.chat.autotitle`."""

from __future__ import annotations

import subprocess
import tempfile
import threading
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from agentkit.chat._subprocess import kill_process_tree
from agentkit.chat._types import Message
from agentkit.chat._validate import positive_int, seconds


@dataclass(frozen=True, slots=True)
class SetTitle:
    """Generator produced a new title to commit."""

    title: str


@dataclass(frozen=True, slots=True)
class KeepTitle:
    """Generator explicitly confirmed the current title (`UNCHANGED`)."""


@dataclass(frozen=True, slots=True)
class NoResult:
    """Generator produced no usable title (empty, stopped, or parse failure)."""


TitleOutcome = SetTitle | KeepTitle | NoResult

_DEFAULT_MAX_TITLE_CHARS = 24
_INITIAL_PROMPT = (
    "Write a compact sidebar label for this chat thread, matching the conversation's main language.\n"
    "Rules:\n"
    "- Output ONLY the title on a single line (no quotes, no markdown, no emoji prefix, no explanation).\n"
    "- Keep it ultra-brief: 2 to 4 words, or 4 to 8 Chinese characters, max {max_title_chars} half-width units (each Chinese or full-width character counts as 2).\n"
    "- Name only the core topic; drop filler verbs and extra details.\n"
    "- If the current title is already a clear, accurate short label, output UNCHANGED.\n\n"
    "Current title: {current_title}\n\n"
    "Conversation:\n{transcript}\n"
)
_REFINE_PROMPT = (
    "Review the current title of this chat thread against the conversation and update it only if the topic has clearly shifted or clarified.\n"
    "Rules:\n"
    "- Match the conversation's main language.\n"
    "- If the current title still summarizes the thread well, output UNCHANGED.\n"
    "- Otherwise output ONLY the new compact sidebar label on a single line (no quotes, no markdown, no emoji prefix, no explanation).\n"
    "- Keep it ultra-brief: 2 to 4 words, or 4 to 8 Chinese characters, max {max_title_chars} half-width units (each Chinese or full-width character counts as 2).\n"
    "- Name only the core topic; drop filler verbs and extra details.\n\n"
    "Current title: {current_title}\n\n"
    "Conversation:\n{transcript}\n"
)
_WRAPPERS = ('""', "''", "``", "“”", "「」", "《》")
_POLL_STEP = 0.1


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(limit - 1, 0)].rstrip() + "…" if limit > 0 else ""


def _char_width(ch: str) -> int:
    if unicodedata.category(ch) in ("Mn", "Me"):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _clip_width(text: str, max_width: int) -> str:
    width = 0
    for index, ch in enumerate(text):
        width += _char_width(ch)
        if width > max_width:
            return text[:index].rstrip()
    return text.rstrip()


def _format_message(msg: Message) -> str:
    parts = [" ".join(msg.text.split())]
    parts.extend(f"[attachment] {' '.join(name.split())}" for name in msg.files)
    return f"{msg.role}: {' '.join(part for part in parts if part)}"


def _fit_lines(lines: list[str], max_chars: int) -> str:
    def size(cap: int) -> int:
        return sum(min(len(line), cap) for line in lines) + len(lines) - 1

    # Largest per-line cap that fits, so short lines keep their full text.
    lo, hi = 1, max((len(line) for line in lines), default=1)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if size(mid) <= max_chars:
            lo = mid
        else:
            hi = mid - 1
    return _clip("\n".join(_clip(line, lo) for line in lines), max_chars)


def build_title_prompt(
    current_title: str,
    messages: Sequence[Message],
    *,
    is_initial: bool,
    max_messages: int = 20,
    max_chars: int = 4000,
    max_title_chars: int = _DEFAULT_MAX_TITLE_CHARS,
) -> str:
    """Build a bounded title prompt from the recent messages of a thread."""
    positive_int(max_messages, "max_messages")
    positive_int(max_chars, "max_chars")
    positive_int(max_title_chars, "max_title_chars")
    lines = [_format_message(msg) for msg in list(messages)[-max_messages:]]
    transcript = _fit_lines(lines, max_chars) if lines else "(empty)"
    template = _INITIAL_PROMPT if is_initial else _REFINE_PROMPT
    return template.format(
        current_title=" ".join(current_title.split()),
        transcript=transcript,
        max_title_chars=max_title_chars,
    )


def parse_generated_title(
    raw: str, *, max_chars: int = _DEFAULT_MAX_TITLE_CHARS
) -> TitleOutcome:
    """Parse raw generator stdout into `SetTitle`, `KeepTitle`, or `NoResult`."""
    positive_int(max_chars, "max_chars")
    line = next((item.strip() for item in raw.splitlines() if item.strip()), "")
    while len(line) >= 2 and line[0] + line[-1] in _WRAPPERS:
        inner = line[1:-1]
        if line[-1] in inner:
            break
        line = inner.strip()
    line = " ".join(line.split())
    if not line:
        return NoResult()
    if line.upper() == "UNCHANGED":
        return KeepTitle()
    clipped = _clip_width(line, max_chars)
    return SetTitle(clipped) if clipped else NoResult()


class CommandTitleGenerator:
    """Generate short thread titles by piping the prompt to a local CLI command."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        timeout: float = 30.0,
        cwd: str | Path | None = None,
        max_title_chars: int = _DEFAULT_MAX_TITLE_CHARS,
    ) -> None:
        if (
            isinstance(command, (str, bytes))
            or not isinstance(command, Sequence)
            or not command
            or not all(isinstance(part, str) and part for part in command)
        ):
            raise TypeError("command must be a non-empty sequence of non-empty strings")
        self._command = tuple(command)
        self._timeout = seconds(timeout, "timeout", allow_zero=False)
        self._cwd = cwd
        self._max_title_chars = positive_int(max_title_chars, "max_title_chars")

    def __call__(
        self,
        current_title: str,
        messages: Sequence[Message],
        is_initial: bool,
        *,
        stop_event: threading.Event | None = None,
    ) -> TitleOutcome:
        prompt = build_title_prompt(
            current_title,
            messages,
            is_initial=is_initial,
            max_title_chars=self._max_title_chars,
        )
        stdout = self._run(prompt, stop_event)
        if stdout is None:
            return NoResult()
        return parse_generated_title(stdout, max_chars=self._max_title_chars)

    def _run(self, prompt: str, stop_event: threading.Event | None) -> str | None:
        deadline = time.monotonic() + self._timeout
        # Its own session lets a stop kill the whole process tree.
        proc = subprocess.Popen(
            list(self._command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(self._cwd or tempfile.gettempdir()),
            start_new_session=True,
        )
        pending: str | None = prompt
        stdout = stderr = ""
        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(
                        f"title command timed out after {self._timeout:g}s"
                    )
                try:
                    stdout, stderr = proc.communicate(
                        pending, timeout=min(remaining, _POLL_STEP)
                    )
                    break
                except subprocess.TimeoutExpired:
                    pending = None
        finally:
            if proc.returncode is None:
                kill_process_tree(proc)
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None and not pipe.closed:
                    pipe.close()
        if proc.returncode != 0:
            detail = " ".join((stderr or stdout or "").split())
            raise RuntimeError(
                f"title command exited {proc.returncode}: {_clip(detail, 200)}"
            )
        return stdout
