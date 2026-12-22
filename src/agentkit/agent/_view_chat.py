"""Texts that chat puts around a message, for the native session reader."""

from __future__ import annotations

from agentkit._markdown import literal_prefix

CHAT_COMMAND = "agentkit chat"
# Saved transcripts may predate the current chat templates.
_OLD_THREADS = "Other open threads in this project:"
_THREAD_LISTS = (
    literal_prefix("chat/prompts#threads") + literal_prefix("chat/prompts#thread"),
    _OLD_THREADS + "\n- [",
)
_CURRENT_HEADERS = (
    literal_prefix(f"chat/prompts#{key}")
    for key in ("threads", "history", "reset", "system", "reply")
)
_PREAMBLES = (
    *filter(None, _CURRENT_HEADERS),
    _OLD_THREADS,
    f"You are communicating through {CHAT_COMMAND}.",
    f"This message came from a chat thread via {CHAT_COMMAND}.",
    "Messages already in this thread:",
    "[Session rebuilt after reset.",
)
READER_TEMPLATES = {"thread_lists": _THREAD_LISTS, "preambles": _PREAMBLES}
