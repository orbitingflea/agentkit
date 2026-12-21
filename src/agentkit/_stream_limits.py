"""Shared bounded-tail stream limits used by session readers and helpers."""

from __future__ import annotations

STREAM_CHUNK_BYTES = 64 * 1024
DEFAULT_TAIL_MAX_BYTES = 2 * 1024 * 1024
DEFAULT_TAIL_MAX_ITEMS = 500
DEFAULT_MAX_LINE_BYTES = 512_000
