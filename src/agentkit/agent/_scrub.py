# Thread-safe best-effort masking of literal secret values in text and bytes.

from __future__ import annotations

import json
import threading
from collections.abc import Iterable
from typing import NamedTuple

MIN_SECRET_LEN = 8


class _ScrubCache(NamedTuple):
    text_pairs: tuple[tuple[str, str], ...]
    min_text_len: int
    byte_pairs: tuple[tuple[bytes, bytes], ...]
    min_byte_len: int


_EMPTY_CACHE = _ScrubCache((), 0, (), 0)


def _secret_forms(secret: str) -> set[str]:
    # The literal value plus its JSON string escapes, as CLIs log it both ways.
    return {
        secret,
        json.dumps(secret, ensure_ascii=True)[1:-1],
        json.dumps(secret, ensure_ascii=False)[1:-1],
    }


class SecretScrubber:
    """Thread-safe best-effort masker for secret strings of at least 8 characters."""

    def __init__(self, initial: Iterable[str] = ()) -> None:
        self._lock = threading.Lock()
        self._secrets: set[str] = set()
        self._text_forms: set[str] = set()
        self._byte_forms: set[bytes] = set()
        self._cache: _ScrubCache = _EMPTY_CACHE
        self.add(initial)

    def add(self, values: Iterable[str]) -> None:
        """Register secret strings (shorter than 8 characters are ignored)."""
        if isinstance(values, (str, bytes)):
            raise TypeError("SecretScrubber.add takes an iterable of str, not a str")
        # Materialize outside the lock so a re-entrant generator cannot deadlock.
        items = [v for v in values if isinstance(v, str) and len(v) >= MIN_SECRET_LEN]
        if not items:
            return
        with self._lock:
            new_secrets = set(items) - self._secrets
            if not new_secrets:
                return
            self._secrets.update(new_secrets)
            new_forms = {
                form for secret in new_secrets for form in _secret_forms(secret)
            } - self._text_forms
            if not new_forms:
                return
            self._text_forms.update(new_forms)
            self._byte_forms.update(
                form.encode("utf-8", "surrogatepass") for form in new_forms
            )
            text_pairs = tuple(
                (form, "*" * len(form))
                for form in sorted(self._text_forms, key=len, reverse=True)
            )
            byte_pairs = tuple(
                (raw, b"*" * len(raw))
                for raw in sorted(self._byte_forms, key=len, reverse=True)
            )
            self._cache = _ScrubCache(
                text_pairs=text_pairs,
                min_text_len=len(text_pairs[-1][0]),
                byte_pairs=byte_pairs,
                min_byte_len=len(byte_pairs[-1][0]),
            )

    def _forms(self) -> set[str]:
        with self._lock:
            return set(self._text_forms)

    # Longest first, so a secret that contains another is masked whole.
    def scrub_text(self, text: str) -> str:
        """Replace literal and JSON-escaped forms of registered secrets with asterisks."""
        cache = self._cache
        if not cache.text_pairs or len(text) < cache.min_text_len:
            return text
        for form, mask in cache.text_pairs:
            text = text.replace(form, mask)
        return text

    def scrub_bytes(self, data: bytes) -> bytes:
        """Replace UTF-8 literal and JSON-escaped forms of registered secrets with asterisks."""
        cache = self._cache
        if not cache.byte_pairs or len(data) < cache.min_byte_len:
            return data
        for raw, mask in cache.byte_pairs:
            data = data.replace(raw, mask)
        return data
