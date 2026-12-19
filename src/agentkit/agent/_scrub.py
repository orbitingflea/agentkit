# Thread-safe best-effort masking of literal secret values in text and bytes.

from __future__ import annotations

import json
import threading
from collections.abc import Iterable

MIN_SECRET_LEN = 8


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
        self.add(initial)

    def add(self, values: Iterable[str]) -> None:
        """Register secret strings (shorter than 8 characters are ignored)."""
        if isinstance(values, (str, bytes)):
            raise TypeError("SecretScrubber.add takes an iterable of str, not a str")
        # Materialize outside the lock so a re-entrant generator cannot deadlock.
        items = [v for v in values if isinstance(v, str) and len(v) >= MIN_SECRET_LEN]
        with self._lock:
            self._secrets.update(items)

    def _forms(self) -> set[str]:
        with self._lock:
            return {form for secret in self._secrets for form in _secret_forms(secret)}

    # Longest first, so a secret that contains another is masked whole.
    def scrub_text(self, text: str) -> str:
        """Replace literal and JSON-escaped forms of registered secrets with asterisks."""
        for form in sorted(self._forms(), key=len, reverse=True):
            text = text.replace(form, "*" * len(form))
        return text

    def scrub_bytes(self, data: bytes) -> bytes:
        """Replace UTF-8 literal and JSON-escaped forms of registered secrets with asterisks."""
        raws = {form.encode("utf-8", "surrogatepass") for form in self._forms()}
        for raw in sorted(raws, key=len, reverse=True):
            data = data.replace(raw, b"*" * len(raw))
        return data
