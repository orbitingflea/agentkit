"""Private store files and authentication credentials."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import secrets
import tempfile
import urllib.parse
from collections.abc import Generator
from pathlib import Path

from agentkit._store_access._core import ask, unknown_answer
from agentkit._store_access._types import (
    ClientConfig,
    StoreError,
    StoreValidationError,
)


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@contextlib.contextmanager
def private_file_lock(path: Path) -> Generator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f".{path.name}.lock")
    with lock_path.open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def write_private_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_tokens(tokens_path: Path) -> dict[str, str]:
    try:
        raw = json.loads(tokens_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise StoreError(f"failed to read token file {tokens_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise StoreError(f"invalid token file {tokens_path}: expected JSON object")
    tokens = raw.get("tokens")
    if not isinstance(tokens, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in tokens.items()
    ):
        raise StoreError(f"invalid token file {tokens_path}: invalid tokens mapping")
    return dict(tokens)


def issue_token(tokens_path: Path, name: str) -> str:
    """Generate a new bearer token for name, store its hash, and return the plaintext token."""
    with private_file_lock(tokens_path):
        tokens = _load_tokens(tokens_path)
        token = secrets.token_urlsafe(32)
        tokens[name] = _hash_token(token)
        write_private_json(tokens_path, {"tokens": tokens})
        return token


def revoke_token(tokens_path: Path, name: str) -> bool:
    """Remove name from the token file and return whether it existed."""
    with private_file_lock(tokens_path):
        tokens = _load_tokens(tokens_path)
        if name not in tokens:
            return False
        del tokens[name]
        write_private_json(tokens_path, {"tokens": tokens})
        return True


def list_tokens(tokens_path: Path) -> list[str]:
    """Return sorted token owner names from the token file."""
    return sorted(_load_tokens(tokens_path))


def authenticate(tokens_path: Path, token: str) -> str | None:
    """Return the token owner name if token matches a stored hash, else None."""
    match ask([("owner_of", _hash_token(token)), *_load_tokens(tokens_path).items()]):
        case ["owner", name]:
            return name
        case ["unknown"]:
            return None
        case answer:
            raise unknown_answer(answer)


def default_client_config_path() -> Path:
    """Return the default client credential file path."""
    return Path.home() / ".config" / "agentkit" / "store.json"


def _validate_client_url(url: str) -> str:
    if (
        not url
        or not url.isascii()
        or any(ord(ch) <= 32 or ord(ch) == 127 for ch in url)
    ):
        raise StoreValidationError("invalid store url")
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port
        (parts.hostname or "").encode("idna")
    except ValueError as exc:
        raise StoreValidationError("invalid store url") from exc
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or port == 0
        or parts.username is not None
        or parts.password is not None
        or "?" in url
        or "#" in url
    ):
        raise StoreValidationError("invalid store url")
    return url.rstrip("/")


def write_client_config(out_path: Path, url: str, token: str) -> None:
    """Write a client store URL and bearer token to out_path with 0600 permissions."""
    clean_url = _validate_client_url(url)
    if not token.strip():
        raise StoreValidationError("bearer token must not be empty")
    write_private_json(out_path, {"url": clean_url, "token": token})


def load_client_config(path: Path) -> ClientConfig:
    """Load the client store URL and bearer token from path."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StoreError(f"failed to read client config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise StoreError(f"invalid client config {path}: expected JSON object")
    url = raw.get("url")
    token = raw.get("token")
    if not isinstance(url, str):
        raise StoreError(f"invalid client config {path}: missing url")
    try:
        clean_url = _validate_client_url(url)
    except StoreValidationError as exc:
        raise StoreError(f"invalid client config {path}: {exc}") from exc
    if not isinstance(token, str) or not token.strip():
        raise StoreError(f"invalid client config {path}: missing token")
    return ClientConfig(url=clean_url, token=token)
