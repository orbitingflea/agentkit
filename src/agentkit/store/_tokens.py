"""Token storage and client credential file primitives."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import hmac
import json
import os
import secrets
import tempfile
from collections.abc import Generator
from pathlib import Path

from agentkit.store._types import ClientConfig, StoreError


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@contextlib.contextmanager
def _tokens_lock(tokens_path: Path) -> Generator[None]:
    tokens_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = tokens_path.with_name(f".{tokens_path.name}.lock")
    with lock_path.open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _write_private_json(path: Path, payload: object) -> None:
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
    with _tokens_lock(tokens_path):
        tokens = _load_tokens(tokens_path)
        token = secrets.token_urlsafe(32)
        tokens[name] = _hash_token(token)
        _write_private_json(tokens_path, {"tokens": tokens})
        return token


def revoke_token(tokens_path: Path, name: str) -> bool:
    """Remove name from the token file and return whether it existed."""
    with _tokens_lock(tokens_path):
        tokens = _load_tokens(tokens_path)
        if name not in tokens:
            return False
        del tokens[name]
        _write_private_json(tokens_path, {"tokens": tokens})
        return True


def list_tokens(tokens_path: Path) -> list[str]:
    """Return sorted token owner names from the token file."""
    return sorted(_load_tokens(tokens_path))


def authenticate(tokens_path: Path, token: str) -> str | None:
    """Return the token owner name if token matches a stored hash, else None."""
    tokens = _load_tokens(tokens_path)
    candidate = _hash_token(token)
    matched: str | None = None
    for name, stored_hash in tokens.items():
        if hmac.compare_digest(stored_hash, candidate):
            matched = name
    return matched


def default_client_config_path() -> Path:
    """Return the default client credential file path."""
    return Path.home() / ".config" / "agentkit" / "store.json"


def write_client_config(out_path: Path, url: str, token: str) -> None:
    """Write a client store URL and bearer token to out_path with 0600 permissions."""
    _write_private_json(out_path, {"url": url.rstrip("/"), "token": token})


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
    if not isinstance(url, str) or not url.strip():
        raise StoreError(f"invalid client config {path}: missing url")
    if not isinstance(token, str) or not token.strip():
        raise StoreError(f"invalid client config {path}: missing token")
    return ClientConfig(url=url.rstrip("/"), token=token)
