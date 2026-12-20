"""Hashed bearer-token registry and private config file writer."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import secrets
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

OWNER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _validate_owner(owner: str) -> str:
    if not OWNER_RE.match(owner):
        raise ValueError(f"invalid owner: {owner!r}")
    return owner


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(path, 0o700)


def atomic_write_private(path: Path, content: str) -> None:
    """Atomically write text to a mode-0600 file inside a private parent directory."""
    _ensure_private_dir(path.parent)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


@contextmanager
def _locked(path: Path) -> Generator[None]:
    _ensure_private_dir(path.parent)
    lock_path = path.with_name(f"{path.name}.lock")
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        os.chmod(lock_path, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _load_hashes(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"{path}: expected JSON object")
    hashes: dict[str, str] = {}
    for digest, owner in raw.items():
        if (
            not isinstance(digest, str)
            or not SHA256_RE.match(digest)
            or not isinstance(owner, str)
            or not OWNER_RE.match(owner)
        ):
            raise ValueError(f"{path}: invalid token entry")
        hashes[digest] = owner
    return hashes


def issue_token(tokens_path: Path, owner: str) -> str:
    """Replace any existing token for owner with a freshly generated bearer token."""
    _validate_owner(owner)
    token = secrets.token_urlsafe(32)
    digest = _hash_token(token)
    with _locked(tokens_path):
        current = _load_hashes(tokens_path)
        updated = {h: o for h, o in current.items() if o != owner}
        updated[digest] = owner
        atomic_write_private(
            tokens_path, json.dumps(updated, indent=2, sort_keys=True) + "\n"
        )
    return token


def revoke_token(tokens_path: Path, owner: str) -> int:
    """Remove all tokens belonging to owner and return the count removed."""
    _validate_owner(owner)
    if not tokens_path.exists():
        return 0
    with _locked(tokens_path):
        current = _load_hashes(tokens_path)
        updated = {h: o for h, o in current.items() if o != owner}
        removed = len(current) - len(updated)
        if removed:
            atomic_write_private(
                tokens_path, json.dumps(updated, indent=2, sort_keys=True) + "\n"
            )
        return removed


def write_client_config(path: Path, url: str, token: str) -> None:
    """Write a private client config file containing store URL and bearer token."""
    payload = json.dumps({"url": url, "token": token}, indent=2) + "\n"
    atomic_write_private(path, payload)


class TokenStore:
    """Bearer-token verifier backed by a hashed JSON file."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def authenticate(self, auth_header: str | None) -> str | None:
        if not auth_header:
            return None
        scheme, _, token = auth_header.partition(" ")
        if scheme != "Bearer" or not token or " " in token:
            return None
        return _load_hashes(self._path).get(_hash_token(token))
