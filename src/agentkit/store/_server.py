"""Authenticated HTTP server for local artifact storage."""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import sqlite3
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from agentkit.store._archive import RcloneArchive
from agentkit.store._storage import LocalStore
from agentkit.store._tokens import authenticate
from agentkit.store._types import Artifact, StoreError, StoreHttpError

_ARTIFACT_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_ARTIFACTS_PREFIX = "/v1/artifacts/"
_CHUNK_SIZE = 64 * 1024
DEFAULT_MAX_BYTES = 100 * 1024 * 1024


def _validate_artifact_id(artifact_id: str) -> str:
    if not _ARTIFACT_ID_RE.fullmatch(artifact_id):
        raise StoreHttpError(400, "invalid artifact id")
    return artifact_id


def _validate_content_type(raw: str | None) -> str:
    if raw is None:
        return "application/octet-stream"
    value = raw.strip()
    if (
        not value
        or len(value) > 255
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
    ):
        raise StoreHttpError(400, "invalid Content-Type header")
    return value


def _parse_content_length(raw: str | None, max_bytes: int | None) -> int:
    if raw is None:
        raise StoreHttpError(411, "Content-Length header is required")
    stripped = raw.strip()
    if not stripped.isascii() or not stripped.isdigit():
        raise StoreHttpError(400, "invalid Content-Length header")
    length = int(stripped)
    if max_bytes is not None and length > max_bytes:
        raise StoreHttpError(413, "payload too large")
    return length


def _extract_bearer_token(header: str | None) -> str:
    if not header:
        raise StoreHttpError(401, "missing bearer token")
    parts = header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise StoreHttpError(401, "invalid Authorization header")
    return parts[1].strip()


class StoreServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server exposing LocalStore behind bearer auth."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        store: LocalStore,
        tokens_path: Path,
        max_bytes: int | None = DEFAULT_MAX_BYTES,
    ) -> None:
        self.store = store
        self.tokens_path = tokens_path
        self.max_bytes = max_bytes
        super().__init__(server_address, StoreRequestHandler)


class StoreRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler validating auth, paths, and uploads at the server boundary."""

    protocol_version = "HTTP/1.1"

    @property
    def _store_server(self) -> StoreServer:
        assert isinstance(self.server, StoreServer)
        return self.server

    def _authenticate(self) -> str:
        token = _extract_bearer_token(self.headers.get("Authorization"))
        owner = authenticate(self._store_server.tokens_path, token)
        if owner is None:
            raise StoreHttpError(401, "invalid bearer token")
        return owner

    def _body_reader(self, content_length: int) -> Callable[[int], bytes]:
        remaining = content_length

        def read_chunk(limit: int) -> bytes:
            nonlocal remaining
            if remaining <= 0:
                return b""
            data = self.rfile.read(min(limit, remaining))
            if not data:
                raise StoreHttpError(400, "incomplete request body")
            remaining -= len(data)
            return data

        return read_chunk

    def _store_upload(self, artifact_id: str, owner: str) -> Artifact:
        content_type = _validate_content_type(self.headers.get("Content-Type"))
        content_length = _parse_content_length(
            self.headers.get("Content-Length"),
            self._store_server.max_bytes,
        )
        with self._store_server.store.stage_upload(
            self._body_reader(content_length),
        ) as staged:
            return self._store_server.store.put_artifact(
                artifact_id,
                owner,
                content_type,
                staged,
            )

    def _send_json(
        self,
        status: int,
        payload: dict[str, object],
        *,
        close: bool = False,
    ) -> None:
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def _dispatch(self, handler: Callable[[], None]) -> None:
        try:
            handler()
        except StoreHttpError as exc:
            self._send_json(exc.status, {"error": exc.message}, close=True)
        except (OSError, sqlite3.Error, StoreError):
            self._send_json(500, {"error": "internal server error"}, close=True)

    def do_GET(self) -> None:
        self._dispatch(self._handle_get)

    def do_POST(self) -> None:
        self._dispatch(self._handle_post)

    def do_PUT(self) -> None:
        self._dispatch(self._handle_put)

    def _handle_get(self) -> None:
        path = urlsplit(self.path).path
        if path == "/healthz":
            self._send_json(200, {"status": "ok"})
            return
        if not path.startswith(_ARTIFACTS_PREFIX):
            raise StoreHttpError(404, "not found")
        self._authenticate()
        artifact_id = _validate_artifact_id(path[len(_ARTIFACTS_PREFIX) :])
        opened = self._store_server.store.open_artifact(artifact_id)
        if opened is None:
            raise StoreHttpError(404, "artifact not found")
        artifact, handle = opened
        with handle:
            size = os.fstat(handle.fileno()).st_size
            self.send_response(200)
            self.send_header("Content-Type", artifact.content_type)
            self.send_header("Content-Length", str(size))
            self.end_headers()
            shutil.copyfileobj(handle, self.wfile, _CHUNK_SIZE)

    def _handle_post(self) -> None:
        if urlsplit(self.path).path != "/v1/artifacts":
            raise StoreHttpError(404, "not found")
        owner = self._authenticate()
        artifact = self._store_upload(secrets.token_hex(16), owner)
        self._send_json(201, artifact.to_dict())

    def _handle_put(self) -> None:
        path = urlsplit(self.path).path
        if not path.startswith(_ARTIFACTS_PREFIX):
            raise StoreHttpError(404, "not found")
        owner = self._authenticate()
        artifact_id = _validate_artifact_id(path[len(_ARTIFACTS_PREFIX) :])
        existing = self._store_server.store.get_artifact(artifact_id)
        if existing is None:
            raise StoreHttpError(404, "artifact not found")
        if existing.owner != owner:
            raise StoreHttpError(403, "artifact belongs to another owner")
        artifact = self._store_upload(artifact_id, owner)
        self._send_json(200, artifact.to_dict())


def serve(
    *,
    data_dir: Path,
    tokens_path: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    max_bytes: int | None = DEFAULT_MAX_BYTES,
    cold_archive: RcloneArchive | None = None,
) -> StoreServer:
    """Create a StoreServer bound to host:port."""
    store = LocalStore(data_dir, cold_archive=cold_archive)
    return StoreServer(
        (host, port),
        store=store,
        tokens_path=tokens_path,
        max_bytes=max_bytes,
    )
