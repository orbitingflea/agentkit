"""Authenticated HTTP server for local artifact storage."""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import os
import re
import shutil
import sqlite3
import zlib
from collections.abc import Callable, Generator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO
from urllib.parse import parse_qs, urlsplit

from agentkit.store._archive import ResticArchive
from agentkit.store._storage import LocalStore, StagedBlob
from agentkit.store._tokens import authenticate
from agentkit.store._types import (
    AliasConflictError,
    Artifact,
    ArtifactNotFoundError,
    ArtifactOwnershipError,
    ArtifactPreconditionError,
    StoreError,
    StoreHttpError,
    StoreValidationError,
    validate_alias,
)

if TYPE_CHECKING:
    from _typeshed import WriteableBuffer

_ARTIFACT_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_ARTIFACTS_PREFIX = "/v1/artifacts/"
_ALIASES_SUFFIX = "/aliases"
_CHUNK_SIZE = 64 * 1024
_MAX_ALIAS_BODY_BYTES = 256 * 1024
DEFAULT_MAX_BYTES = 100 * 1024 * 1024

_DOMAIN_ERROR_STATUS: tuple[tuple[type[StoreError], int], ...] = (
    (StoreValidationError, 400),
    (ArtifactOwnershipError, 403),
    (ArtifactNotFoundError, 404),
    (AliasConflictError, 409),
    (ArtifactPreconditionError, 412),
)


def _validate_artifact_id(artifact_id: str) -> str:
    if not _ARTIFACT_ID_RE.fullmatch(artifact_id):
        raise StoreHttpError(400, "invalid artifact id")
    return artifact_id


def _parse_alias_query(
    query: str,
) -> tuple[tuple[str, ...], tuple[str, ...], str | None]:
    try:
        params = parse_qs(query, keep_blank_values=True, errors="strict")
    except UnicodeDecodeError as exc:
        raise StoreHttpError(400, "invalid UTF-8 in query string") from exc
    expected = params.pop("if_content_type", [])
    if len(expected) > 1:
        raise StoreHttpError(400, "only one if_content_type is allowed")
    if set(params) - {"alias", "move_alias"}:
        raise StoreHttpError(400, "unsupported query parameter")
    raw_aliases = params.get("alias", [])
    if not raw_aliases:
        raise StoreHttpError(400, "alias query parameter is required")
    aliases = tuple(validate_alias(raw) for raw in raw_aliases)
    moves = tuple(validate_alias(raw) for raw in params.get("move_alias", []))
    return aliases, moves, _validate_content_type(expected[0]) if expected else None


def _parse_single_alias_query(query: str) -> str:
    aliases, moves, expected = _parse_alias_query(query)
    if moves or expected is not None:
        raise StoreHttpError(400, "move_alias and if_content_type require PUT")
    if len(aliases) != 1:
        raise StoreHttpError(400, "exactly one alias query parameter is required")
    return aliases[0]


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


def _parse_content_length(
    raw_values: list[str] | None,
    max_bytes: int | None,
) -> int:
    if not raw_values:
        raise StoreHttpError(411, "Content-Length header is required")
    if len(raw_values) != 1:
        raise StoreHttpError(400, "duplicate Content-Length header")
    stripped = raw_values[0].strip()
    if not stripped.isascii() or not stripped.isdigit():
        raise StoreHttpError(400, "invalid Content-Length header")
    length = int(stripped)
    if max_bytes is not None and length > max_bytes:
        raise StoreHttpError(413, "payload too large")
    return length


def _is_gzip(raw_values: list[str] | None) -> bool:
    encoding = ",".join(raw_values or ["identity"]).strip().lower()
    if encoding not in ("identity", "gzip"):
        raise StoreHttpError(415, "unsupported Content-Encoding")
    return encoding == "gzip"


class _RequestBody(io.RawIOBase):
    """Exactly `length` bytes of a request, or an error if the client sends fewer."""

    def __init__(self, stream: io.BufferedIOBase, length: int) -> None:
        self._stream = stream
        self._remaining = length

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: WriteableBuffer) -> int:
        view = memoryview(buffer)[: self._remaining]
        count = self._stream.readinto(view)
        if view and not count:
            raise StoreHttpError(400, "incomplete request body")
        self._remaining -= count
        return count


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

    timeout = 60.0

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

    def _request_body(self, max_bytes: int | None) -> io.BufferedReader:
        length = _parse_content_length(
            self.headers.get_all("Content-Length"), max_bytes
        )
        return io.BufferedReader(_RequestBody(self.rfile, length))

    def _content_reader(self) -> Callable[[int], bytes]:
        max_bytes = self._store_server.max_bytes
        is_gzip = _is_gzip(self.headers.get_all("Content-Encoding"))
        body = self._request_body(max_bytes)
        if is_gzip and not body.peek(1):
            raise StoreHttpError(400, "invalid gzip request body")
        content = gzip.GzipFile(fileobj=body) if is_gzip else body
        size = 0

        def read_chunk(limit: int) -> bytes:
            nonlocal size
            try:
                data = content.read(limit)
            except (EOFError, gzip.BadGzipFile, zlib.error) as exc:
                raise StoreHttpError(400, "invalid gzip request body") from exc
            size += len(data)
            if max_bytes is not None and size > max_bytes:
                raise StoreHttpError(413, "payload too large")
            return data

        return read_chunk

    @contextlib.contextmanager
    def _stage_request_body(self) -> Generator[tuple[str, StagedBlob]]:
        content_type = _validate_content_type(self.headers.get("Content-Type"))
        with self._store_server.store.stage_upload(self._content_reader()) as staged:
            yield content_type, staged

    def _read_json_aliases(self) -> list[str]:
        limit = _MAX_ALIAS_BODY_BYTES
        if self._store_server.max_bytes is not None:
            limit = min(limit, self._store_server.max_bytes)
        body = self._request_body(limit).read()
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise StoreHttpError(400, "invalid JSON request body") from exc
        if not isinstance(payload, dict):
            raise StoreHttpError(400, "JSON object body is required")
        aliases = payload.get("aliases")
        if not isinstance(aliases, list) or not all(
            isinstance(item, str) for item in aliases
        ):
            raise StoreHttpError(400, "aliases must be a list of strings")
        return aliases

    def _send_blob(self, artifact: Artifact, handle: BinaryIO) -> None:
        with handle:
            size = os.fstat(handle.fileno()).st_size
            self.send_response(200)
            self.send_header("Content-Type", artifact.content_type)
            self.send_header("Content-Length", str(size))
            self.end_headers()
            shutil.copyfileobj(handle, self.wfile, _CHUNK_SIZE)

    def _send_json(
        self,
        status: int,
        payload: dict[str, object],
    ) -> None:
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Encoding", "gzip")
        self.end_headers()
        self.wfile.write(body)

    def _dispatch(self, handler: Callable[[], None]) -> None:
        try:
            if "Transfer-Encoding" in self.headers:
                raise StoreHttpError(501, "Transfer-Encoding is not supported")
            handler()
        except TimeoutError:
            raise
        except StoreHttpError as exc:
            self._send_json(exc.status, {"error": exc.message})
        except StoreError as exc:
            for exc_type, status in _DOMAIN_ERROR_STATUS:
                if isinstance(exc, exc_type):
                    self._send_json(status, {"error": str(exc)})
                    return
            self._send_json(500, {"error": "internal server error"})
        except (OSError, sqlite3.Error):
            self._send_json(500, {"error": "internal server error"})

    def do_GET(self) -> None:
        self._dispatch(self._handle_get)

    def do_POST(self) -> None:
        self._dispatch(self._handle_post)

    def do_PUT(self) -> None:
        self._dispatch(self._handle_put)

    def _handle_get(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        if path == "/healthz":
            self._send_json(200, {"status": "ok"})
            return
        if path == "/v1/aliases":
            self._authenticate()
            alias = _parse_single_alias_query(parsed.query)
            artifact = self._store_server.store.get_artifact_by_alias(alias)
            if artifact is None:
                raise StoreHttpError(404, "alias not found")
            self._send_json(200, artifact.to_dict())
            return
        if path == "/v1/aliases/content":
            self._authenticate()
            alias = _parse_single_alias_query(parsed.query)
            opened = self._store_server.store.open_artifact_by_alias(alias)
            if opened is None:
                raise StoreHttpError(404, "alias not found")
            self._send_blob(*opened)
            return
        if not path.startswith(_ARTIFACTS_PREFIX):
            raise StoreHttpError(404, "not found")
        self._authenticate()
        artifact_id = _validate_artifact_id(path[len(_ARTIFACTS_PREFIX) :])
        opened = self._store_server.store.open_artifact(artifact_id)
        if opened is None:
            raise StoreHttpError(404, "artifact not found")
        self._send_blob(*opened)

    def _handle_post(self) -> None:
        path = urlsplit(self.path).path
        if path == "/v1/artifacts":
            owner = self._authenticate()
            with self._stage_request_body() as (content_type, staged):
                artifact = self._store_server.store.create_artifact(
                    owner, content_type, staged
                )
            self._send_json(201, artifact.to_dict())
            return
        if path.startswith(_ARTIFACTS_PREFIX) and path.endswith(_ALIASES_SUFFIX):
            owner = self._authenticate()
            artifact_id = _validate_artifact_id(
                path[len(_ARTIFACTS_PREFIX) : -len(_ALIASES_SUFFIX)]
            )
            aliases = self._read_json_aliases()
            artifact = self._store_server.store.bind_aliases(
                artifact_id, owner, aliases
            )
            self._send_json(200, artifact.to_dict())
            return
        raise StoreHttpError(404, "not found")

    def _handle_put(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        if path == "/v1/aliases":
            owner = self._authenticate()
            aliases, moves, expected = _parse_alias_query(parsed.query)
            with self._stage_request_body() as (content_type, staged):
                artifact = self._store_server.store.upsert_by_aliases(
                    owner,
                    content_type,
                    staged,
                    aliases,
                    if_content_type=expected,
                    move_aliases=moves,
                )
            self._send_json(200, artifact.to_dict())
            return
        if not path.startswith(_ARTIFACTS_PREFIX):
            raise StoreHttpError(404, "not found")
        owner = self._authenticate()
        artifact_id = _validate_artifact_id(path[len(_ARTIFACTS_PREFIX) :])
        self._store_server.store.verify_artifact_owner(artifact_id, owner)
        with self._stage_request_body() as (content_type, staged):
            artifact = self._store_server.store.replace_artifact(
                artifact_id, owner, content_type, staged
            )
        self._send_json(200, artifact.to_dict())


def serve(
    *,
    data_dir: Path,
    tokens_path: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    max_bytes: int | None = DEFAULT_MAX_BYTES,
    cold_archive: ResticArchive | None = None,
) -> StoreServer:
    """Create a StoreServer bound to host:port."""
    store = LocalStore(data_dir, cold_archive=cold_archive)
    return StoreServer(
        (host, port),
        store=store,
        tokens_path=tokens_path,
        max_bytes=max_bytes,
    )
