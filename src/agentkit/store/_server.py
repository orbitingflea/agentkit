"""Authenticated HTTP server for the artifact store."""

from __future__ import annotations

import json
import re
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from agentkit.store._storage import ArtifactStore
from agentkit.store._tokens import TokenStore
from agentkit.store._types import CHUNK_SIZE, DEFAULT_MAX_ARTIFACT_BYTES

ARTIFACT_PATH_RE = re.compile(r"^/v1/artifacts/([0-9a-f]{48})\Z")
MAX_CONTENT_TYPE_LEN = 128


class _HttpError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _parse_content_length(raw: str | None, max_bytes: int) -> int:
    if raw is None:
        raise _HttpError(HTTPStatus.LENGTH_REQUIRED, "Content-Length header required")
    try:
        length = int(raw)
    except ValueError as exc:
        raise _HttpError(HTTPStatus.BAD_REQUEST, "invalid Content-Length") from exc
    if length < 0:
        raise _HttpError(HTTPStatus.BAD_REQUEST, "negative Content-Length")
    if length > max_bytes:
        raise _HttpError(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            f"payload exceeds {max_bytes} bytes",
        )
    return length


def _parse_content_type(raw: str | None) -> str:
    value = (raw or "").strip() or "application/octet-stream"
    if len(value) > MAX_CONTENT_TYPE_LEN or any(ch in value for ch in "\r\n\0"):
        raise _HttpError(HTTPStatus.BAD_REQUEST, "invalid Content-Type")
    return value


class StoreServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server serving the authenticated artifact store."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        store: ArtifactStore,
        tokens: TokenStore,
        max_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
    ) -> None:
        self.store = store
        self.tokens = tokens
        self.max_bytes = max_bytes
        super().__init__(server_address, StoreRequestHandler)


class StoreRequestHandler(BaseHTTPRequestHandler):
    timeout = 60

    def _srv(self) -> StoreServer:
        assert isinstance(self.server, StoreServer)
        return self.server

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(
            f"[agentkit-store] {self.address_string()} - {format % args}\n"
        )
        sys.stderr.flush()

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = (json.dumps(payload) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authenticate(self) -> str:
        owner = self._srv().tokens.authenticate(self.headers.get("Authorization"))
        if owner is None:
            raise _HttpError(HTTPStatus.UNAUTHORIZED, "unauthorized")
        return owner

    def _route_artifact_id(self) -> str:
        path = urlparse(self.path).path
        match = ARTIFACT_PATH_RE.match(path)
        if match is None:
            raise _HttpError(HTTPStatus.NOT_FOUND, "not found")
        return match.group(1)

    def _handle(self, fn: Any) -> None:
        try:
            fn()
        except _HttpError as exc:
            self._send_json(exc.status, {"error": exc.message})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (OSError, ValueError) as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def do_GET(self) -> None:
        def run() -> None:
            owner = self._authenticate()
            path = urlparse(self.path).path
            if path == "/v1/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "owner": owner})
                return
            artifact_id = self._route_artifact_id()
            found = self._srv().store.get(artifact_id)
            if found is None:
                raise _HttpError(HTTPStatus.NOT_FOUND, "artifact not found")
            meta, _ = found
            blob_path = self._srv().store.blob_path(meta.sha256)
            try:
                fh = blob_path.open("rb")
            except FileNotFoundError as exc:
                raise _HttpError(
                    HTTPStatus.INTERNAL_SERVER_ERROR, "artifact blob missing"
                ) from exc
            with fh:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", meta.content_type)
                self.send_header("Content-Length", str(meta.size))
                self.send_header("X-Artifact-Sha256", meta.sha256)
                self.end_headers()
                while chunk := fh.read(CHUNK_SIZE):
                    self.wfile.write(chunk)

        self._handle(run)

    def do_POST(self) -> None:
        def run() -> None:
            owner = self._authenticate()
            if urlparse(self.path).path != "/v1/artifacts":
                raise _HttpError(HTTPStatus.NOT_FOUND, "not found")
            length = _parse_content_length(
                self.headers.get("Content-Length"), self._srv().max_bytes
            )
            content_type = _parse_content_type(self.headers.get("Content-Type"))
            try:
                sha256 = self._srv().store.write_blob(self.rfile, length)
            except ValueError as exc:
                raise _HttpError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
            meta = self._srv().store.create(owner, sha256, length, content_type)
            self._send_json(HTTPStatus.CREATED, meta.to_dict())

        self._handle(run)

    def do_PUT(self) -> None:
        def run() -> None:
            owner = self._authenticate()
            artifact_id = self._route_artifact_id()
            length = _parse_content_length(
                self.headers.get("Content-Length"), self._srv().max_bytes
            )
            content_type = _parse_content_type(self.headers.get("Content-Type"))
            found = self._srv().store.get(artifact_id)
            if found is None:
                raise _HttpError(HTTPStatus.NOT_FOUND, "artifact not found")
            _, existing_owner = found
            if existing_owner != owner:
                raise _HttpError(HTTPStatus.FORBIDDEN, "forbidden")
            try:
                sha256 = self._srv().store.write_blob(self.rfile, length)
            except ValueError as exc:
                raise _HttpError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
            meta = self._srv().store.update(artifact_id, sha256, length, content_type)
            self._send_json(HTTPStatus.OK, meta.to_dict())

        self._handle(run)
