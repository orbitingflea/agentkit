"""Authenticated HTTP gateway server for artifacts, transcripts, and cold read-through."""

from __future__ import annotations

import base64
import json
import logging
import sqlite3
import threading
from collections.abc import Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from agentkit.store._db import StoreDB
from agentkit.store._errors import (
    StoreAuthError,
    StoreConfigError,
    StoreConflictError,
    StoreError,
    StoreForbiddenError,
    StoreLimitError,
    StoreNotFoundError,
)
from agentkit.store._models import DEFAULT_ROTATE_INTERVAL_SECONDS, TokenRecord
from agentkit.store._render import render_target_view
from agentkit.store._storage import BlobStorage

_log = logging.getLogger("agentkit.store")
_MAX_HEADER_JSON_BYTES = 32_768
_MAX_CONCURRENT_REQUESTS = 64
_REQUEST_TIMEOUT_SECONDS = 30.0
_REQUEST_ERRORS = (
    StoreError,
    OSError,
    sqlite3.Error,
    ValueError,
    KeyError,
    TypeError,
)


def _decode_json_header(raw: str | None, label: str) -> Any:
    if raw is None or not raw.strip():
        return None
    text = raw.strip()
    if len(text) > _MAX_HEADER_JSON_BYTES or not text.startswith("b64:"):
        raise StoreConfigError(f"invalid header {label}")
    try:
        decoded = base64.b64decode(text[4:], validate=True).decode("utf-8")
        return json.loads(decoded)
    except ValueError as exc:
        raise StoreConfigError(f"invalid header {label}") from exc


def _decode_filename_header(raw: str | None) -> str | None:
    value = _decode_json_header(raw, "X-Artifact-Filename")
    if value is not None and not isinstance(value, str):
        raise StoreConfigError("X-Artifact-Filename must be a string")
    return value


def _parse_aliases_payload(raw: Any, caller: TokenRecord) -> list[tuple[str, str]]:
    if caller.role != "trusted":
        raise StoreForbiddenError("only trusted principals may bind aliases")
    if not isinstance(raw, list):
        raise StoreConfigError("aliases must be a JSON array")
    pairs: list[tuple[str, str]] = []
    for entry in raw:
        if not isinstance(entry, list) or len(entry) != 2:
            raise StoreConfigError("each alias must be [namespace, external_id]")
        ns, ext = entry
        if not isinstance(ns, str) or not isinstance(ext, str):
            raise StoreConfigError("alias namespace and external_id must be strings")
        pairs.append((ns, ext))
    return pairs


class StoreHTTPServer(ThreadingHTTPServer):
    """Multi-threaded local HTTP server with bounded concurrency and request timeouts."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        db: StoreDB,
        storage: BlobStorage,
        *,
        rotate_interval: float = DEFAULT_ROTATE_INTERVAL_SECONDS,
    ) -> None:
        self.db = db
        self.storage = storage
        self._sem = threading.BoundedSemaphore(_MAX_CONCURRENT_REQUESTS)
        self._stop_event = threading.Event()
        self._rotate_interval = rotate_interval
        self._rotator: threading.Thread | None = None
        super().__init__(server_address, _StoreRequestHandler)

    def start_background_rotation(self) -> None:
        if self._rotate_interval <= 0:
            return
        self._rotator = threading.Thread(
            target=self._rotation_loop,
            name="agentkit-store-rotator",
            daemon=True,
        )
        self._rotator.start()

    def _rotation_loop(self) -> None:
        while not self._stop_event.wait(self._rotate_interval):
            try:
                self.storage.rotate()
            except (StoreError, OSError, sqlite3.Error) as exc:
                _log.warning("background store rotation failed: %s", exc)

    def server_close(self) -> None:
        self._stop_event.set()
        if self._rotator is not None and self._rotator.is_alive():
            self._rotator.join(timeout=5.0)
        super().server_close()

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._sem.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._sem.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            try:
                request.settimeout(_REQUEST_TIMEOUT_SECONDS)
            except OSError:
                pass
            super().process_request_thread(request, client_address)
        finally:
            self._sem.release()


class _StoreRequestHandler(BaseHTTPRequestHandler):
    @property
    def _db(self) -> StoreDB:
        assert isinstance(self.server, StoreHTTPServer)
        return self.server.db

    @property
    def _storage(self) -> BlobStorage:
        assert isinstance(self.server, StoreHTTPServer)
        return self.server.storage

    def log_message(self, format: str, *args: Any) -> None:
        _log.debug(format, *args)

    def _send_common_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")

    def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_common_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle_error(self, exc: Exception) -> None:
        if isinstance(exc, StoreAuthError):
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
        elif isinstance(exc, StoreForbiddenError):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
        elif isinstance(exc, StoreNotFoundError):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        elif isinstance(exc, StoreConflictError):
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        elif isinstance(exc, StoreLimitError):
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)})
        elif isinstance(exc, StoreConfigError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        elif isinstance(exc, StoreError):
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
        else:
            _log.exception("unhandled store error")
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal server error"}
            )

    def _authenticate(self) -> TokenRecord:
        auth_header = self.headers.get("Authorization")
        if not auth_header or not auth_header.startswith("Bearer "):
            raise StoreAuthError("missing bearer token")
        return self._db.tokens.authenticate(auth_header[7:].strip())

    def _require_content_length(self) -> int:
        raw = self.headers.get("Content-Length")
        if raw is None:
            raise StoreConfigError("Content-Length header is required")
        try:
            value = int(raw.strip())
        except ValueError as exc:
            raise StoreConfigError("invalid Content-Length header") from exc
        if value < 0:
            raise StoreConfigError("negative Content-Length header")
        return value

    def _read_json_body(self, max_bytes: int = 65_536) -> Any:
        length = self._require_content_length()
        if length > max_bytes:
            raise StoreLimitError("JSON request body exceeds limit")
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise StoreConfigError("truncated request body")
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise StoreConfigError("invalid JSON request body") from exc

    def _parts(self) -> tuple[list[str], dict[str, list[str]]]:
        parsed = urlparse(self.path)
        segs = [unquote(s) for s in parsed.path.split("/") if s]
        return segs, parse_qs(parsed.query, keep_blank_values=False)

    def do_GET(self) -> None:
        try:
            segs, qs = self._parts()
            if segs == ["v1", "health"]:
                self._send_json(HTTPStatus.OK, {"ok": True})
                return
            caller = self._authenticate()
            if len(segs) == 3 and segs[:2] == ["v1", "artifacts"]:
                aid = segs[2]
                artifact = self._db.get_artifact(aid)
                if artifact is None:
                    raise StoreNotFoundError(f"artifact not found: {aid}")
                with self._storage.open_payload(artifact) as fh:
                    self.send_response(HTTPStatus.OK)
                    self._send_common_headers()
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Disposition", "attachment")
                    self.send_header("Content-Length", str(artifact.size_bytes))
                    self.send_header("X-Artifact-Id", artifact.id)
                    self.send_header("X-Artifact-Version", str(artifact.version))
                    self.send_header("X-Artifact-Sha256", artifact.sha256)
                    self.send_header("X-Artifact-Content-Type", artifact.content_type)
                    self.end_headers()
                    while chunk := fh.read(65_536):
                        self.wfile.write(chunk)
                return
            if len(segs) == 4 and segs[:2] == ["v1", "artifacts"] and segs[3] == "meta":
                aid = segs[2]
                artifact = self._db.get_artifact(aid)
                if artifact is None:
                    raise StoreNotFoundError(f"artifact not found: {aid}")
                self._send_json(HTTPStatus.OK, artifact.to_dict())
                return
            if segs == ["v1", "resolve"]:
                targets = qs.get("id")
                if not targets or not targets[0].strip():
                    raise StoreConfigError("query parameter 'id' is required")
                ns = qs["namespace"][0] if "namespace" in qs else None
                matches = self._db.resolve_target(
                    caller, targets[0].strip(), namespace=ns
                )
                self._send_json(
                    HTTPStatus.OK,
                    {"matches": [art.to_dict() for art in matches]},
                )
                return
            if len(segs) == 3 and segs[:2] == ["v1", "view"]:
                target = segs[2]
                view = qs["view"][0] if "view" in qs else "messages"
                raw_limit = qs["limit"][0].strip() if "limit" in qs else ""
                try:
                    limit = int(raw_limit) if raw_limit else None
                except ValueError as exc:
                    raise StoreConfigError("invalid integer parameter limit") from exc
                ns = qs["namespace"][0] if "namespace" in qs else None
                payload = render_target_view(
                    self._db,
                    self._storage,
                    caller,
                    target,
                    view=view,
                    limit=limit,
                    namespace=ns,
                )
                self._send_json(HTTPStatus.OK, payload)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except _REQUEST_ERRORS as exc:
            self._handle_error(exc)

    def do_POST(self) -> None:
        try:
            segs, _ = self._parts()
            caller = self._authenticate()
            if segs == ["v1", "artifacts"]:
                length = self._require_content_length()
                kind = self.headers.get("X-Artifact-Kind", "blob")
                filename = _decode_filename_header(
                    self.headers.get("X-Artifact-Filename")
                )
                ctype = self.headers.get("X-Artifact-Content-Type")
                meta = _decode_json_header(
                    self.headers.get("X-Artifact-Meta"), "X-Artifact-Meta"
                )
                aliases_raw = _decode_json_header(
                    self.headers.get("X-Artifact-Aliases"), "X-Artifact-Aliases"
                )
                aliases = (
                    _parse_aliases_payload(aliases_raw, caller)
                    if aliases_raw is not None
                    else []
                )
                artifact = self._storage.create_artifact(
                    caller,
                    self.rfile,
                    content_length=length,
                    kind=kind,
                    content_type=ctype,
                    filename=filename,
                    meta=meta,
                    aliases=aliases,
                )
                self._send_json(HTTPStatus.CREATED, artifact.to_dict())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except _REQUEST_ERRORS as exc:
            self._handle_error(exc)

    def do_PUT(self) -> None:
        try:
            segs, _ = self._parts()
            caller = self._authenticate()
            if len(segs) == 3 and segs[:2] == ["v1", "artifacts"]:
                aid = segs[2]
                length = self._require_content_length()
                filename = _decode_filename_header(
                    self.headers.get("X-Artifact-Filename")
                )
                ctype = self.headers.get("X-Artifact-Content-Type")
                meta = _decode_json_header(
                    self.headers.get("X-Artifact-Meta"), "X-Artifact-Meta"
                )
                aliases_raw = _decode_json_header(
                    self.headers.get("X-Artifact-Aliases"), "X-Artifact-Aliases"
                )
                aliases = (
                    _parse_aliases_payload(aliases_raw, caller)
                    if aliases_raw is not None
                    else []
                )
                artifact = self._storage.update_artifact(
                    caller,
                    aid,
                    self.rfile,
                    content_length=length,
                    content_type=ctype,
                    filename=filename,
                    meta=meta,
                    aliases=aliases,
                )
                self._send_json(HTTPStatus.OK, artifact.to_dict())
                return
            if (
                len(segs) == 4
                and segs[:2] == ["v1", "artifacts"]
                and segs[3] == "aliases"
            ):
                aid = segs[2]
                body = self._read_json_body()
                if not isinstance(body, dict) or "aliases" not in body:
                    raise StoreConfigError("body must be {'aliases': [...]}")
                aliases = _parse_aliases_payload(body["aliases"], caller)
                artifact = self._db.bind_aliases(aid, caller.principal, aliases)
                self._send_json(HTTPStatus.OK, artifact.to_dict())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        except _REQUEST_ERRORS as exc:
            self._handle_error(exc)
