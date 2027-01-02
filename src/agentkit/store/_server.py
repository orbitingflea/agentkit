"""Authenticated HTTP server for local artifact storage."""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import os
import re
import shutil
import zlib
from collections.abc import Callable, Generator, Sequence
from pathlib import Path
from typing import BinaryIO
from urllib.parse import parse_qs, urlsplit

from agentkit._store_access._delta import DELTA_ENCODING, patched, signature
from agentkit._store_access._http import TokenHTTPServer, TokenRequestHandler
from agentkit._store_access._types import (
    ENCODED_UPLOAD_PREFIX,
    ENCODED_UPLOADS_HEADER,
    MAX_ALIASES_PER_CALL,
    MAX_QUERY_ALIASES,
    AliasConflictError,
    Artifact,
    ArtifactNotFoundError,
    ArtifactOwnershipError,
    ArtifactPreconditionError,
    StoreHttpError,
    StoreValidationError,
    validate_alias,
)
from agentkit.store._archive import ResticArchive
from agentkit.store._storage import LocalStore, StagedBlob

_ARTIFACT_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_ARTIFACTS_PREFIX = "/v1/artifacts/"
_ALIASES_SUFFIX = "/aliases"
_SIGNATURE_SUFFIX = "/signature"
_CHUNK_SIZE = 64 * 1024
_MAX_ALIAS_BODY_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_BYTES = 100 * 1024 * 1024


def _validate_artifact_id(artifact_id: str) -> str:
    if not _ARTIFACT_ID_RE.fullmatch(artifact_id):
        raise StoreHttpError(400, "invalid artifact id")
    return artifact_id


def _canonical_upload_path(path: str) -> str:
    if path.startswith(ENCODED_UPLOAD_PREFIX):
        return "/v1/" + path.removeprefix(ENCODED_UPLOAD_PREFIX)
    return path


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
    raw_moves = params.get("move_alias", [])
    if len(raw_aliases) + len(raw_moves) > MAX_QUERY_ALIASES:
        raise StoreHttpError(400, f"too many aliases: maximum is {MAX_QUERY_ALIASES}")
    aliases = tuple(validate_alias(raw) for raw in raw_aliases)
    moves = tuple(validate_alias(raw) for raw in raw_moves)
    return aliases, moves, _validate_content_type(expected[0]) if expected else None


def _parse_alias_metadata(
    raw: bytes,
) -> tuple[tuple[str, ...], tuple[str, ...], str | None]:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise StoreHttpError(400, "invalid JSON alias metadata") from exc
    if not isinstance(payload, dict):
        raise StoreHttpError(400, "JSON object alias metadata is required")
    if set(payload) - {"aliases", "move_aliases", "if_content_type"}:
        raise StoreHttpError(400, "unsupported alias metadata field")
    raw_aliases = payload.get("aliases")
    if (
        not isinstance(raw_aliases, list)
        or not raw_aliases
        or not all(isinstance(item, str) for item in raw_aliases)
    ):
        raise StoreHttpError(400, "aliases must be a non-empty list of strings")
    raw_moves = payload.get("move_aliases", [])
    if not isinstance(raw_moves, list) or not all(
        isinstance(item, str) for item in raw_moves
    ):
        raise StoreHttpError(400, "move_aliases must be a list of strings")
    if len(raw_aliases) + len(raw_moves) > MAX_ALIASES_PER_CALL:
        raise StoreHttpError(
            400, f"too many aliases: maximum is {MAX_ALIASES_PER_CALL}"
        )
    raw_expected = payload.get("if_content_type")
    if raw_expected is not None and not isinstance(raw_expected, str):
        raise StoreHttpError(400, "if_content_type must be a string")
    aliases = tuple(validate_alias(raw) for raw in raw_aliases)
    moves = tuple(validate_alias(raw) for raw in raw_moves)
    expected = (
        _validate_content_type(raw_expected) if raw_expected is not None else None
    )
    return aliases, moves, expected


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


def _content_encoding(raw_values: list[str] | None) -> str:
    encodings = ",".join(raw_values or ["identity"]).lower().split(",")
    encoding = ", ".join(name.strip() for name in encodings)
    if encoding not in ("identity", "gzip", DELTA_ENCODING):
        raise StoreHttpError(415, "unsupported Content-Encoding")
    return encoding


class StoreServer(TokenHTTPServer):
    """Multi-threaded HTTP server exposing LocalStore behind bearer auth."""

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        store: LocalStore,
        tokens_path: Path,
        max_bytes: int | None = DEFAULT_MAX_BYTES,
    ) -> None:
        self.store = store
        self.max_bytes = max_bytes
        super().__init__(server_address, StoreRequestHandler, tokens_path=tokens_path)


class StoreRequestHandler(TokenRequestHandler):
    """HTTP request handler validating auth, paths, and uploads at the server boundary."""

    error_status = (
        (StoreValidationError, 400),
        (ArtifactOwnershipError, 403),
        (ArtifactNotFoundError, 404),
        (AliasConflictError, 409),
        (ArtifactPreconditionError, 412),
    )

    @property
    def _store_server(self) -> StoreServer:
        assert isinstance(self.server, StoreServer)
        return self.server

    def send_json(
        self,
        status: int,
        payload: dict[str, object],
        *,
        headers: Sequence[tuple[str, str]] = (),
    ) -> None:
        path = urlsplit(self.path).path
        upload_path = _canonical_upload_path(path)
        accepts_gzip = (
            (self.command == "GET" and path == "/healthz")
            or (
                self.command == "POST"
                and upload_path in ("/v1/artifacts", "/v1/aliases")
            )
            or (
                self.command == "PUT"
                and (
                    upload_path == "/v1/aliases"
                    or upload_path.startswith(_ARTIFACTS_PREFIX)
                )
            )
        )
        extra = (
            (
                *headers,
                ("Accept-Encoding", "gzip"),
                (ENCODED_UPLOADS_HEADER, ENCODED_UPLOAD_PREFIX.rstrip("/")),
            )
            if accepts_gzip
            else headers
        )
        super().send_json(status, payload, headers=extra)

    def _limited(self, read: Callable[[int], bytes]) -> Callable[[int], bytes]:
        max_bytes = self._store_server.max_bytes
        size = 0

        def read_chunk(limit: int) -> bytes:
            nonlocal size
            data = read(limit)
            size += len(data)
            if max_bytes is not None and size > max_bytes:
                raise StoreHttpError(413, "payload too large")
            return data

        return read_chunk

    def _decoded_stream(
        self, *, is_gzip: bool, max_body_bytes: int | None
    ) -> io.BufferedReader | gzip.GzipFile:
        body = self.request_body(max_body_bytes)
        if is_gzip and not body.peek(1):
            raise StoreHttpError(400, "invalid gzip request body")
        return gzip.GzipFile(fileobj=body) if is_gzip else body

    def _limited_reader(
        self, stream: io.BufferedReader | gzip.GzipFile
    ) -> Callable[[int], bytes]:
        read_limited = self._limited(stream.read)

        def read_chunk(limit: int) -> bytes:
            try:
                return read_limited(limit)
            except (EOFError, gzip.BadGzipFile, zlib.error) as exc:
                raise StoreHttpError(400, "invalid gzip request body") from exc

        return read_chunk

    def _content_reader(self, *, is_gzip: bool) -> Callable[[int], bytes]:
        stream = self._decoded_stream(
            is_gzip=is_gzip, max_body_bytes=self._store_server.max_bytes
        )
        return self._limited_reader(stream)

    @contextlib.contextmanager
    def _stage_framed_aliases_body(
        self,
    ) -> Generator[
        tuple[str, tuple[str, ...], tuple[str, ...], str | None, StagedBlob]
    ]:
        content_type = _validate_content_type(self.headers.get("Content-Type"))
        encoding = _content_encoding(self.headers.get_all("Content-Encoding"))
        max_bytes = self._store_server.max_bytes
        body_limit = (
            None if max_bytes is None else max_bytes + _MAX_ALIAS_BODY_BYTES + 1
        )
        stream = self._decoded_stream(
            is_gzip=encoding != "identity", max_body_bytes=body_limit
        )
        try:
            meta_line = stream.readline(_MAX_ALIAS_BODY_BYTES + 1)
        except (EOFError, gzip.BadGzipFile, zlib.error) as exc:
            raise StoreHttpError(400, "invalid gzip request body") from exc
        if not meta_line.endswith(b"\n"):
            if len(meta_line) > _MAX_ALIAS_BODY_BYTES:
                raise StoreHttpError(413, "alias metadata too large")
            raise StoreHttpError(400, "missing newline after alias metadata")
        aliases, moves, expected = _parse_alias_metadata(meta_line[:-1])
        reader = self._limited_reader(stream)
        with self._store_server.store.stage_upload(reader) as staged:
            if encoding == DELTA_ENCODING:
                with self._stage_patched(
                    self._find_by_aliases(aliases), staged.path
                ) as complete:
                    yield content_type, aliases, moves, expected, complete
            else:
                yield content_type, aliases, moves, expected, staged

    @contextlib.contextmanager
    def _stage_request_body(
        self, find_previous: Callable[[], Artifact | None] = lambda: None
    ) -> Generator[tuple[str, StagedBlob]]:
        content_type = _validate_content_type(self.headers.get("Content-Type"))
        encoding = _content_encoding(self.headers.get_all("Content-Encoding"))
        reader = self._content_reader(is_gzip=encoding != "identity")
        with self._store_server.store.stage_upload(reader) as staged:
            if encoding == DELTA_ENCODING:
                with self._stage_patched(find_previous(), staged.path) as complete:
                    yield content_type, complete
            else:
                yield content_type, staged

    @contextlib.contextmanager
    def _stage_patched(
        self, previous: Artifact | None, delta_path: Path
    ) -> Generator[StagedBlob]:
        store = self._store_server.store
        old = store.open_local(previous)
        if old is None:
            raise StoreHttpError(422, "no previous version to change")
        with (
            old,
            patched(old, str(delta_path)) as content,
            store.stage_upload(self._limited(content.read)) as staged,
        ):
            if staged.sha256 != self.headers.get("Content-SHA256"):
                raise StoreHttpError(422, "changes do not give the declared content")
            yield staged

    def _find_by_aliases(self, aliases: Sequence[str]) -> Artifact | None:
        return self._store_server.store.find_artifact_by_aliases(aliases)

    def _send_signature(self, previous: Artifact | None) -> None:
        old = self._store_server.store.open_local(previous)
        if old is None:
            raise StoreHttpError(404, "no previous version")
        with old:
            body = signature(old)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_aliases(self) -> list[str]:
        limit = _MAX_ALIAS_BODY_BYTES
        if self._store_server.max_bytes is not None:
            limit = min(limit, self._store_server.max_bytes)
        aliases = self.read_json(limit).get("aliases")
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

    def do_GET(self) -> None:
        self.dispatch(self._handle_get)

    def do_POST(self) -> None:
        self.dispatch(self._handle_post)

    def do_PUT(self) -> None:
        self.dispatch(self._handle_put)

    def _handle_get(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        if path == "/healthz":
            self.send_json(200, {"status": "ok"})
            return
        if path == "/v1/aliases":
            self.authenticate()
            alias = _parse_single_alias_query(parsed.query)
            artifact = self._store_server.store.get_artifact_by_alias(alias)
            if artifact is None:
                raise StoreHttpError(404, "alias not found")
            self.send_json(200, artifact.to_dict())
            return
        if path == "/v1/aliases/content":
            self.authenticate()
            alias = _parse_single_alias_query(parsed.query)
            opened = self._store_server.store.open_artifact_by_alias(alias)
            if opened is None:
                raise StoreHttpError(404, "alias not found")
            self._send_blob(*opened)
            return
        signature_path = _canonical_upload_path(path)
        if signature_path == "/v1/aliases/signature":
            self.authenticate()
            aliases, _, _ = _parse_alias_query(parsed.query)
            self._send_signature(self._find_by_aliases(aliases))
            return
        if signature_path.startswith(_ARTIFACTS_PREFIX) and signature_path.endswith(
            _SIGNATURE_SUFFIX
        ):
            self.authenticate()
            artifact_id = _validate_artifact_id(
                signature_path[len(_ARTIFACTS_PREFIX) : -len(_SIGNATURE_SUFFIX)]
            )
            self._send_signature(self._store_server.store.get_artifact(artifact_id))
            return
        if not path.startswith(_ARTIFACTS_PREFIX):
            raise StoreHttpError(404, "not found")
        self.authenticate()
        artifact_id = _validate_artifact_id(path[len(_ARTIFACTS_PREFIX) :])
        opened = self._store_server.store.open_artifact(artifact_id)
        if opened is None:
            raise StoreHttpError(404, "artifact not found")
        self._send_blob(*opened)

    def _handle_post(self) -> None:
        path = urlsplit(self.path).path
        upload_path = _canonical_upload_path(path)
        if upload_path == "/v1/artifacts":
            owner = self.authenticate()
            with self._stage_request_body() as (content_type, staged):
                artifact = self._store_server.store.create_artifact(
                    owner, content_type, staged
                )
            self.send_json(201, artifact.to_dict())
            return
        if upload_path == "/v1/aliases":
            owner = self.authenticate()
            with self._stage_framed_aliases_body() as (
                content_type,
                aliases,
                moves,
                expected,
                staged,
            ):
                artifact = self._store_server.store.upsert_by_aliases(
                    owner,
                    content_type,
                    staged,
                    aliases,
                    if_content_type=expected,
                    move_aliases=moves,
                )
            self.send_json(200, artifact.to_dict())
            return
        if upload_path == "/v1/aliases/signature":
            self.authenticate()
            payload = self.read_json(_MAX_ALIAS_BODY_BYTES)
            if set(payload) - {"aliases"}:
                raise StoreHttpError(400, "unsupported alias metadata field")
            raw_aliases = payload.get("aliases")
            if (
                not isinstance(raw_aliases, list)
                or not raw_aliases
                or not all(isinstance(item, str) for item in raw_aliases)
            ):
                raise StoreHttpError(400, "aliases must be a non-empty list of strings")
            if len(raw_aliases) > MAX_ALIASES_PER_CALL:
                raise StoreHttpError(
                    400, f"too many aliases: maximum is {MAX_ALIASES_PER_CALL}"
                )
            self._send_signature(self._find_by_aliases(raw_aliases))
            return
        if path.startswith(_ARTIFACTS_PREFIX) and path.endswith(_ALIASES_SUFFIX):
            owner = self.authenticate()
            artifact_id = _validate_artifact_id(
                path[len(_ARTIFACTS_PREFIX) : -len(_ALIASES_SUFFIX)]
            )
            aliases = self._read_json_aliases()
            artifact = self._store_server.store.bind_aliases(
                artifact_id, owner, aliases
            )
            self.send_json(200, artifact.to_dict())
            return
        raise StoreHttpError(404, "not found")

    def _handle_put(self) -> None:
        parsed = urlsplit(self.path)
        path = _canonical_upload_path(parsed.path)
        if path == "/v1/aliases":
            owner = self.authenticate()
            aliases, moves, expected = _parse_alias_query(parsed.query)
            with self._stage_request_body(lambda: self._find_by_aliases(aliases)) as (
                content_type,
                staged,
            ):
                artifact = self._store_server.store.upsert_by_aliases(
                    owner,
                    content_type,
                    staged,
                    aliases,
                    if_content_type=expected,
                    move_aliases=moves,
                )
            self.send_json(200, artifact.to_dict())
            return
        if not path.startswith(_ARTIFACTS_PREFIX):
            raise StoreHttpError(404, "not found")
        owner = self.authenticate()
        artifact_id = _validate_artifact_id(path[len(_ARTIFACTS_PREFIX) :])
        store = self._store_server.store
        store.verify_artifact_owner(artifact_id, owner)
        with self._stage_request_body(lambda: store.get_artifact(artifact_id)) as (
            content_type,
            staged,
        ):
            artifact = store.replace_artifact(artifact_id, owner, content_type, staged)
        self.send_json(200, artifact.to_dict())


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
