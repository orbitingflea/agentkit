"""Thin HTTP client for the artifact store."""

from __future__ import annotations

import gzip
import http.client
import io
import json
import os
import shutil
import ssl
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import IO, Any, BinaryIO

from agentkit._store_access._delta import DELTA_ENCODING, can_delta, write_delta
from agentkit._store_access._tokens import (
    default_client_config_path,
    load_client_config,
)
from agentkit._store_access._types import (
    ENCODED_UPLOAD_PREFIX,
    ENCODED_UPLOADS_HEADER,
    MAX_QUERY_ALIASES,
    Artifact,
    ClientConfig,
    StoreError,
    StoreHttpError,
)

_CHUNK_SIZE = 64 * 1024
_GZIP_LEVEL = 6
_TIMEOUT = 60.0
_MAX_ALIAS_QUERY_BYTES = 4096
_EARLY_CLOSE_ERRORS = (BrokenPipeError, ConnectionResetError, ssl.SSLEOFError)
_StatSig = tuple[int, int, int, int, int]
_DirSig = tuple[_StatSig, tuple[tuple[str, _StatSig | None], ...]]
_SslCacheKey = tuple[
    str | None, str | None, _StatSig | None, str | None, _DirSig | None
]
_DEFAULT_SSL_CONTEXT_FACTORY = ssl.create_default_context
_SSL_CONTEXT_LOCK = threading.Lock()
_SSL_CONTEXT_CACHE: tuple[_SslCacheKey, ssl.SSLContext] | None = None


def _stat_sig(path: str | None) -> _StatSig | None:
    if not path:
        return None
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _dir_sig(path: str) -> _DirSig | None:
    dir_stat = _stat_sig(path)
    if dir_stat is None:
        return None
    try:
        with os.scandir(path) as entries:
            items = sorted((entry.name, _stat_sig(entry.path)) for entry in entries)
    except (OSError, ValueError):
        return None
    return (dir_stat, tuple(items))


def _ssl_context_key() -> _SslCacheKey | None:
    paths = ssl.get_default_verify_paths()
    if paths.openssl_capath_env in os.environ:
        return None
    capath_sig: _DirSig | None = None
    if paths.capath is not None:
        capath_sig = _dir_sig(paths.capath)
        if capath_sig is None:
            return None
    return (
        os.environ.get(paths.openssl_cafile_env),
        paths.cafile,
        _stat_sig(paths.cafile),
        paths.capath,
        capath_sig,
    )


def _new_https_ssl_context() -> ssl.SSLContext:
    context = _DEFAULT_SSL_CONTEXT_FACTORY()
    context.set_alpn_protocols(["http/1.1"])
    if context.post_handshake_auth is not None:
        context.post_handshake_auth = True
    return context


def _default_ssl_context() -> ssl.SSLContext:
    global _SSL_CONTEXT_CACHE
    if ssl.create_default_context is not _DEFAULT_SSL_CONTEXT_FACTORY:
        return ssl.create_default_context()
    if sys.platform == "win32" or os.environ.get("SSLKEYLOGFILE"):
        return _new_https_ssl_context()
    with _SSL_CONTEXT_LOCK:
        key = _ssl_context_key()
        if key is None:
            return _new_https_ssl_context()
        if _SSL_CONTEXT_CACHE is not None and _SSL_CONTEXT_CACHE[0] == key:
            return _SSL_CONTEXT_CACHE[1]
        context = _new_https_ssl_context()
        _SSL_CONTEXT_CACHE = (key, context)
        return context


class _EarlyHTTPConnection(http.client.HTTPConnection):
    _early_stop = False

    def send(self, data: Any) -> None:
        if self._early_stop:
            return
        try:
            super().send(data)
        except _EARLY_CLOSE_ERRORS:
            self._early_stop = True


class _EarlyHTTPSConnection(http.client.HTTPSConnection, _EarlyHTTPConnection):
    pass


class _EarlyHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        return self.do_open(_EarlyHTTPConnection, req)


class _EarlyHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(
        self,
        debuglevel: int = 0,
        context: ssl.SSLContext | None = None,
    ) -> None:
        urllib.request.AbstractHTTPHandler.__init__(self, debuglevel)
        self._context = context

    def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
        context = self._context if self._context is not None else _default_ssl_context()
        return self.do_open(_EarlyHTTPSConnection, req, context=context)


class _ExactReader:
    def __init__(self, source: IO[bytes], remaining: int) -> None:
        self._source = source
        self._remaining = remaining

    def read(self, size: int = -1) -> bytes:
        if self._remaining <= 0:
            if self._source.read(1):
                raise StoreError("upload source changed during transfer")
            return b""
        limit = self._remaining + 1 if size < 0 or size >= self._remaining else size
        chunk = self._source.read(limit)
        if not chunk or len(chunk) > self._remaining:
            raise StoreError("upload source changed during transfer")
        self._remaining -= len(chunk)
        return chunk


class _PrefixedReader:
    def __init__(self, prefix: bytes, body: _ExactReader) -> None:
        self._prefix = memoryview(prefix)
        self._offset = 0
        self._body = body

    def read(self, size: int = -1) -> bytes:
        if self._offset < len(self._prefix):
            end = (
                len(self._prefix)
                if size < 0
                else min(len(self._prefix), self._offset + size)
            )
            chunk = bytes(self._prefix[self._offset : end])
            self._offset = end
            return chunk
        return self._body.read(size)


def _pack(source: IO[bytes], packed: IO[bytes], *, prefix: bytes = b"") -> None:
    with gzip.open(packed, "wb", compresslevel=_GZIP_LEVEL) as packer:
        if prefix:
            packer.write(prefix)
        shutil.copyfileobj(source, packer, _CHUNK_SIZE)
    packed.seek(0)


@contextmanager
def _open_upload_source(
    source: bytes | Path | IO[bytes],
) -> Generator[IO[bytes]]:
    if isinstance(source, bytes):
        yield io.BytesIO(source)
        return
    opened = source.open("rb") if isinstance(source, Path) else nullcontext(source)
    with opened as raw:
        if raw.seekable():
            yield raw
            return
        with tempfile.TemporaryFile() as spooled:
            shutil.copyfileobj(raw, spooled, _CHUNK_SIZE)
            spooled.seek(0)
            yield spooled


def _encoded_path(path: str) -> str:
    assert path.startswith("/v1/")
    return f"{ENCODED_UPLOAD_PREFIX}{path.removeprefix('/v1/')}"


def _artifact_path(artifact_id: str) -> str:
    try:
        encoded = urllib.parse.quote(artifact_id, safe="")
    except UnicodeEncodeError as exc:
        raise StoreError(f"invalid artifact id: {exc}") from exc
    return f"/v1/artifacts/{encoded}"


def _alias_query(
    aliases: Sequence[str],
    *,
    move_aliases: Sequence[str] = (),
    if_content_type: str | None = None,
) -> str:
    if not aliases:
        return ""
    params = [("alias", alias) for alias in aliases]
    params.extend(("move_alias", alias) for alias in move_aliases)
    if if_content_type is not None:
        params.append(("if_content_type", if_content_type))
    return "?" + urllib.parse.urlencode(params)


def _alias_metadata_line(
    aliases: Sequence[str],
    *,
    move_aliases: Sequence[str] = (),
    if_content_type: str | None = None,
) -> bytes:
    meta: dict[str, object] = {"aliases": list(aliases)}
    if move_aliases:
        meta["move_aliases"] = list(move_aliases)
    if if_content_type is not None:
        meta["if_content_type"] = if_content_type
    return json.dumps(meta, separators=(",", ":")).encode("utf-8") + b"\n"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        return None


def resolve_client_config_path(config_path: Path | None = None) -> Path:
    """Resolve the single client config file path from flag, AGENTKIT_STORE_CONFIG, or default."""
    if config_path is not None:
        return config_path
    env_path = os.environ.get("AGENTKIT_STORE_CONFIG")
    if env_path:
        return Path(env_path)
    return default_client_config_path()


def resolve_client_config(config_path: Path | None = None) -> ClientConfig:
    """Load the resolved client config file."""
    return load_client_config(resolve_client_config_path(config_path))


def _extract_error_message(exc: urllib.error.HTTPError) -> str:
    fallback = exc.reason if isinstance(exc.reason, str) else ""
    try:
        raw = exc.read().decode("utf-8", errors="replace").strip()
    except (OSError, http.client.HTTPException):
        return fallback
    if not raw:
        return fallback
    try:
        parsed = json.loads(raw)
    except ValueError:
        return raw
    if isinstance(parsed, dict) and isinstance(parsed.get("error"), str):
        return parsed["error"]
    return raw


class StoreClient:
    """HTTP client for uploading, replacing, and downloading store artifacts."""

    def __init__(self, url: str, token: str) -> None:
        self.url = url.rstrip("/")
        self._token = token
        self._encoded_uploads: bool | None = None
        self._opener = urllib.request.build_opener(
            _NoRedirect, _EarlyHTTPHandler, _EarlyHTTPSHandler
        )

    @classmethod
    def from_config(cls, config_path: Path | None = None) -> StoreClient:
        """Build a client from the configured store credential file."""
        cfg = resolve_client_config(config_path)
        return cls(cfg.url, cfg.token)

    def _auth_headers(
        self,
        extra: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._token}"}
        if extra:
            headers.update(extra)
        return headers

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | IO[bytes] | _ExactReader | _PrefixedReader | None = None,
        size: int | None = None,
        content_type: str | None = None,
        content_encoding: str | None = None,
        content_sha256: str | None = None,
    ) -> dict[str, Any]:
        extra: dict[str, str] = {}
        if content_sha256 is not None:
            extra["Content-SHA256"] = content_sha256
        if content_encoding is not None:
            extra["Content-Encoding"] = content_encoding
        if content_type is not None:
            extra["Content-Type"] = content_type
        if size is not None:
            extra["Content-Length"] = str(size)
        req = urllib.request.Request(
            f"{self.url}{path}",
            data=body,
            headers=self._auth_headers(extra),
            method=method,
        )
        try:
            with self._opener.open(req, timeout=_TIMEOUT) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise StoreHttpError(exc.code, _extract_error_message(exc)) from exc
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            OSError,
            ValueError,
        ) as exc:
            raise StoreError(f"store request failed: {exc}") from exc
        if not isinstance(payload, dict):
            raise StoreError("invalid JSON response from store server")
        return payload

    def request_json(
        self, method: str, path: str, payload: Mapping[str, object] | None = None
    ) -> dict[str, Any]:
        """Send an optional JSON object and return the JSON object in the answer."""
        if payload is None:
            return self._request(method, path)
        body = json.dumps(payload).encode("utf-8")
        return self._request(
            method,
            path,
            body=body,
            size=len(body),
            content_type="application/json",
        )

    def _accepts_encoded_uploads(self) -> bool:
        if self._encoded_uploads is not None:
            return self._encoded_uploads
        try:
            with self._opener.open(f"{self.url}/healthz", timeout=_TIMEOUT) as resp:
                accepted = resp.headers.get(
                    ENCODED_UPLOADS_HEADER
                ) == ENCODED_UPLOAD_PREFIX.rstrip("/")
                self._encoded_uploads = accepted
                return accepted
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                self._encoded_uploads = False
            return False
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            raise StoreError(f"store request failed: {exc}") from exc

    def _fetch_signature(
        self, encoded_path: str, *, signature_aliases: Sequence[str] | None = None
    ) -> bytes | None:
        if signature_aliases is not None:
            body = json.dumps(
                {"aliases": list(signature_aliases)}, separators=(",", ":")
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{self.url}{encoded_path}/signature",
                data=body,
                headers=self._auth_headers(
                    {
                        "Content-Type": "application/json",
                        "Content-Length": str(len(body)),
                    }
                ),
                method="POST",
            )
            try:
                with self._opener.open(req, timeout=_TIMEOUT) as resp:
                    return bytes(resp.read())
            except urllib.error.HTTPError:
                return None
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                OSError,
                ValueError,
            ) as exc:
                raise StoreError(f"store download failed: {exc}") from exc
        parts = urllib.parse.urlsplit(encoded_path)
        signature_path = parts._replace(path=f"{parts.path}/signature").geturl()
        try:
            return self._download_with_content_type(signature_path)[0]
        except StoreHttpError:
            return None

    def _upload_delta(
        self,
        method: str,
        path: str,
        source: IO[bytes],
        content_type: str,
        *,
        prefix: bytes = b"",
        signature_aliases: Sequence[str] | None = None,
    ) -> Artifact | None:
        """Send only the changes, or return None if the server needs the whole content."""
        encoded_path = _encoded_path(path)
        signature = self._fetch_signature(
            encoded_path, signature_aliases=signature_aliases
        )
        if signature is None:
            return None
        with tempfile.TemporaryFile() as delta, tempfile.TemporaryFile() as packed:
            try:
                sha256 = write_delta(signature, source, delta)
            except (OSError, StoreError):
                return None
            delta.seek(0)
            _pack(delta, packed, prefix=prefix)
            try:
                payload = self._request(
                    method,
                    encoded_path,
                    body=packed,
                    size=os.fstat(packed.fileno()).st_size,
                    content_type=content_type,
                    content_encoding=DELTA_ENCODING,
                    content_sha256=sha256,
                )
            except StoreHttpError as exc:
                if exc.status in (404, 413, 415, 422):
                    return None
                raise
            return Artifact.from_dict(payload)

    def _upload(
        self,
        method: str,
        path: str,
        source: bytes | Path | IO[bytes],
        content_type: str,
        *,
        prefix: bytes = b"",
        signature_aliases: Sequence[str] | None = None,
    ) -> Artifact:
        with _open_upload_source(source) as body:
            start = body.tell()
            if (method == "PUT" or signature_aliases is not None) and can_delta():
                artifact = self._upload_delta(
                    method,
                    path,
                    body,
                    content_type,
                    prefix=prefix,
                    signature_aliases=signature_aliases,
                )
                if artifact is not None:
                    return artifact
                body.seek(start)
            raw_size = body.seek(0, os.SEEK_END) - start
            body.seek(start)
            total_size = len(prefix) + raw_size
            if self._accepts_encoded_uploads():
                with tempfile.TemporaryFile() as packed:
                    _pack(body, packed, prefix=prefix)
                    packed_size = os.fstat(packed.fileno()).st_size
                    if packed_size < total_size:
                        try:
                            payload = self._request(
                                method,
                                _encoded_path(path),
                                body=packed,
                                size=packed_size,
                                content_type=content_type,
                                content_encoding="gzip",
                            )
                            return Artifact.from_dict(payload)
                        except StoreHttpError as exc:
                            if exc.status != 404:
                                raise
                body.seek(start)
            exact = _ExactReader(body, raw_size)
            payload = self._request(
                method,
                path,
                body=_PrefixedReader(prefix, exact) if prefix else exact,
                size=total_size,
                content_type=content_type,
            )
            return Artifact.from_dict(payload)

    def _upsert_by_aliases(
        self,
        aliases: Sequence[str],
        source: bytes | Path | BinaryIO,
        *,
        content_type: str,
        if_content_type: str | None = None,
        move_aliases: Sequence[str] = (),
    ) -> Artifact:
        total_aliases = len(aliases) + len(move_aliases)
        query = (
            None
            if aliases and total_aliases > MAX_QUERY_ALIASES
            else _alias_query(
                aliases, move_aliases=move_aliases, if_content_type=if_content_type
            )
        )
        if query is None or (aliases and len(query) > _MAX_ALIAS_QUERY_BYTES):
            with _open_upload_source(source) as body:
                start = body.tell()
                try:
                    return self._upload(
                        "POST",
                        "/v1/aliases",
                        body,
                        content_type,
                        prefix=_alias_metadata_line(
                            aliases,
                            move_aliases=move_aliases,
                            if_content_type=if_content_type,
                        ),
                        signature_aliases=aliases,
                    )
                except StoreHttpError as exc:
                    if exc.status != 404 or query is None:
                        raise
                body.seek(start)
                return self._upload("PUT", f"/v1/aliases{query}", body, content_type)
        return self._upload("PUT", f"/v1/aliases{query}", source, content_type)

    def upload_file(
        self,
        path: Path | bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> Artifact:
        """Stream a local file or raw bytes as a new artifact and return its metadata."""
        return self._upload("POST", "/v1/artifacts", path, content_type)

    def replace_file(
        self,
        artifact_id: str,
        path: Path | bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> Artifact:
        """Overwrite an existing artifact owned by this token from a local file or bytes."""
        return self._upload("PUT", _artifact_path(artifact_id), path, content_type)

    def upsert_bytes_by_aliases(
        self,
        aliases: Sequence[str],
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
        move_aliases: Sequence[str] = (),
    ) -> Artifact:
        """Upsert by fixed aliases and transfer any requested owned aliases."""
        return self._upsert_by_aliases(
            aliases,
            data,
            content_type=content_type,
            move_aliases=move_aliases,
        )

    def upsert_file_by_aliases(
        self,
        aliases: Sequence[str],
        path: Path | BinaryIO,
        *,
        content_type: str = "application/octet-stream",
        if_content_type: str | None = None,
        move_aliases: Sequence[str] = (),
    ) -> Artifact:
        """Stream to the fixed target and transfer owned aliases on success."""
        return self._upsert_by_aliases(
            aliases,
            path,
            content_type=content_type,
            if_content_type=if_content_type,
            move_aliases=move_aliases,
        )

    def bind_aliases(self, artifact_id: str, aliases: Sequence[str]) -> Artifact:
        """Bind additional external aliases to an existing artifact owned by this token."""
        payload = self.request_json(
            "POST",
            f"{_artifact_path(artifact_id)}/aliases",
            {"aliases": list(aliases)},
        )
        return Artifact.from_dict(payload)

    def resolve_alias(self, alias: str) -> Artifact:
        """Resolve an external alias to its artifact metadata."""
        payload = self.request_json("GET", f"/v1/aliases{_alias_query((alias,))}")
        return Artifact.from_dict(payload)

    @contextmanager
    def _open_download(self, path: str) -> Generator[Any]:
        req = urllib.request.Request(
            f"{self.url}{path}",
            headers=self._auth_headers(),
            method="GET",
        )
        try:
            with self._opener.open(req, timeout=_TIMEOUT) as resp:
                yield resp
        except urllib.error.HTTPError as exc:
            raise StoreHttpError(exc.code, _extract_error_message(exc)) from exc
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            OSError,
            ValueError,
        ) as exc:
            raise StoreError(f"store download failed: {exc}") from exc

    def _download_with_content_type(self, path: str) -> tuple[bytes, str]:
        with self._open_download(path) as resp:
            return resp.read(), resp.headers.get("Content-Type", "")

    def _download_file(self, path: str, out_path: Path) -> int:
        with self._open_download(path) as resp:
            raw_length = resp.headers.get("Content-Length")
            expected = (
                int(raw_length)
                if raw_length is not None and raw_length.isdigit()
                else None
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=".download-",
                dir=out_path.parent,
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as handle:
                    shutil.copyfileobj(resp, handle, _CHUNK_SIZE)
                    handle.flush()
                    written = handle.tell()
                if expected is not None and written != expected:
                    raise StoreError(
                        f"incomplete download: expected {expected} bytes, got {written}"
                    )
                os.replace(tmp_path, out_path)
                return written
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise

    def download_with_content_type(self, artifact_id: str) -> tuple[bytes, str]:
        """Download an artifact's raw bytes and Content-Type header by ID."""
        return self._download_with_content_type(_artifact_path(artifact_id))

    def download_bytes(self, artifact_id: str) -> bytes:
        """Download an artifact's raw bytes by ID."""
        return self._download_with_content_type(_artifact_path(artifact_id))[0]

    def download_file(self, artifact_id: str, out_path: Path) -> int:
        """Stream an artifact into out_path atomically and return bytes written."""
        return self._download_file(_artifact_path(artifact_id), out_path)

    def download_with_content_type_by_alias(self, alias: str) -> tuple[bytes, str]:
        """Download an artifact's raw bytes and Content-Type header by external alias."""
        return self._download_with_content_type(
            f"/v1/aliases/content{_alias_query((alias,))}"
        )

    def download_bytes_by_alias(self, alias: str) -> bytes:
        """Download an artifact's raw bytes by external alias."""
        return self._download_with_content_type(
            f"/v1/aliases/content{_alias_query((alias,))}"
        )[0]

    def download_file_by_alias(self, alias: str, out_path: Path) -> int:
        """Stream an artifact resolved by external alias into out_path atomically."""
        return self._download_file(
            f"/v1/aliases/content{_alias_query((alias,))}",
            out_path,
        )
