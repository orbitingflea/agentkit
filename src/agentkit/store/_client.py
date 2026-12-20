"""Streaming stdlib HTTP client for the authenticated artifact store."""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import quote, urlparse

from agentkit.store._types import (
    CHUNK_SIZE,
    ArtifactMeta,
    StoreError,
    default_config_path,
)

URL_ENV = "AGENTKIT_STORE_URL"
TOKEN_ENV = "AGENTKIT_STORE_TOKEN"


def load_client(
    config_path: Path | None = None, *, timeout: float = 60.0
) -> StoreClient:
    """Create a StoreClient from environment variables or store.json."""
    url = os.environ.get(URL_ENV)
    token = os.environ.get(TOKEN_ENV)
    if not url or not token:
        path = config_path or default_config_path()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise StoreError(f"store not configured: missing {path}") from exc
        except (OSError, ValueError) as exc:
            raise StoreError(f"could not read {path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise StoreError(f"{path}: expected JSON object")
        if not url:
            val = raw.get("url")
            url = val if isinstance(val, str) else ""
        if not token:
            val = raw.get("token")
            token = val if isinstance(val, str) else ""
    return StoreClient(url, token, timeout=timeout)


class StoreClient:
    """Client for uploading, updating, and downloading authenticated artifacts."""

    def __init__(self, base_url: str, token: str, *, timeout: float = 60.0) -> None:
        parsed = urlparse(base_url.strip().rstrip("/"))
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise StoreError(f"invalid store URL: {base_url!r}")
        clean_token = token.strip()
        if not clean_token or any(ch in clean_token for ch in "\r\n\0 "):
            raise StoreError("invalid store token")
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port
        self._base_path = parsed.path.rstrip("/")
        self._token = clean_token
        self._timeout = timeout

    def _connect(self) -> http.client.HTTPConnection:
        if self._scheme == "https":
            return http.client.HTTPSConnection(
                self._host, self._port, timeout=self._timeout
            )
        return http.client.HTTPConnection(self._host, self._port, timeout=self._timeout)

    def _auth_headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._token}"}
        if extra:
            headers.update(extra)
        return headers

    def _url_path(self, suffix: str) -> str:
        return f"{self._base_path}{suffix}"

    @staticmethod
    def _error_from_response(resp: http.client.HTTPResponse) -> StoreError:
        body = resp.read(4096).decode("utf-8", errors="replace").strip()
        message = body or resp.reason
        try:
            parsed = json.loads(body)
            if isinstance(parsed, dict) and isinstance(parsed.get("error"), str):
                message = parsed["error"]
        except ValueError:
            pass
        return StoreError(f"HTTP {resp.status}: {message}", status=resp.status)

    def health(self) -> dict[str, Any]:
        conn = self._connect()
        try:
            conn.request(
                "GET", self._url_path("/v1/health"), headers=self._auth_headers()
            )
            resp = conn.getresponse()
            if resp.status != 200:
                raise self._error_from_response(resp)
            data = json.loads(resp.read().decode("utf-8"))
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise StoreError(f"health request failed: {exc}") from exc
        finally:
            conn.close()
        if not isinstance(data, dict):
            raise StoreError("invalid health response")
        return data

    def _upload_stream(
        self,
        stream: BinaryIO,
        size: int,
        *,
        artifact_id: str | None,
        content_type: str,
    ) -> ArtifactMeta:
        method = "POST" if artifact_id is None else "PUT"
        suffix = (
            "/v1/artifacts"
            if artifact_id is None
            else f"/v1/artifacts/{quote(artifact_id, safe='')}"
        )
        headers = self._auth_headers(
            {"Content-Type": content_type, "Content-Length": str(size)}
        )
        conn = self._connect()
        try:
            conn.putrequest(method, self._url_path(suffix))
            for key, value in headers.items():
                conn.putheader(key, value)
            conn.endheaders()
            remaining = size
            while remaining > 0:
                chunk = stream.read(min(CHUNK_SIZE, remaining))
                if not chunk:
                    raise StoreError("input file shrank during upload")
                conn.send(chunk)
                remaining -= len(chunk)
            resp = conn.getresponse()
            if resp.status not in (200, 201):
                raise self._error_from_response(resp)
            data = json.loads(resp.read().decode("utf-8"))
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise StoreError(f"upload failed: {exc}") from exc
        finally:
            conn.close()
        if not isinstance(data, dict):
            raise StoreError("invalid upload response")
        return ArtifactMeta.from_dict(data)

    def put_file(
        self,
        src: Path,
        *,
        artifact_id: str | None = None,
        content_type: str = "application/octet-stream",
    ) -> ArtifactMeta:
        with src.open("rb") as fh:
            size = os.fstat(fh.fileno()).st_size
            return self._upload_stream(
                fh, size, artifact_id=artifact_id, content_type=content_type
            )

    def put_bytes(
        self,
        data: bytes,
        *,
        artifact_id: str | None = None,
        content_type: str = "application/octet-stream",
    ) -> ArtifactMeta:
        return self._upload_stream(
            io.BytesIO(data),
            len(data),
            artifact_id=artifact_id,
            content_type=content_type,
        )

    def _download(
        self, artifact_id: str, write_chunk: Callable[[bytes], object]
    ) -> ArtifactMeta:
        suffix = f"/v1/artifacts/{quote(artifact_id, safe='')}"
        conn = self._connect()
        try:
            conn.request("GET", self._url_path(suffix), headers=self._auth_headers())
            resp = conn.getresponse()
            if resp.status != 200:
                raise self._error_from_response(resp)
            expected_sha = resp.getheader("X-Artifact-Sha256")
            content_type = resp.getheader("Content-Type") or "application/octet-stream"
            if not expected_sha:
                raise StoreError("server response missing X-Artifact-Sha256")
            hasher = hashlib.sha256()
            total = 0
            while chunk := resp.read(CHUNK_SIZE):
                write_chunk(chunk)
                hasher.update(chunk)
                total += len(chunk)
        except (OSError, http.client.HTTPException) as exc:
            raise StoreError(f"download failed: {exc}") from exc
        finally:
            conn.close()
        actual_sha = hasher.hexdigest()
        if actual_sha != expected_sha:
            raise StoreError(
                f"digest mismatch for {artifact_id}: expected {expected_sha}, got {actual_sha}"
            )
        return ArtifactMeta(
            artifact_id=artifact_id,
            sha256=actual_sha,
            size=total,
            content_type=content_type,
        )

    def get_bytes(self, artifact_id: str) -> tuple[bytes, ArtifactMeta]:
        buf = bytearray()
        meta = self._download(artifact_id, buf.extend)
        return bytes(buf), meta

    def get_to_file(self, artifact_id: str, dst: Path) -> ArtifactMeta:
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                meta = self._download(artifact_id, fh.write)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, dst)
            return meta
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
