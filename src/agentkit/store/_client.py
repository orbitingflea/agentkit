"""Thin HTTP client for the artifact store."""

from __future__ import annotations

import http.client
import json
import os
import shutil
import tempfile
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import IO, BinaryIO

from agentkit.store._tokens import default_client_config_path, load_client_config
from agentkit.store._types import Artifact, ClientConfig, StoreError, StoreHttpError

_CHUNK_SIZE = 64 * 1024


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
    except OSError:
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

    def __init__(self, url: str, token: str, *, timeout: float = 60.0) -> None:
        self.url = url.rstrip("/")
        self._token = token
        self._timeout = timeout
        self._opener = urllib.request.build_opener(_NoRedirect)

    @classmethod
    def from_config(
        cls,
        config_path: Path | None = None,
        *,
        timeout: float = 60.0,
    ) -> StoreClient:
        """Build a client from the configured store credential file."""
        cfg = resolve_client_config(config_path)
        return cls(cfg.url, cfg.token, timeout=timeout)

    def _auth_headers(
        self,
        extra: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._token}"}
        if extra:
            headers.update(extra)
        return headers

    def _send_artifact(
        self,
        method: str,
        path: str,
        body: bytes | BinaryIO,
        size: int,
        content_type: str,
    ) -> Artifact:
        headers = self._auth_headers(
            {
                "Content-Type": content_type,
                "Content-Length": str(size),
            }
        )
        req = urllib.request.Request(
            f"{self.url}{path}",
            data=body,
            headers=headers,
            method=method,
        )
        try:
            with self._opener.open(req, timeout=self._timeout) as resp:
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
        return Artifact.from_dict(payload)

    def upload_bytes(
        self,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> Artifact:
        """Upload raw bytes as a new artifact and return its metadata."""
        return self._send_artifact(
            "POST", "/v1/artifacts", data, len(data), content_type
        )

    def upload_file(
        self,
        path: Path,
        *,
        content_type: str = "application/octet-stream",
    ) -> Artifact:
        """Stream a local file as a new artifact and return its metadata."""
        size = path.stat().st_size
        with path.open("rb") as handle:
            return self._send_artifact(
                "POST", "/v1/artifacts", handle, size, content_type
            )

    def replace_bytes(
        self,
        artifact_id: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> Artifact:
        """Overwrite an existing artifact owned by this token with raw bytes."""
        return self._send_artifact(
            "PUT",
            f"/v1/artifacts/{artifact_id}",
            data,
            len(data),
            content_type,
        )

    def replace_file(
        self,
        artifact_id: str,
        path: Path,
        *,
        content_type: str = "application/octet-stream",
    ) -> Artifact:
        """Overwrite an existing artifact owned by this token from a local file."""
        size = path.stat().st_size
        with path.open("rb") as handle:
            return self._send_artifact(
                "PUT",
                f"/v1/artifacts/{artifact_id}",
                handle,
                size,
                content_type,
            )

    def download_bytes(self, artifact_id: str) -> bytes:
        """Download an artifact's raw bytes by ID."""
        req = urllib.request.Request(
            f"{self.url}/v1/artifacts/{artifact_id}",
            headers=self._auth_headers(),
            method="GET",
        )
        try:
            with self._opener.open(req, timeout=self._timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            raise StoreHttpError(exc.code, _extract_error_message(exc)) from exc
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            raise StoreError(f"store download failed: {exc}") from exc

    def download_file(self, artifact_id: str, out_path: Path) -> int:
        """Stream an artifact into out_path atomically and return bytes written."""
        req = urllib.request.Request(
            f"{self.url}/v1/artifacts/{artifact_id}",
            headers=self._auth_headers(),
            method="GET",
        )
        try:
            with self._opener.open(req, timeout=self._timeout) as resp:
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
        except urllib.error.HTTPError as exc:
            raise StoreHttpError(exc.code, _extract_error_message(exc)) from exc
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            raise StoreError(f"store download failed: {exc}") from exc
