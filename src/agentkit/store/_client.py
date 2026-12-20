"""Stdlib HTTP client and host configuration loader for `agentkit store`."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import stat
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit.agent._limits import default_host_config_path
from agentkit.store._errors import (
    StoreAuthError,
    StoreConfigError,
    StoreConflictError,
    StoreError,
    StoreForbiddenError,
    StoreLimitError,
    StoreNotFoundError,
)
from agentkit.store._models import validate_aliases, validate_artifact_id

STORE_URL_ENV = "AGENTKIT_STORE_URL"
STORE_TOKEN_FILE_ENV = "AGENTKIT_STORE_TOKEN_FILE"
DEFAULT_TIMEOUT_SECONDS = 60.0


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        return None


_OPENER = urllib.request.build_opener(_NoRedirectHandler())


@dataclass(frozen=True, slots=True)
class StoreClientConfig:
    """Resolved remote store URL and bearer token for CLI and SDK calls."""

    url: str
    token: str
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS


def _validate_base_url(raw: str) -> str:
    cleaned = raw.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or any(ch.isspace() or ord(ch) < 0x20 for ch in cleaned)
    ):
        raise StoreConfigError(f"invalid store URL: {raw!r}")
    if parsed.scheme == "http" and parsed.hostname not in {
        "127.0.0.1",
        "localhost",
        "::1",
    }:
        raise StoreConfigError(
            f"store URL must use https for non-loopback hosts: {raw!r}"
        )
    return cleaned


def read_token_file(path: Path) -> str:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise StoreConfigError(f"cannot read store token file {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise StoreConfigError(f"store token file is not a regular file: {path}")
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            token = fh.read().strip()
    except StoreConfigError:
        raise
    except Exception as exc:
        raise StoreConfigError(f"cannot read store token file {path}: {exc}") from exc
    if not token or any(ch.isspace() for ch in token):
        raise StoreConfigError(f"invalid token in {path}")
    return token


def _load_host_store_section(config_path: Path | None) -> dict[str, Any]:
    path = default_host_config_path() if config_path is None else config_path
    if path is None:
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise StoreConfigError(f"cannot parse {path}: {exc}") from exc
    if not isinstance(raw, dict):
        return {}
    section = raw.get("store")
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise StoreConfigError(f"{path}: 'store' must be a JSON object")
    return section


def resolve_client_config(
    *,
    url: str | None = None,
    token_file: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    config_path: Path | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> StoreClientConfig:
    """Resolve store URL and token from explicit args, env vars, or `~/.agentkit/config.json`."""
    env_map = os.environ if env is None else env
    section = _load_host_store_section(config_path)

    raw_url = (
        url
        or env_map.get(STORE_URL_ENV)
        or (section.get("url") if isinstance(section.get("url"), str) else None)
    )
    if not raw_url:
        raise StoreConfigError(
            "store URL is not configured (set store.url in ~/.agentkit/config.json)"
        )
    resolved_url = _validate_base_url(raw_url)

    resolved_token_file: Path | None = None
    if token_file is not None:
        resolved_token_file = Path(token_file).expanduser()
    elif env_map.get(STORE_TOKEN_FILE_ENV, "").strip():
        resolved_token_file = Path(env_map[STORE_TOKEN_FILE_ENV].strip()).expanduser()
    elif isinstance(section.get("tokenFile"), str) and section["tokenFile"].strip():
        resolved_token_file = Path(section["tokenFile"].strip()).expanduser()
    if resolved_token_file is None:
        raise StoreConfigError(
            "store token is not configured (set store.tokenFile in ~/.agentkit/config.json)"
        )
    return StoreClientConfig(
        url=resolved_url,
        token=read_token_file(resolved_token_file),
        timeout_seconds=timeout_seconds,
    )


def _encode_header_json(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return "b64:" + base64.b64encode(raw).decode("ascii")


def _raise_http_error(exc: urllib.error.HTTPError) -> None:
    try:
        body = exc.read(4096).decode("utf-8", errors="replace")
        parsed = json.loads(body)
        msg = str(parsed.get("error") or body)
    except (OSError, ValueError, TypeError, AttributeError):
        msg = f"HTTP {exc.code}"
    if exc.code == 401:
        raise StoreAuthError(msg) from exc
    if exc.code == 403:
        raise StoreForbiddenError(msg) from exc
    if exc.code == 404:
        raise StoreNotFoundError(msg) from exc
    if exc.code == 409:
        raise StoreConflictError(msg) from exc
    if exc.code == 413:
        raise StoreLimitError(msg) from exc
    if exc.code == 400:
        raise StoreConfigError(msg) from exc
    raise StoreError(f"store request failed ({exc.code}): {msg}") from exc


class StoreClient:
    """Authenticated HTTP client for the centralized artifact and transcript store."""

    def __init__(self, config: StoreClientConfig) -> None:
        self._config = config

    @property
    def scope_key(self) -> str:
        digest = hashlib.sha256(self._config.token.encode("utf-8")).hexdigest()[:12]
        return f"{self._config.url}|{digest}"

    def _headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._config.token}"}
        if extra:
            headers.update(extra)
        return headers

    def _request_raw(
        self,
        method: str,
        path: str,
        *,
        data: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        authenticated: bool = True,
    ) -> tuple[bytes, Mapping[str, str]]:
        req_headers = self._headers(headers) if authenticated else dict(headers or {})
        if data is not None:
            req_headers["Content-Length"] = str(len(data))
        req = urllib.request.Request(
            self._config.url + path,
            data=data,
            headers=req_headers,
            method=method,
        )
        try:
            with _OPENER.open(req, timeout=self._config.timeout_seconds) as resp:
                return resp.read(), dict(resp.headers.items())
        except urllib.error.HTTPError as exc:
            _raise_http_error(exc)
            raise
        except urllib.error.URLError as exc:
            raise StoreError(f"store unreachable: {exc.reason}") from exc

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        data: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        authenticated: bool = True,
    ) -> dict[str, Any]:
        raw, _ = self._request_raw(
            method, path, data=data, headers=headers, authenticated=authenticated
        )
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise StoreError("store returned non-object JSON response")
        return parsed

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/v1/health", authenticated=False)

    def put_bytes(
        self,
        data: bytes,
        *,
        kind: str = "blob",
        filename: str | None = None,
        content_type: str | None = None,
        meta: Mapping[str, Any] | None = None,
        aliases: Sequence[tuple[str, str]] = (),
        artifact_id: str | None = None,
    ) -> dict[str, Any]:
        headers: dict[str, str] = {"X-Artifact-Kind": kind}
        if filename:
            headers["X-Artifact-Filename"] = _encode_header_json(filename)
        if content_type:
            headers["X-Artifact-Content-Type"] = content_type
        if meta is not None:
            headers["X-Artifact-Meta"] = _encode_header_json(dict(meta))
        if aliases:
            clean = validate_aliases(aliases)
            headers["X-Artifact-Aliases"] = _encode_header_json(
                [[ns, ext] for ns, ext in clean]
            )
        if artifact_id is not None:
            aid = validate_artifact_id(artifact_id)
            return self._request_json(
                "PUT", f"/v1/artifacts/{aid}", data=data, headers=headers
            )
        return self._request_json("POST", "/v1/artifacts", data=data, headers=headers)

    def get_bytes(self, artifact_id: str) -> tuple[bytes, Mapping[str, str]]:
        aid = validate_artifact_id(artifact_id)
        return self._request_raw("GET", f"/v1/artifacts/{aid}")

    def meta(self, artifact_id: str) -> dict[str, Any]:
        aid = validate_artifact_id(artifact_id)
        return self._request_json("GET", f"/v1/artifacts/{aid}/meta")

    def bind_aliases(
        self, artifact_id: str, aliases: Sequence[tuple[str, str]]
    ) -> dict[str, Any]:
        aid = validate_artifact_id(artifact_id)
        clean = validate_aliases(aliases)
        body = json.dumps(
            {"aliases": [[ns, ext] for ns, ext in clean]}, ensure_ascii=False
        ).encode("utf-8")
        return self._request_json(
            "PUT",
            f"/v1/artifacts/{aid}/aliases",
            data=body,
            headers={"Content-Type": "application/json"},
        )

    def resolve(
        self, target: str, *, namespace: str | None = None
    ) -> list[dict[str, Any]]:
        params = {"id": target}
        if namespace is not None:
            params["namespace"] = namespace
        query = urllib.parse.urlencode(params)
        payload = self._request_json("GET", f"/v1/resolve?{query}")
        matches = payload.get("matches", [])
        return list(matches) if isinstance(matches, list) else []

    def view(
        self,
        target: str,
        *,
        view: str = "messages",
        limit: int | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, str] = {"view": view}
        if limit is not None:
            params["limit"] = str(limit)
        if namespace is not None:
            params["namespace"] = namespace
        quoted = urllib.parse.quote(target, safe="")
        query = urllib.parse.urlencode(params)
        return self._request_json("GET", f"/v1/view/{quoted}?{query}")
