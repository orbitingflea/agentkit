"""Transparent Unix-socket HTTP proxy gating outbound GitHub API writes."""

from __future__ import annotations

import contextlib
import dataclasses
import http.client
import os
import socket
import socketserver
import sqlite3
import stat
import tempfile
import threading
from collections.abc import Iterable, Mapping
from pathlib import Path

from agentkit.review import AgentKitReviewError, ConfigError, PathTarget, RunnerFn
from agentkit.review._config import (
    DEFAULT_HOST_CONFIG,
    PRIVACY_PASS_CHOICE,
    load_host_config,
)
from agentkit.review._egress.github_http import (
    _OBSERVE_RESPONSE_CAP,
    MalformedWriteError,
    RepoNodeCache,
    format_block_response,
    inspect_github_request,
)
from agentkit.review._egress.http_pool import UpstreamConnectionPool
from agentkit.review._egress.http_wire import (
    PUBLIC_READ_METHODS,
    BadHttpRequest,
    BlockedHostError,
    UpstreamForwarder,
    UpstreamRequest,
    UpstreamResponse,
    build_redirect_request,
    is_json_content_type,
    public_read_headers,
    read_bounded_stream,
    read_http_request,
    resolve_public_addrs,
    write_http_response,
)
from agentkit.review._workflow.privacy import execute_privacy_check

_DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024
_DEFAULT_CLIENT_TIMEOUT = 30.0
_MAX_REDIRECTS = 10


def _resolve_host_config_path(host_config: Path | None) -> Path | None:
    if host_config is not None:
        return host_config
    if os.environ.get("HOME") == "":
        return None
    expanded = os.path.expanduser(DEFAULT_HOST_CONFIG)
    return Path(expanded) if expanded.startswith("/") else None


def _prepare_socket_path(socket_path: Path) -> None:
    parent = socket_path.parent
    try:
        if not parent.exists():
            parent.mkdir(mode=0o700, parents=True, exist_ok=False)
            os.chmod(parent, 0o700)
        elif not parent.is_dir():
            raise ConfigError(f"proxy socket parent is not a directory: {parent}")
    except FileExistsError:
        if not parent.is_dir():
            raise ConfigError(
                f"proxy socket parent is not a directory: {parent}"
            ) from None
    except OSError as exc:
        raise ConfigError(
            f"cannot prepare proxy socket directory {parent}: {exc}"
        ) from exc
    try:
        st = os.lstat(socket_path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise ConfigError(f"cannot inspect proxy socket {socket_path}: {exc}") from exc
    if not stat.S_ISSOCK(st.st_mode):
        raise ConfigError(
            f"proxy socket path exists and is not a socket: {socket_path}"
        )
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    probe.settimeout(0.5)
    try:
        probe.connect(str(socket_path))
    except (ConnectionRefusedError, FileNotFoundError):
        try:
            socket_path.unlink(missing_ok=True)
        except OSError as exc:
            raise ConfigError(
                f"cannot remove stale proxy socket {socket_path}: {exc}"
            ) from exc
    except OSError as exc:
        raise ConfigError(
            f"cannot probe existing proxy socket {socket_path}: {exc}"
        ) from exc
    else:
        raise ConfigError(f"privacy-proxy is already listening on {socket_path}")
    finally:
        probe.close()


class _ProxyHandler(socketserver.StreamRequestHandler):
    def _proxy(self) -> PrivacyProxyServer:
        assert isinstance(self.server, PrivacyProxyServer)
        return self.server

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(self._proxy().client_timeout)

    def handle(self) -> None:
        proxy = self._proxy()
        try:
            parsed = read_http_request(self.rfile, self.wfile, proxy.max_body_bytes)
        except BadHttpRequest as exc:
            self._send_json_error(exc.status, exc.message, is_graphql=False)
            return
        except OSError:
            return
        if parsed is None:
            return
        method, host, path, query, headers, body = parsed
        is_graphql = method == "POST" and path.rstrip("/") == "/graphql"
        target = f"{path}?{query}" if query else path

        allowed_hosts = proxy.effective_allowed_hosts()
        if host not in allowed_hosts:
            if method not in PUBLIC_READ_METHODS or body:
                self._send_json_error(
                    403,
                    f"Blocked by privacy gate: upstream host {host!r} is not allowed",
                    is_graphql=is_graphql,
                    omit_body=method == "HEAD",
                )
                return
            self._forward_and_write(
                UpstreamRequest(
                    method, host, target, public_read_headers(headers), b""
                ),
                path=path,
                observe=False,
                is_graphql=False,
                allowed_hosts=allowed_hosts,
            )
            return

        content_type = next(
            (v for k, v in headers if k.lower() == "content-type"), None
        )
        content_encodings = [v for k, v in headers if k.lower() == "content-encoding"]
        content_encoding = ", ".join(content_encodings) if content_encodings else None
        try:
            plan = inspect_github_request(
                method=method,
                host=host,
                path=path,
                query=query,
                content_type=content_type,
                content_encoding=content_encoding,
                body=body,
                node_cache=proxy.node_cache,
                max_bytes=proxy.max_body_bytes,
            )
        except MalformedWriteError as exc:
            self._send_json_error(
                403,
                f"Blocked by privacy gate: {exc}",
                is_graphql=is_graphql,
                omit_body=method == "HEAD",
            )
            return

        if plan is not None:
            blocked = proxy.check_payload(
                plan.canonical_payload, plan.repo_slug, is_graphql=plan.is_graphql
            )
            if blocked is not None:
                status, err_body = blocked
                with contextlib.suppress(OSError):
                    write_http_response(
                        self.wfile,
                        status=status,
                        reason="Forbidden" if status == 403 else "Service Unavailable",
                        headers=(("Content-Type", "application/json; charset=utf-8"),),
                        body=err_body,
                    )
                return

        self._forward_and_write(
            UpstreamRequest(method, host, target, tuple(headers), body),
            path=path,
            observe=plan is None,
            is_graphql=is_graphql,
            allowed_hosts=allowed_hosts,
        )

    def _forward_and_write(
        self,
        request: UpstreamRequest,
        *,
        path: str,
        observe: bool,
        is_graphql: bool,
        allowed_hosts: frozenset[str],
    ) -> None:
        proxy = self._proxy()
        hops = 0
        with contextlib.ExitStack() as stack:
            try:
                while True:
                    if request.host not in allowed_hosts:
                        request = dataclasses.replace(
                            request,
                            resolved_addrs=resolve_public_addrs(request.host, 443),
                        )
                    response = proxy.forwarder(request)
                    stack.callback(response.close)
                    preserve_host = (
                        request.host
                        if hops == 0 and request.host in allowed_hosts
                        else None
                    )
                    redirect = build_redirect_request(
                        request, response, preserve_host=preserve_host
                    )
                    if redirect is None:
                        break
                    hops += 1
                    if hops > _MAX_REDIRECTS:
                        self._send_json_error(
                            502,
                            f"Upstream request to {request.host} failed: too many redirects",
                            is_graphql=is_graphql,
                            omit_body=request.method == "HEAD",
                        )
                        return
                    stack.close()
                    request = redirect
                    observe = False
                payload = response.body
                prefix: bytes | bytearray = b""
                omit_body = request.method == "HEAD"
                no_body_status = response.status in (204, 304) or (
                    100 <= response.status < 200
                )
                should_observe = (
                    observe
                    and 200 <= response.status < 300
                    and not omit_body
                    and not no_body_status
                    and is_json_content_type(response.headers)
                )
                if should_observe:
                    encodings = [
                        v
                        for k, v in response.headers
                        if k.lower() == "content-encoding"
                    ]
                    encoding = ", ".join(encodings) or None
                    if isinstance(payload, bytes):
                        proxy.node_cache.observe_response(path, encoding, payload)
                    elif (
                        payload.length is None
                        or payload.length <= _OBSERVE_RESPONSE_CAP
                    ):
                        buffered, complete = read_bounded_stream(
                            payload, _OBSERVE_RESPONSE_CAP
                        )
                        if complete:
                            data = bytes(buffered)
                            proxy.node_cache.observe_response(path, encoding, data)
                            payload = data
                        else:
                            prefix = buffered
            except BlockedHostError as exc:
                self._send_json_error(
                    403,
                    f"Blocked by privacy gate: {exc}",
                    is_graphql=is_graphql,
                    omit_body=request.method == "HEAD",
                )
                return
            except (
                OSError,
                http.client.HTTPException,
                RuntimeError,
                ValueError,
            ) as exc:
                detail = f": {exc}" if hops == 0 else ""
                self._send_json_error(
                    502,
                    f"Upstream request to {request.host} failed: {type(exc).__name__}{detail}",
                    is_graphql=is_graphql,
                    omit_body=request.method == "HEAD",
                )
                return

            with contextlib.suppress(OSError, http.client.HTTPException):
                write_http_response(
                    self.wfile,
                    status=response.status,
                    reason=response.reason,
                    headers=response.headers,
                    body=payload,
                    omit_body=omit_body,
                    prefix=prefix,
                )

    def _send_json_error(
        self,
        status: int,
        message: str,
        *,
        is_graphql: bool,
        omit_body: bool = False,
    ) -> None:
        reasons = {
            400: "Bad Request",
            403: "Forbidden",
            413: "Payload Too Large",
            431: "Request Header Fields Too Large",
            502: "Bad Gateway",
            503: "Service Unavailable",
        }
        body = format_block_response(message, is_graphql=is_graphql)
        headers: tuple[tuple[str, str], ...] = (
            ("Content-Type", "application/json; charset=utf-8"),
        )
        if omit_body:
            headers = (*headers, ("Content-Length", str(len(body))))
        with contextlib.suppress(OSError):
            write_http_response(
                self.wfile,
                status=status,
                reason=reasons.get(status, "Error"),
                headers=headers,
                body=body,
                omit_body=omit_body,
            )


class PrivacyProxyServer(socketserver.ThreadingUnixStreamServer):
    """Multi-threaded Unix-socket HTTP proxy enforcing host privacy policy on GitHub writes."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        socket_path: Path,
        *,
        host_config: Path | None = None,
        extra_allowed_hosts: Iterable[str] = (),
        forwarder: UpstreamForwarder | None = None,
        runner_override: Mapping[str, RunnerFn] | None = None,
        max_body_bytes: int = _DEFAULT_MAX_BODY_BYTES,
        client_timeout: float = _DEFAULT_CLIENT_TIMEOUT,
    ) -> None:
        self.socket_path = Path(socket_path)
        self.host_config = host_config
        self.extra_allowed_hosts = frozenset(
            h.strip().lower() for h in extra_allowed_hosts if h.strip()
        )
        if forwarder is not None:
            self._pool: UpstreamConnectionPool | None = None
            self.forwarder: UpstreamForwarder = forwarder
        else:
            pool = UpstreamConnectionPool()
            self._pool = pool
            self.forwarder = pool.forward
        self.runner_override = runner_override
        self.max_body_bytes = max_body_bytes
        self.client_timeout = client_timeout
        self.node_cache = RepoNodeCache()
        self._allowed_hosts_lock = threading.Lock()
        self._allowed_hosts_key: (
            tuple[Path, tuple[int, int, int, int, int] | None] | None
        ) = None
        self._allowed_hosts_val: frozenset[str] | None = None
        _prepare_socket_path(self.socket_path)
        try:
            super().__init__(str(self.socket_path), _ProxyHandler)
            os.chmod(self.socket_path, 0o600)
        except OSError as exc:
            if self._pool is not None:
                self._pool.close()
            raise ConfigError(
                f"cannot bind proxy socket {self.socket_path}: {exc}"
            ) from exc

    def effective_allowed_hosts(self) -> frozenset[str]:
        target = _resolve_host_config_path(self.host_config)
        if target is None:
            return self.extra_allowed_hosts
        try:
            st = os.stat(target)
            stat_sig: tuple[int, int, int, int, int] | None = (
                st.st_dev,
                st.st_ino,
                st.st_mtime_ns,
                st.st_ctime_ns,
                st.st_size,
            )
        except OSError:
            stat_sig = None
        cache_key = (target, stat_sig)
        with self._allowed_hosts_lock:
            if (
                self._allowed_hosts_key == cache_key
                and self._allowed_hosts_val is not None
            ):
                return self._allowed_hosts_val
        if stat_sig is None:
            configured: frozenset[str] = frozenset()
        else:
            try:
                cfg = load_host_config(self.host_config)
                configured = frozenset(cfg.privacy_check.proxy_allowed_hosts)
            except AgentKitReviewError:
                return self.extra_allowed_hosts
        effective = configured | self.extra_allowed_hosts
        with self._allowed_hosts_lock:
            self._allowed_hosts_key = cache_key
            self._allowed_hosts_val = effective
        return effective

    def check_payload(
        self,
        canonical_payload: bytes,
        repo_slug: str | None,
        *,
        is_graphql: bool,
    ) -> tuple[int, bytes] | None:
        try:
            with tempfile.TemporaryDirectory(prefix="agentkit-review-proxy-") as td:
                os.chmod(td, 0o700)
                req_file = Path(td) / "request.json"
                req_file.write_bytes(canonical_payload)
                result = execute_privacy_check(
                    PathTarget(Path(td)),
                    host_config=self.host_config,
                    attachments={},
                    runner_override=self.runner_override,
                    repo_slug=repo_slug,
                )
        except (
            AgentKitReviewError,
            OSError,
            RuntimeError,
            ValueError,
            sqlite3.Error,
        ) as exc:
            msg = (
                f"Blocked by privacy gate (checker failed): {type(exc).__name__}: {exc}"
            )
            return 503, format_block_response(msg, is_graphql=is_graphql)

        if result.status != "ok" or result.choice is None:
            detail = result.reason or result.status
            msg = f"Blocked by privacy gate (checker {result.status}): {detail}"
            return 503, format_block_response(msg, is_graphql=is_graphql)

        if result.choice == PRIVACY_PASS_CHOICE:
            return None

        msg = f"Blocked by privacy gate: {result.reason}"
        if result.recheck_hint:
            msg = f"{msg}\n{result.recheck_hint}"
        return 403, format_block_response(msg, is_graphql=is_graphql)

    def server_close(self) -> None:
        try:
            super().server_close()
        finally:
            if self._pool is not None:
                self._pool.close()
            with contextlib.suppress(OSError):
                if self.socket_path.is_socket():
                    self.socket_path.unlink()


def serve_privacy_proxy(
    socket_path: Path,
    *,
    host_config: Path | None = None,
    extra_allowed_hosts: Iterable[str] = (),
) -> int:
    """Validate host config, bind the Unix socket, and serve until interrupted."""
    load_host_config(host_config)
    server = PrivacyProxyServer(
        socket_path,
        host_config=host_config,
        extra_allowed_hosts=extra_allowed_hosts,
    )
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        return 0
    finally:
        server.server_close()
    return 0


__all__ = [
    "PrivacyProxyServer",
    "UpstreamForwarder",
    "UpstreamRequest",
    "UpstreamResponse",
    "serve_privacy_proxy",
]
