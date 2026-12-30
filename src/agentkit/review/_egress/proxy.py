"""Transparent Unix-socket HTTP proxy gating outbound GitHub API writes."""

from __future__ import annotations

import contextlib
import dataclasses
import http.client
import math
import os
import socket
import socketserver
import tempfile
import threading
from collections.abc import Iterable, Mapping
from pathlib import Path
from urllib.parse import urljoin, urlsplit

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
from agentkit.review._egress.http_wire import (
    BadHttpRequest,
    BlockedHostError,
    SpooledBody,
    UpstreamForwarder,
    UpstreamRequest,
    UpstreamResponse,
    _path_stat_sig,
    _StatSig,
    default_https_forwarder,
    read_bounded_response,
    read_request_body,
    read_request_head,
    resolve_public_addrs,
    response_may_be_json,
    write_http_response,
)
from agentkit.review._egress.release_asset import (
    RELEASE_ASSET_MAX_BYTES,
    inspect_large_release_asset,
    is_release_asset_upload,
)
from agentkit.review._egress.unix_socket import (
    accept_unix,
    bind_unix,
    connect_unix,
    is_unix_socket,
)
from agentkit.review._workflow.privacy import CHECK_ERRORS, execute_privacy_check

_DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024
_DEFAULT_CLIENT_TIMEOUT = 30.0
_MAX_REDIRECTS = 10
_PUBLIC_READ_METHODS: frozenset[str] = frozenset({"GET", "HEAD"})
_REDIRECT_STATUSES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_PUBLIC_READ_HEADERS: frozenset[str] = frozenset(
    {
        "accept",
        "accept-encoding",
        "accept-language",
        "cache-control",
        "if-match",
        "if-modified-since",
        "if-none-match",
        "if-range",
        "if-unmodified-since",
        "range",
        "user-agent",
    }
)


def _public_read_headers(
    headers: Iterable[tuple[str, str]],
) -> tuple[tuple[str, str], ...]:
    return tuple((k, v) for k, v in headers if k.lower() in _PUBLIC_READ_HEADERS)


def _redirect_request(
    request: UpstreamRequest,
    response: UpstreamResponse,
    *,
    preserve_host: str | None = None,
) -> UpstreamRequest | None:
    if (
        request.method not in _PUBLIC_READ_METHODS
        or request.body
        or response.status not in _REDIRECT_STATUSES
    ):
        return None
    locations = [v for k, v in response.headers if k.lower() == "location"]
    if len(locations) != 1:
        return None
    raw_location = locations[0].strip()
    if not raw_location or any(ch in raw_location for ch in "\r\n"):
        return None
    base_host = f"[{request.host}]" if ":" in request.host else request.host
    try:
        url = urlsplit(urljoin(f"https://{base_host}{request.target}", raw_location))
        port = url.port
    except ValueError:
        return None
    if (
        url.scheme.lower() != "https"
        or url.username is not None
        or url.password is not None
    ):
        return None
    host = (url.hostname or "").lower()
    if (
        port not in (None, 443)
        or not host
        or any(ch in host for ch in " \t\r\n/@\\")
        or (preserve_host is not None and host.rstrip(".") == preserve_host.rstrip("."))
    ):
        return None
    target = url.path or "/"
    if url.query:
        target = f"{target}?{url.query}"
    if any(ch in target for ch in "\r\n"):
        return None
    return UpstreamRequest(
        request.method, host, target, _public_read_headers(request.headers), b""
    )


def _prepare_socket_path(socket_path: Path) -> None:
    parent = socket_path.parent
    try:
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError as exc:
        raise ConfigError(
            f"cannot prepare proxy socket directory {parent}: {exc}"
        ) from exc
    try:
        is_socket = is_unix_socket(str(socket_path))
    except FileNotFoundError:
        return
    except OSError as exc:
        raise ConfigError(f"cannot inspect proxy socket {socket_path}: {exc}") from exc
    if not is_socket:
        raise ConfigError(
            f"proxy socket path exists and is not a socket: {socket_path}"
        )
    try:
        connect_unix(str(socket_path), timeout=0.5).close()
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


class _ProxyHandler(socketserver.StreamRequestHandler):
    def _proxy(self) -> PrivacyProxyServer:
        assert isinstance(self.server, PrivacyProxyServer)
        return self.server

    def setup(self) -> None:
        super().setup()
        timeout = self._proxy().client_timeout
        if timeout is not None:
            self.connection.settimeout(timeout)

    def _write_response(
        self,
        *,
        status: int,
        reason: str,
        headers: Iterable[tuple[str, str]],
        body: bytes | http.client.HTTPResponse,
        prefix: Iterable[bytes] = (),
        omit_body: bool = False,
    ) -> None:
        with contextlib.suppress(OSError, http.client.HTTPException):
            write_http_response(
                self.wfile,
                status=status,
                reason=reason,
                headers=headers,
                body=body,
                prefix=prefix,
                omit_body=omit_body,
            )

    def handle(self) -> None:
        proxy = self._proxy()
        try:
            head = read_request_head(self.rfile)
            if head is None:
                return
            method, host, path, query, headers = head
            body = read_request_body(
                self.rfile,
                self.wfile,
                headers,
                max_memory_bytes=proxy.max_body_bytes,
                max_body_bytes=(
                    RELEASE_ASSET_MAX_BYTES
                    if is_release_asset_upload(method, host, path)
                    else proxy.max_body_bytes
                ),
            )
        except BadHttpRequest as exc:
            self._send_json_error(exc.status, exc.message, is_graphql=False)
            return
        except OSError:
            return
        try:
            self._handle_request(method, host, path, query, headers, body)
        finally:
            if isinstance(body, SpooledBody):
                body.close()

    def _handle_request(
        self,
        method: str,
        host: str,
        path: str,
        query: str,
        headers: list[tuple[str, str]],
        body: bytes | SpooledBody,
    ) -> None:
        proxy = self._proxy()
        is_graphql = method == "POST" and path.rstrip("/") == "/graphql"
        target = f"{path}?{query}" if query else path

        try:
            allowed_hosts, allowed_pr_head_owners = proxy.effective_proxy_policy()
        except AgentKitReviewError as exc:
            self._send_json_error(
                503,
                f"Blocked by privacy gate (config error): {exc}",
                is_graphql=is_graphql,
                omit_body=method == "HEAD",
            )
            return
        if host not in allowed_hosts:
            if method not in _PUBLIC_READ_METHODS or body:
                self._send_json_error(
                    403,
                    f"Blocked by privacy gate: upstream host {host!r} is not allowed",
                    is_graphql=is_graphql,
                    omit_body=method == "HEAD",
                )
                return
            self._forward_and_write(
                UpstreamRequest(
                    method, host, target, _public_read_headers(headers), b""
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
            if isinstance(body, SpooledBody):
                plan = inspect_large_release_asset(
                    host=host,
                    path=path,
                    query=query,
                    content_type=content_type,
                    content_encoding=content_encoding,
                    body=body,
                )
            else:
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
            inspect_payload = (
                plan.pr_head_redacted_payload
                if plan.pr_head_owner is not None
                and plan.pr_head_redacted_payload is not None
                and plan.pr_head_owner in allowed_pr_head_owners
                else plan.canonical_payload
            )
            blocked = proxy.check_payload(inspect_payload, plan.repo_slug)
            if blocked is not None:
                self._send_json_error(*blocked, is_graphql=is_graphql)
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
                    redirect = _redirect_request(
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
                prefix: tuple[bytes, ...] = ()
                if (
                    observe
                    and request.method != "HEAD"
                    and 200 <= response.status < 300
                    and response.status != 204
                    and response_may_be_json(response.headers)
                ):
                    observed: bytes | None
                    if isinstance(payload, bytes):
                        observed = payload
                    else:
                        observed, prefix = read_bounded_response(
                            payload, _OBSERVE_RESPONSE_CAP
                        )
                    if observed is not None:
                        payload = observed
                        encodings = [
                            v
                            for k, v in response.headers
                            if k.lower() == "content-encoding"
                        ]
                        proxy.node_cache.observe_response(
                            path, ", ".join(encodings) or None, observed
                        )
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

            self._write_response(
                status=response.status,
                reason=response.reason,
                headers=response.headers,
                body=payload,
                prefix=prefix,
                omit_body=request.method == "HEAD",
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
            507: "Insufficient Storage",
        }
        body = format_block_response(message, is_graphql=is_graphql)
        headers: tuple[tuple[str, str], ...] = (
            ("Content-Type", "application/json; charset=utf-8"),
        )
        if omit_body:
            headers = (*headers, ("Content-Length", str(len(body))))
        self._write_response(
            status=status,
            reason=reasons.get(status, "Error"),
            headers=headers,
            body=body,
            omit_body=omit_body,
        )


class _ThreadingUnixServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    """``socketserver.ThreadingUnixStreamServer``, which Windows Python lacks."""

    def __init__(
        self, path: str, handler: type[socketserver.BaseRequestHandler]
    ) -> None:
        socketserver.BaseServer.__init__(self, path, handler)
        self.socket = bind_unix(path)
        try:
            self.server_activate()
        except OSError:
            self.server_close()
            raise

    def get_request(self) -> tuple[socket.socket, str]:
        return accept_unix(self.socket), ""


class PrivacyProxyServer(_ThreadingUnixServer):
    """Multi-threaded Unix-socket HTTP proxy enforcing host privacy policy on GitHub writes."""

    daemon_threads = True

    def __init__(
        self,
        socket_path: Path,
        *,
        host_config: Path | None = None,
        extra_allowed_hosts: Iterable[str] = (),
        forwarder: UpstreamForwarder | None = None,
        runner_override: Mapping[str, RunnerFn] | None = None,
        max_body_bytes: int = _DEFAULT_MAX_BODY_BYTES,
        client_timeout: float | None = _DEFAULT_CLIENT_TIMEOUT,
    ) -> None:
        if client_timeout is not None and (
            not math.isfinite(client_timeout) or client_timeout <= 0
        ):
            raise ValueError("client_timeout must be positive or None")
        self.socket_path = Path(socket_path)
        self.host_config = host_config
        self.extra_allowed_hosts = frozenset(
            h.strip().lower() for h in extra_allowed_hosts if h.strip()
        )
        self.forwarder: UpstreamForwarder = forwarder or default_https_forwarder
        self.runner_override = runner_override
        self.max_body_bytes = max_body_bytes
        self.client_timeout = client_timeout
        self.node_cache = RepoNodeCache()
        self._policy_lock = threading.Lock()
        self._policy_cache: (
            tuple[Path, _StatSig | None, frozenset[str], frozenset[str]] | None
        ) = None
        _prepare_socket_path(self.socket_path)
        try:
            super().__init__(str(self.socket_path), _ProxyHandler)
        except OSError as exc:
            raise ConfigError(
                f"cannot bind proxy socket {self.socket_path}: {exc}"
            ) from exc

    def _host_config_path(self) -> Path | None:
        if self.host_config is not None:
            return self.host_config
        if os.environ.get("HOME") == "":
            return None
        expanded = os.path.expanduser(DEFAULT_HOST_CONFIG)
        path = Path(expanded)
        return path if path.is_absolute() else None

    def effective_proxy_policy(self) -> tuple[frozenset[str], frozenset[str]]:
        """Return effective allowed upstream hosts and PR head owners from host config."""
        target = self._host_config_path()
        if target is None:
            return self.extra_allowed_hosts, frozenset()
        sig = _path_stat_sig(target)
        cached = self._policy_cache
        if cached is not None and cached[0] == target and cached[1] == sig:
            return cached[2], cached[3]
        with self._policy_lock:
            sig = _path_stat_sig(target)
            cached = self._policy_cache
            if cached is not None and cached[0] == target and cached[1] == sig:
                return cached[2], cached[3]
            hosts = self.extra_allowed_hosts
            pr_head_owners: frozenset[str] = frozenset()
            if sig is not None:
                cfg = load_host_config(target)
                hosts = hosts.union(cfg.privacy_check.proxy_allowed_hosts)
                pr_head_owners = cfg.privacy_check.proxy_allowed_pr_head_owners
            self._policy_cache = (target, sig, hosts, pr_head_owners)
            return hosts, pr_head_owners

    def effective_allowed_hosts(self) -> frozenset[str]:
        return self.effective_proxy_policy()[0]

    def check_payload(
        self, canonical_payload: bytes, repo_slug: str | None
    ) -> tuple[int, str] | None:
        """Return the HTTP status and message that block a write, or None to let it pass."""
        try:
            with tempfile.TemporaryDirectory(prefix="agentkit-review-proxy-") as td:
                req_file = Path(td) / "request.json"
                req_file.write_bytes(canonical_payload)
                result = execute_privacy_check(
                    PathTarget(Path(td)),
                    host_config=self.host_config,
                    attachments={},
                    runner_override=self.runner_override,
                    repo_slug=repo_slug,
                )
        except CHECK_ERRORS as exc:
            return (
                503,
                f"Blocked by privacy gate (checker failed): {type(exc).__name__}: {exc}",
            )

        if result.status != "ok" or result.choice is None:
            detail = result.reason or result.status
            return 503, f"Blocked by privacy gate (checker {result.status}): {detail}"

        if result.choice == PRIVACY_PASS_CHOICE:
            return None

        msg = f"Blocked by privacy gate: {result.reason}"
        if result.recheck_hint:
            msg = f"{msg}\n{result.recheck_hint}"
        return 403, msg

    def server_close(self) -> None:
        try:
            super().server_close()
        finally:
            with contextlib.suppress(OSError):
                if is_unix_socket(str(self.socket_path)):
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
