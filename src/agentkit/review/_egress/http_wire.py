"""HTTP/1.1 wire parsing, HTTPS forwarding, and response framing for the egress proxy."""

from __future__ import annotations

import http.client
import ipaddress
import os
import shutil
import socket
import ssl
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlsplit

_MAX_HEADER_BYTES = 64 * 1024
_DEFAULT_UPSTREAM_TIMEOUT = 60.0
_LOCAL_HOST_SUFFIXES: tuple[str, ...] = (".localhost", ".local", ".internal")
PUBLIC_READ_METHODS: frozenset[str] = frozenset({"GET", "HEAD"})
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
_ORIG_CREATE_DEFAULT_CONTEXT = ssl.create_default_context
_SSL_CONTEXT_LOCK = threading.Lock()
_SSL_CONTEXT_CACHE_KEY: tuple[str | None, str | None] | None = None
_SSL_CONTEXT_CACHE: ssl.SSLContext | None = None
_HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "expect",
    }
)


ResolvedAddress = tuple[int, int, int, tuple[Any, ...]]


class BlockedHostError(ValueError):
    """Raised when an upstream host targets a local or non-public address."""


@dataclass(frozen=True, slots=True)
class UpstreamRequest:
    """Validated outbound HTTP request passed to the HTTPS forwarder."""

    method: str
    host: str
    target: str
    headers: tuple[tuple[str, str], ...]
    body: bytes
    resolved_addrs: tuple[ResolvedAddress, ...] | None = None


@dataclass(frozen=True, slots=True)
class UpstreamResponse:
    """Upstream HTTP response returned to the Unix-socket client."""

    status: int
    reason: str
    headers: tuple[tuple[str, str], ...]
    body: bytes | http.client.HTTPResponse
    connection: http.client.HTTPConnection | None = None
    on_close: Callable[[], None] | None = None

    def close(self) -> None:
        if self.on_close is not None:
            self.on_close()
            return
        if not isinstance(self.body, bytes):
            self.body.close()
        if self.connection is not None:
            self.connection.close()


UpstreamForwarder = Callable[[UpstreamRequest], UpstreamResponse]


class BadHttpRequest(ValueError):
    """HTTP/1.x framing or validation error mapped to a client error response."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def is_public_ip(raw: str) -> bool:
    """Return True only for globally routable unicast IPv4/IPv6 addresses."""
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.scope_id is not None or ip.sixtofour is not None:
            return False
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


def resolve_public_addrs(host: str, port: int = 443) -> tuple[ResolvedAddress, ...]:
    """Resolve host once and reject any local or non-public address."""
    bare = host.rstrip(".").lower()
    if not bare or bare == "localhost" or bare.endswith(_LOCAL_HOST_SUFFIXES):
        raise BlockedHostError(f"upstream host {host!r} is not a public host")
    try:
        ipaddress.ip_address(bare)
    except ValueError:
        pass
    else:
        if not is_public_ip(bare):
            raise BlockedHostError(f"upstream host {host!r} is not a public host")
    infos = socket.getaddrinfo(bare, port, type=socket.SOCK_STREAM)
    if not infos:
        raise OSError(f"no addresses resolved for {host!r}")
    addrs: list[ResolvedAddress] = []
    for family, socktype, proto, _canonname, sockaddr in infos:
        if family not in (socket.AF_INET, socket.AF_INET6) or not is_public_ip(
            str(sockaddr[0])
        ):
            raise BlockedHostError(
                f"upstream host {host!r} resolved to a non-public address"
            )
        addrs.append((int(family), int(socktype), proto, sockaddr))
    return tuple(dict.fromkeys(addrs))


def _parse_host_header(raw_host: str) -> str:
    value = raw_host.strip().lower()
    if not value or any(ch in value for ch in " \t\r\n/@"):
        raise BadHttpRequest(400, f"invalid Host header: {raw_host!r}")
    if value.startswith("["):
        close = value.find("]")
        if close <= 1:
            raise BadHttpRequest(400, f"invalid Host header: {raw_host!r}")
        host_part = value[1:close]
        rest = value[close + 1 :]
        if rest:
            if not rest.startswith(":"):
                raise BadHttpRequest(400, f"invalid Host header: {raw_host!r}")
            port_part = rest[1:]
            if port_part not in ("80", "443"):
                raise BadHttpRequest(
                    403, f"disallowed upstream port in Host: {raw_host!r}"
                )
        try:
            ipaddress.IPv6Address(host_part)
        except ValueError as exc:
            raise BadHttpRequest(400, f"invalid Host header: {raw_host!r}") from exc
        return host_part
    if "]" in value:
        raise BadHttpRequest(400, f"invalid Host header: {raw_host!r}")
    if ":" in value:
        host_part, _, port_part = value.rpartition(":")
        if port_part not in ("80", "443") or not host_part or ":" in host_part:
            raise BadHttpRequest(403, f"disallowed upstream port in Host: {raw_host!r}")
        value = host_part
    return value


def _read_body(
    rfile: Any,
    te_vals: list[str],
    cl_vals: list[str],
    max_body_bytes: int,
) -> bytes:
    if te_vals:
        if te_vals != ["chunked"]:
            raise BadHttpRequest(400, f"unsupported Transfer-Encoding: {te_vals!r}")
        chunks: list[bytes] = []
        total = 0
        while True:
            size_line: bytes = rfile.readline(1024)
            if not size_line.endswith(b"\n"):
                raise BadHttpRequest(400, "invalid chunked encoding size line")
            size_tok = size_line.split(b";", 1)[0].strip()
            try:
                chunk_size = int(size_tok, 16)
            except ValueError as exc:
                raise BadHttpRequest(400, "invalid chunk size") from exc
            if chunk_size < 0:
                raise BadHttpRequest(400, "negative chunk size")
            if chunk_size == 0:
                while True:
                    trailer: bytes = rfile.readline(4096)
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            total += chunk_size
            if total > max_body_bytes:
                raise BadHttpRequest(
                    413, f"request body exceeds {max_body_bytes} bytes"
                )
            data: bytes = rfile.read(chunk_size)
            if len(data) != chunk_size:
                raise BadHttpRequest(400, "truncated chunked body")
            crlf: bytes = rfile.read(2)
            if crlf not in (b"\r\n", b"\n"):
                raise BadHttpRequest(400, "missing chunk terminator")
            chunks.append(data)
        return b"".join(chunks)

    if not cl_vals:
        return b""
    if len(set(cl_vals)) != 1:
        raise BadHttpRequest(400, "conflicting Content-Length headers")
    try:
        length = int(cl_vals[0])
    except ValueError as exc:
        raise BadHttpRequest(400, "invalid Content-Length") from exc
    if length < 0:
        raise BadHttpRequest(400, "negative Content-Length")
    if length > max_body_bytes:
        raise BadHttpRequest(413, f"request body exceeds {max_body_bytes} bytes")
    if length == 0:
        return b""
    body: bytes = rfile.read(length)
    if len(body) != length:
        raise BadHttpRequest(400, "truncated request body")
    return body


def read_http_request(
    rfile: Any, wfile: Any, max_body_bytes: int
) -> tuple[str, str, str, str, list[tuple[str, str]], bytes] | None:
    """Parse one HTTP/1.x request from rfile (supporting chunked & 100-continue)."""
    raw_line: bytes = rfile.readline(_MAX_HEADER_BYTES + 1)
    if not raw_line:
        return None
    if len(raw_line) > _MAX_HEADER_BYTES or not raw_line.endswith(b"\n"):
        raise BadHttpRequest(400, "malformed or oversized HTTP request line")
    parts = raw_line.decode("latin-1").rstrip("\r\n").split(" ")
    if len(parts) != 3 or not parts[2].startswith("HTTP/1."):
        raise BadHttpRequest(400, "malformed HTTP/1.x request line")
    method, raw_target, _version = parts
    if not method or not method.isalpha():
        raise BadHttpRequest(400, f"invalid HTTP method: {method!r}")

    headers: list[tuple[str, str]] = []
    total_header_bytes = len(raw_line)
    while True:
        hline: bytes = rfile.readline(_MAX_HEADER_BYTES + 1)
        if not hline:
            raise BadHttpRequest(400, "truncated HTTP headers")
        total_header_bytes += len(hline)
        if total_header_bytes > _MAX_HEADER_BYTES or not hline.endswith(b"\n"):
            raise BadHttpRequest(431, "HTTP headers exceed size limit")
        stripped = hline.rstrip(b"\r\n")
        if not stripped:
            break
        colon = stripped.find(b":")
        if colon <= 0:
            raise BadHttpRequest(400, "malformed HTTP header line")
        name = stripped[:colon].decode("latin-1").strip()
        val = stripped[colon + 1 :].decode("latin-1").strip()
        if not name or any(ch in name for ch in " \t\r\n"):
            raise BadHttpRequest(400, "invalid HTTP header name")
        headers.append((name, val))

    host_vals = [v for k, v in headers if k.lower() == "host"]
    if len(host_vals) > 1:
        raise BadHttpRequest(400, "duplicate Host header")
    header_host = _parse_host_header(host_vals[0]) if host_vals else ""

    if raw_target.startswith(("http://", "https://")):
        parsed = urlsplit(raw_target)
        url_host = _parse_host_header(parsed.netloc)
        if header_host and header_host != url_host:
            raise BadHttpRequest(400, "Host header disagrees with request URI")
        host = url_host
        path = parsed.path or "/"
        query = parsed.query
    elif raw_target.startswith("/"):
        if not header_host:
            raise BadHttpRequest(400, "missing Host header")
        parsed = urlsplit(raw_target)
        host = header_host
        path = parsed.path or "/"
        query = parsed.query
    else:
        raise BadHttpRequest(400, f"unsupported request target: {raw_target!r}")

    te_vals = [v.lower() for k, v in headers if k.lower() == "transfer-encoding"]
    cl_vals = [v for k, v in headers if k.lower() == "content-length"]
    if te_vals and cl_vals:
        raise BadHttpRequest(400, "ambiguous Transfer-Encoding and Content-Length")

    expect_vals = [v.lower() for k, v in headers if k.lower() == "expect"]
    if any(v == "100-continue" for v in expect_vals):
        wfile.write(b"HTTP/1.1 100 Continue\r\n\r\n")
        wfile.flush()

    body = _read_body(rfile, te_vals, cl_vals, max_body_bytes)
    return method.upper(), host, path, query, headers, body


def _default_ssl_context() -> ssl.SSLContext:
    factory = ssl.create_default_context
    if factory is not _ORIG_CREATE_DEFAULT_CONTEXT:
        return factory()
    key = (os.environ.get("SSL_CERT_FILE"), os.environ.get("SSL_CERT_DIR"))
    global _SSL_CONTEXT_CACHE_KEY, _SSL_CONTEXT_CACHE
    with _SSL_CONTEXT_LOCK:
        if _SSL_CONTEXT_CACHE is not None and _SSL_CONTEXT_CACHE_KEY == key:
            return _SSL_CONTEXT_CACHE
        ctx = factory()
        _SSL_CONTEXT_CACHE_KEY = key
        _SSL_CONTEXT_CACHE = ctx
        return ctx


def public_read_headers(
    headers: Iterable[tuple[str, str]],
) -> tuple[tuple[str, str], ...]:
    """Filter headers to the credential-free allowlist for public reads and redirects."""
    return tuple((k, v) for k, v in headers if k.lower() in _PUBLIC_READ_HEADERS)


def build_redirect_request(
    request: UpstreamRequest,
    response: UpstreamResponse,
    *,
    preserve_host: str | None = None,
) -> UpstreamRequest | None:
    """Return a credential-stripped HTTPS redirect hop, or None to pass the response through."""
    if (
        request.method not in PUBLIC_READ_METHODS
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
        request.method, host, target, public_read_headers(request.headers), b""
    )


def is_json_content_type(headers: Iterable[tuple[str, str]]) -> bool:
    """Return True when Content-Type is absent, application/json, or +json."""
    raw = next((v for k, v in headers if k.lower() == "content-type"), None)
    if raw is None:
        return True
    ctype = raw.split(";", 1)[0].strip().lower()
    return not ctype or ctype == "application/json" or ctype.endswith("+json")


def read_bounded_stream(
    stream: http.client.HTTPResponse, limit: int
) -> tuple[bytearray, bool]:
    """Read at most limit + 1 bytes from stream; return (buffer, reached_eof)."""
    buf = bytearray()
    while len(buf) <= limit:
        chunk = stream.read(min(64 * 1024, limit + 1 - len(buf)))
        if not chunk:
            return buf, True
        buf.extend(chunk)
    return buf, False


class _PinnedHTTPSConnection(http.client.HTTPConnection):
    """TLS HTTPConnection pinned to pre-validated socket addresses."""

    def __init__(
        self,
        host: str,
        port: int,
        addrs: tuple[ResolvedAddress, ...],
        *,
        timeout: float,
        context: ssl.SSLContext,
    ) -> None:
        super().__init__(host, port, timeout=timeout)
        self._addrs = addrs
        self._context = context
        self.connected_addr: ResolvedAddress | None = None

    def connect(self) -> None:
        last_err: OSError | None = None
        for addr in self._addrs:
            family, socktype, proto, sockaddr = addr
            sock: socket.socket | None = None
            try:
                sock = socket.socket(family, socktype, proto)
                if self.timeout is not None:
                    sock.settimeout(self.timeout)
                sock.connect(sockaddr)
            except OSError as exc:
                last_err = exc
                if sock is not None:
                    sock.close()
                continue
            try:
                self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
                self.connected_addr = addr
                return
            except BaseException:
                sock.close()
                raise
        raise last_err or OSError(f"no upstream addresses for {self.host!r}")


def _send_upstream_request(
    conn: http.client.HTTPConnection, req: UpstreamRequest
) -> http.client.HTTPResponse:
    conn.putrequest(req.method, req.target, skip_host=True, skip_accept_encoding=True)
    conn.putheader("Host", f"[{req.host}]" if ":" in req.host else req.host)
    for name, val in req.headers:
        low = name.lower()
        if low in _HOP_BY_HOP_HEADERS or low in ("host", "content-length"):
            continue
        conn.putheader(name, val)
    if req.body or req.method in ("POST", "PUT", "PATCH"):
        conn.putheader("Content-Length", str(len(req.body)))
    conn.endheaders(req.body if req.body else None)
    return conn.getresponse()


def default_https_forwarder(
    req: UpstreamRequest,
    *,
    timeout: float = _DEFAULT_UPSTREAM_TIMEOUT,
) -> UpstreamResponse:
    """Forward one validated request upstream over HTTPS (port 443)."""
    context = _default_ssl_context()
    conn: http.client.HTTPConnection = (
        _PinnedHTTPSConnection(
            req.host, 443, req.resolved_addrs, timeout=timeout, context=context
        )
        if req.resolved_addrs is not None
        else http.client.HTTPSConnection(
            req.host, 443, timeout=timeout, context=context
        )
    )
    try:
        resp = _send_upstream_request(conn, req)
        return UpstreamResponse(
            resp.status, resp.reason, tuple(resp.getheaders()), resp, conn
        )
    except BaseException:
        conn.close()
        raise


def write_http_response(
    wfile: Any,
    *,
    status: int,
    reason: str,
    headers: Iterable[tuple[str, str]],
    body: bytes | http.client.HTTPResponse,
    omit_body: bool = False,
    prefix: bytes | bytearray = b"",
) -> None:
    """Write one HTTP/1.1 response preserving upstream Content-Length on HEAD."""
    lines: list[bytes] = [f"HTTP/1.1 {status} {reason}\r\n".encode("latin-1")]
    no_body_status = status in (204, 304) or (100 <= status < 200)
    for name, val in headers:
        low = name.lower()
        if low in _HOP_BY_HOP_HEADERS:
            continue
        if low == "content-length" and (not omit_body or no_body_status):
            continue
        lines.append(f"{name}: {val}\r\n".encode("latin-1"))
    length = len(body) if isinstance(body, bytes) else (None if prefix else body.length)
    if not omit_body and not no_body_status:
        if length is None:
            lines.append(b"Transfer-Encoding: chunked\r\n")
        else:
            lines.append(f"Content-Length: {length}\r\n".encode("latin-1"))
    lines.append(b"Connection: close\r\n\r\n")
    wfile.write(b"".join(lines))
    if not omit_body and not no_body_status:
        if isinstance(body, bytes):
            wfile.write(body)
        elif length is not None:
            shutil.copyfileobj(body, wfile, length=64 * 1024)
        else:
            if prefix:
                for off in range(0, len(prefix), 64 * 1024):
                    part = bytes(prefix[off : off + 64 * 1024])
                    wfile.write(f"{len(part):x}\r\n".encode("ascii"))
                    wfile.write(part)
                    wfile.write(b"\r\n")
            while chunk := body.read(64 * 1024):
                wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                wfile.write(chunk)
                wfile.write(b"\r\n")
            wfile.write(b"0\r\n\r\n")
    wfile.flush()
