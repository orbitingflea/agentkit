"""HTTP/1.1 wire parsing, HTTPS forwarding, and response framing for the egress proxy."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import http.client
import io
import ipaddress
import itertools
import os
import shutil
import socket
import ssl
import tempfile
import threading
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

_MAX_HEADER_BYTES = 64 * 1024
_STREAM_CHUNK_BYTES = 64 * 1024
_DEFAULT_UPSTREAM_TIMEOUT = 60.0
_UPLOAD_RESPONSE_TIMEOUT = 600.0
_LOCAL_HOST_SUFFIXES: tuple[str, ...] = (".localhost", ".local", ".internal")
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
_StatSig = tuple[int, int, int, int, int]
_DEFAULT_SSL_CONTEXT_FACTORY = ssl.create_default_context
_SSL_CONTEXT_LOCK = threading.Lock()
_SSL_CONTEXT_CACHE: (
    tuple[tuple[str | None, str | None, _StatSig | None], ssl.SSLContext] | None
) = None


def _path_stat_sig(path: str | os.PathLike[str]) -> _StatSig | None:
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _ssl_context_key() -> tuple[str | None, str | None, _StatSig | None]:
    cert_file = os.environ.get("SSL_CERT_FILE")
    cert_dir = os.environ.get("SSL_CERT_DIR")
    return (cert_file, cert_dir, _path_stat_sig(cert_file) if cert_file else None)


def _default_ssl_context() -> ssl.SSLContext:
    global _SSL_CONTEXT_CACHE
    if ssl.create_default_context is not _DEFAULT_SSL_CONTEXT_FACTORY:
        return ssl.create_default_context()
    key = _ssl_context_key()
    cached = _SSL_CONTEXT_CACHE
    if cached is not None and cached[0] == key:
        return cached[1]
    with _SSL_CONTEXT_LOCK:
        key = _ssl_context_key()
        cached = _SSL_CONTEXT_CACHE
        if cached is not None and cached[0] == key:
            return cached[1]
        context = _DEFAULT_SSL_CONTEXT_FACTORY()
        _SSL_CONTEXT_CACHE = (key, context)
        return context


class BlockedHostError(ValueError):
    """Raised when an upstream host targets a local or non-public address."""


@dataclass(frozen=True, slots=True)
class SpooledBody:
    """Request body held in an unlinked temporary file until close()."""

    file: io.RawIOBase
    size: int
    sha256: str

    def close(self) -> None:
        self.file.close()


@dataclass(frozen=True, slots=True)
class UpstreamRequest:
    """Validated outbound HTTP request passed to the HTTPS forwarder."""

    method: str
    host: str
    target: str
    headers: tuple[tuple[str, str], ...]
    body: bytes | SpooledBody
    resolved_addrs: tuple[ResolvedAddress, ...] | None = None


@dataclass(frozen=True, slots=True)
class UpstreamResponse:
    """Upstream HTTP response returned to the Unix-socket client."""

    status: int
    reason: str
    headers: tuple[tuple[str, str], ...]
    body: bytes | http.client.HTTPResponse
    connection: http.client.HTTPConnection | None = None

    def close(self) -> None:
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
    infos = socket.getaddrinfo(bare, port, type=socket.SOCK_STREAM)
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


def _read_exactly(rfile: Any, length: int, error: str) -> Iterator[bytes]:
    while length:
        data: bytes = rfile.read(min(length, _STREAM_CHUNK_BYTES))
        if not data:
            raise BadHttpRequest(400, error)
        yield data
        length -= len(data)


def _body_chunks(
    rfile: Any,
    te_vals: list[str],
    cl_vals: list[str],
    max_body_bytes: int,
) -> Iterator[bytes]:
    if te_vals:
        if te_vals != ["chunked"]:
            raise BadHttpRequest(400, f"unsupported Transfer-Encoding: {te_vals!r}")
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
                    if not trailer.endswith(b"\n"):
                        raise BadHttpRequest(400, "truncated chunked trailer")
                    if trailer in (b"\r\n", b"\n"):
                        return
            total += chunk_size
            if total > max_body_bytes:
                raise BadHttpRequest(
                    413, f"request body exceeds {max_body_bytes} bytes"
                )
            yield from _read_exactly(rfile, chunk_size, "truncated chunked body")
            crlf: bytes = rfile.read(2)
            if crlf != b"\r\n":
                raise BadHttpRequest(400, "missing chunk terminator")

    if not cl_vals:
        return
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
    yield from _read_exactly(rfile, length, "truncated request body")


def _spool_body(chunks: Iterable[bytes]) -> SpooledBody:
    digest = hashlib.sha256()
    try:
        with contextlib.ExitStack() as cleanup:
            spool = cleanup.enter_context(
                tempfile.TemporaryFile(prefix="agentkit-review-upload-", buffering=0)
            )
            writer = io.BufferedWriter(spool)
            for chunk in chunks:
                digest.update(chunk)
                writer.write(chunk)
            size = writer.tell()
            writer.detach()
            body = SpooledBody(spool, size, digest.hexdigest())
            cleanup.pop_all()
            return body
    except OSError as exc:
        if exc.errno in (errno.ENOSPC, errno.EDQUOT):
            raise BadHttpRequest(
                507, "not enough temporary disk space for the upload"
            ) from exc
        raise


def read_request_body(
    rfile: Any,
    wfile: Any,
    headers: list[tuple[str, str]],
    *,
    max_memory_bytes: int,
    max_body_bytes: int,
) -> bytes | SpooledBody:
    """Read one body (chunked & 100-continue), spooling to disk above max_memory_bytes."""
    te_vals = [v.lower() for k, v in headers if k.lower() == "transfer-encoding"]
    cl_vals = [v for k, v in headers if k.lower() == "content-length"]
    if te_vals and cl_vals:
        raise BadHttpRequest(400, "ambiguous Transfer-Encoding and Content-Length")

    expect_vals = [v.lower() for k, v in headers if k.lower() == "expect"]
    if any(v == "100-continue" for v in expect_vals):
        wfile.write(b"HTTP/1.1 100 Continue\r\n\r\n")
        wfile.flush()

    chunks = _body_chunks(rfile, te_vals, cl_vals, max_body_bytes)
    buffered: list[bytes] = []
    size = 0
    for chunk in chunks:
        buffered.append(chunk)
        size += len(chunk)
        if size > max_memory_bytes:
            return _spool_body(itertools.chain(buffered, chunks))
    return b"".join(buffered)


def read_request_head(
    rfile: Any,
) -> tuple[str, str, str, str, list[tuple[str, str]]] | None:
    """Parse one HTTP/1.x request line and its headers, leaving the body unread."""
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

    return method.upper(), host, path, query, headers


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

    def connect(self) -> None:
        last_err: OSError | None = None
        for family, socktype, proto, sockaddr in self._addrs:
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
                return
            except BaseException:
                sock.close()
                raise
        raise last_err or OSError(f"no upstream addresses for {self.host!r}")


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
        conn.putrequest(
            req.method, req.target, skip_host=True, skip_accept_encoding=True
        )
        conn.putheader("Host", f"[{req.host}]" if ":" in req.host else req.host)
        for name, val in req.headers:
            low = name.lower()
            if low in _HOP_BY_HOP_HEADERS or low in ("host", "content-length"):
                continue
            conn.putheader(name, val)
        if isinstance(req.body, SpooledBody):
            conn.putheader("Content-Length", str(req.body.size))
            conn.blocksize = _STREAM_CHUNK_BYTES
            req.body.file.seek(0)
            with contextlib.suppress(BrokenPipeError):
                conn.endheaders(req.body.file)
            conn.sock.settimeout(_UPLOAD_RESPONSE_TIMEOUT)
        else:
            if req.body or req.method in ("POST", "PUT", "PATCH"):
                conn.putheader("Content-Length", str(len(req.body)))
            conn.endheaders(req.body if req.body else None)
        resp = conn.getresponse()
        return UpstreamResponse(
            resp.status, resp.reason, tuple(resp.getheaders()), resp, conn
        )
    except BaseException:
        conn.close()
        raise


def response_may_be_json(headers: Iterable[tuple[str, str]]) -> bool:
    """Return True when Content-Type is missing, application/json, or a +json media type."""
    ctype = next((v for k, v in headers if k.lower() == "content-type"), "")
    media = ctype.split(";", 1)[0].strip().lower()
    return not media or media == "application/json" or media.endswith("+json")


def read_bounded_response(
    body: http.client.HTTPResponse,
    limit: int,
) -> tuple[bytes | None, tuple[bytes, ...]]:
    """Read a response up to limit bytes, or return prefix chunks for streaming."""
    if body.length is not None:
        if body.length > limit:
            return None, ()
        return body.read(), ()
    chunks: list[bytes] = []
    total = 0
    while total <= limit:
        chunk = body.read(min(_STREAM_CHUNK_BYTES, limit + 1 - total))
        if not chunk:
            return (chunks[0] if len(chunks) == 1 else b"".join(chunks)), ()
        chunks.append(chunk)
        total += len(chunk)
    return None, tuple(chunks)


def _write_chunk(wfile: Any, chunk: bytes) -> None:
    wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
    wfile.write(chunk)
    wfile.write(b"\r\n")


def write_http_response(
    wfile: Any,
    *,
    status: int,
    reason: str,
    headers: Iterable[tuple[str, str]],
    body: bytes | http.client.HTTPResponse,
    prefix: Iterable[bytes] = (),
    omit_body: bool = False,
) -> None:
    """Write one HTTP/1.1 response preserving upstream Content-Length on HEAD."""
    prefix_chunks = tuple(chunk for chunk in prefix if chunk)
    lines: list[bytes] = [f"HTTP/1.1 {status} {reason}\r\n".encode("latin-1")]
    no_body_status = status in (204, 304) or (100 <= status < 200)
    for name, val in headers:
        low = name.lower()
        if low in _HOP_BY_HOP_HEADERS:
            continue
        if low == "content-length" and (not omit_body or no_body_status):
            continue
        lines.append(f"{name}: {val}\r\n".encode("latin-1"))
    prefix_len = sum(len(chunk) for chunk in prefix_chunks)
    raw_length = len(body) if isinstance(body, bytes) else body.length
    length = None if raw_length is None else prefix_len + raw_length
    if not omit_body and not no_body_status:
        if length is None:
            lines.append(b"Transfer-Encoding: chunked\r\n")
        else:
            lines.append(f"Content-Length: {length}\r\n".encode("latin-1"))
    lines.append(b"Connection: close\r\n\r\n")
    wfile.write(b"".join(lines))
    if not omit_body and not no_body_status:
        if isinstance(body, bytes):
            for chunk in prefix_chunks:
                wfile.write(chunk)
            wfile.write(body)
        elif length is not None:
            for chunk in prefix_chunks:
                wfile.write(chunk)
            shutil.copyfileobj(body, wfile, length=_STREAM_CHUNK_BYTES)
        else:
            for chunk in prefix_chunks:
                _write_chunk(wfile, chunk)
            while chunk := body.read(_STREAM_CHUNK_BYTES):
                _write_chunk(wfile, chunk)
            wfile.write(b"0\r\n\r\n")
    wfile.flush()
