"""Thread-safe HTTPS keep-alive connection pool for the egress proxy."""

from __future__ import annotations

import contextlib
import http.client
import select
import ssl
import threading
import time
from dataclasses import dataclass

from agentkit.review._egress import http_wire

_DEFAULT_POOL_MAX_PER_HOST = 8
_DEFAULT_POOL_MAX_TOTAL = 32
_DEFAULT_POOL_IDLE_TIMEOUT = 30.0
_MAX_DRAIN_BYTES = 4096
_SAFE_RETRY_METHODS: frozenset[str] = frozenset({"GET", "HEAD", "OPTIONS"})
_STALE_CONN_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    http.client.CannotSendRequest,
    ConnectionResetError,
    BrokenPipeError,
    ssl.SSLEOFError,
)
_PoolKey = tuple[str, int, bool]


@dataclass(slots=True)
class _PooledConn:
    conn: http.client.HTTPConnection
    context: ssl.SSLContext
    last_used: float
    connected_addr: http_wire.ResolvedAddress | None


def _is_idle_conn_usable(conn: http.client.HTTPConnection) -> bool:
    sock = conn.sock
    if sock is None:
        return False
    try:
        fd = sock.fileno()
        if fd < 0:
            return False
        if isinstance(sock, ssl.SSLSocket) and sock.pending() > 0:
            return False
        poller = select.poll()
        poller.register(fd, select.POLLIN | select.POLLERR | select.POLLHUP)
        events = poller.poll(0)
        if not events:
            return True
        if events[0][1] & (select.POLLERR | select.POLLHUP | select.POLLNVAL):
            return False
        if isinstance(sock, ssl.SSLSocket):
            old_timeout = sock.gettimeout()
            try:
                sock.settimeout(0.0)
                sock.recv(1)
                return False
            except ssl.SSLWantReadError:
                return True
            finally:
                sock.settimeout(old_timeout)
        return False
    except (OSError, ValueError):
        return False


def _new_connection(
    req: http_wire.UpstreamRequest, *, timeout: float, context: ssl.SSLContext
) -> http.client.HTTPConnection:
    if req.resolved_addrs is not None:
        return http_wire._PinnedHTTPSConnection(
            req.host, 443, req.resolved_addrs, timeout=timeout, context=context
        )
    return http.client.HTTPSConnection(req.host, 443, timeout=timeout, context=context)


class UpstreamConnectionPool:
    """Thread-safe HTTPS keep-alive pool preserving host, TLS SNI, and pinned IP checks."""

    def __init__(
        self,
        *,
        timeout: float = http_wire._DEFAULT_UPSTREAM_TIMEOUT,
        max_per_host: int = _DEFAULT_POOL_MAX_PER_HOST,
        max_total: int = _DEFAULT_POOL_MAX_TOTAL,
        idle_timeout: float = _DEFAULT_POOL_IDLE_TIMEOUT,
    ) -> None:
        self._timeout = timeout
        self._max_per_host = max(1, max_per_host)
        self._max_total = max(1, max_total)
        self._idle_timeout = idle_timeout
        self._lock = threading.Lock()
        self._idle: dict[_PoolKey, list[_PooledConn]] = {}
        self._closed = False

    def forward(self, req: http_wire.UpstreamRequest) -> http_wire.UpstreamResponse:
        context = http_wire._default_ssl_context()
        key: _PoolKey = (req.host, 443, req.resolved_addrs is not None)
        conn, reused = self._checkout(key, req, context)
        try:
            resp = http_wire._send_upstream_request(conn, req)
        except _STALE_CONN_ERRORS:
            with contextlib.suppress(OSError):
                conn.close()
            if not reused or req.method not in _SAFE_RETRY_METHODS:
                raise
            conn = _new_connection(req, timeout=self._timeout, context=context)
            try:
                resp = http_wire._send_upstream_request(conn, req)
            except BaseException:
                with contextlib.suppress(OSError):
                    conn.close()
                raise
        except BaseException:
            with contextlib.suppress(OSError):
                conn.close()
            raise

        released = False

        def _on_close() -> None:
            nonlocal released
            if released:
                return
            released = True
            self._release(key, conn, resp, context)

        return http_wire.UpstreamResponse(
            resp.status,
            resp.reason,
            tuple(resp.getheaders()),
            resp,
            conn,
            on_close=_on_close,
        )

    def _checkout(
        self,
        key: _PoolKey,
        req: http_wire.UpstreamRequest,
        context: ssl.SSLContext,
    ) -> tuple[http.client.HTTPConnection, bool]:
        while True:
            candidate: _PooledConn | None = None
            expired: list[http.client.HTTPConnection] = []
            now = time.monotonic()
            with self._lock:
                bucket = self._idle.get(key)
                if bucket:
                    for idx in range(len(bucket) - 1, -1, -1):
                        entry = bucket[idx]
                        if (
                            now - entry.last_used > self._idle_timeout
                            or entry.context is not context
                            or (
                                req.resolved_addrs is not None
                                and entry.connected_addr not in req.resolved_addrs
                            )
                        ):
                            expired.append(bucket.pop(idx).conn)
                            continue
                        candidate = bucket.pop(idx)
                        break
                    if not bucket:
                        self._idle.pop(key, None)
            for stale in expired:
                with contextlib.suppress(OSError):
                    stale.close()
            if candidate is None:
                return (
                    _new_connection(req, timeout=self._timeout, context=context),
                    False,
                )
            if _is_idle_conn_usable(candidate.conn):
                return candidate.conn, True
            with contextlib.suppress(OSError):
                candidate.conn.close()

    def _release(
        self,
        key: _PoolKey,
        conn: http.client.HTTPConnection,
        resp: http.client.HTTPResponse,
        context: ssl.SSLContext,
    ) -> None:
        reusable = False
        if (
            isinstance(resp, http.client.HTTPResponse)
            and isinstance(conn, http.client.HTTPConnection)
            and not resp.will_close
            and conn.sock is not None
        ):
            if (
                not resp.isclosed()
                and not resp.chunked
                and resp.length is not None
                and 0 <= resp.length <= _MAX_DRAIN_BYTES
            ):
                with contextlib.suppress(OSError, http.client.HTTPException):
                    resp.read()
            if resp.isclosed() and not resp.will_close and conn.sock is not None:
                reusable = _is_idle_conn_usable(conn)

        if not reusable:
            with contextlib.suppress(OSError, http.client.HTTPException):
                resp.close()
            with contextlib.suppress(OSError):
                conn.close()
            return

        connected_addr = (
            conn.connected_addr
            if isinstance(conn, http_wire._PinnedHTTPSConnection)
            else None
        )
        entry = _PooledConn(conn, context, time.monotonic(), connected_addr)
        evicted: list[http.client.HTTPConnection] = []
        with self._lock:
            if self._closed:
                evicted.append(conn)
            else:
                bucket = self._idle.setdefault(key, [])
                bucket.append(entry)
                while len(bucket) > self._max_per_host:
                    evicted.append(bucket.pop(0).conn)
                self._trim_total_locked(evicted)
        for stale in evicted:
            with contextlib.suppress(OSError):
                stale.close()

    def _trim_total_locked(self, evicted: list[http.client.HTTPConnection]) -> None:
        now = time.monotonic()
        total = 0
        for key in list(self._idle):
            bucket = self._idle[key]
            kept = [e for e in bucket if now - e.last_used <= self._idle_timeout]
            for e in bucket:
                if now - e.last_used > self._idle_timeout:
                    evicted.append(e.conn)
            if kept:
                self._idle[key] = kept
                total += len(kept)
            else:
                self._idle.pop(key, None)
        while total > self._max_total:
            oldest_key = min(self._idle, key=lambda k: self._idle[k][0].last_used)
            bucket = self._idle[oldest_key]
            evicted.append(bucket.pop(0).conn)
            if not bucket:
                self._idle.pop(oldest_key, None)
            total -= 1

    def close(self) -> None:
        with self._lock:
            self._closed = True
            conns = [e.conn for bucket in self._idle.values() for e in bucket]
            self._idle.clear()
        for conn in conns:
            with contextlib.suppress(OSError):
                conn.close()
