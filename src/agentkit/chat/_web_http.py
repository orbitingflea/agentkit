"""HTTP server, request parsing, and loopback host helpers for the web frontend."""

from __future__ import annotations

import ipaddress
import socket
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, NoReturn

from agentkit.chat._types import Message
from agentkit.chat._web_adapter import is_safe_filename, stored_name

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_DEFAULT_ORIGIN_PORTS = {"http": 80, "https": 443}


def is_loopback_host(host: str) -> bool:
    """Return whether `host` is `localhost` or a loopback IP address."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class HTTPError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def fail(status: HTTPStatus, message: str) -> NoReturn:
    raise HTTPError(status, message)


class HTTPServer(ThreadingHTTPServer):
    """`ThreadingHTTPServer` whose address family follows the bind host."""

    def __init__(
        self, address: tuple[str, int], handler: type[BaseHTTPRequestHandler]
    ) -> None:
        self.address_family = _address_family(*address)
        super().__init__(address, handler)


def _address_family(host: str, port: int) -> socket.AddressFamily:
    try:
        return (
            socket.AF_INET6
            if ipaddress.ip_address(host).version == 6
            else socket.AF_INET
        )
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host or None, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return socket.AF_INET
    return infos[0][0] if infos else socket.AF_INET


def host_allowed(value: str, hosts: frozenset[str], port: int) -> bool:
    """Return whether a `Host` value names one of `hosts` with no port or `port`."""
    if not value.isascii() or any(ch in value for ch in "/?#@\\ \t"):
        return False
    try:
        parts = urllib.parse.urlsplit("//" + value)
        return parts.hostname in hosts and parts.port in (None, port)
    except ValueError:
        return False


def origin_allowed(value: str, hosts: frozenset[str], port: int) -> bool:
    """Return whether an `Origin` value is http(s) on an allowed host and exact port."""
    if not value.isascii() or any(ch in value for ch in "?#@\\ \t\r\n"):
        return False
    try:
        parts = urllib.parse.urlsplit(value)
        origin_port = parts.port
    except ValueError:
        return False
    if (
        parts.scheme not in _DEFAULT_ORIGIN_PORTS
        or not parts.netloc
        or parts.netloc.endswith(":")
        or parts.path
        or parts.query
        or parts.fragment
    ):
        return False
    effective_port = (
        _DEFAULT_ORIGIN_PORTS[parts.scheme] if origin_port is None else origin_port
    )
    return parts.hostname in hosts and effective_port == port


def message_json(msg: Message, ext_id: str = "") -> dict[str, Any]:
    """Return the wire form; agent files use `stored_name` when `ext_id` is set."""
    files = list(msg.files)
    if ext_id and msg.role == "agent":
        files = [stored_name(ext_id, i, name) for i, name in enumerate(files)]
    return {
        "id": msg.id,
        "role": msg.role,
        "text": msg.text,
        "ts": msg.ts,
        "reply_to": msg.reply_to,
        "files": files,
    }


def opt_str(body: dict[str, Any], field: str) -> str | None:
    value = body.get(field)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        fail(HTTPStatus.BAD_REQUEST, f"{field} must be a non-empty string")
    return value


def opt_title(body: dict[str, Any]) -> str | None:
    title = opt_str(body, "title")
    return None if title is None else " ".join(title.split())


def segments(path: str) -> list[str]:
    if not path.startswith("/"):
        fail(HTTPStatus.BAD_REQUEST, "invalid path")
    raw = path[1:].split("/")
    if raw and raw[-1] == "":
        raw.pop()
    segs: list[str] = []
    for item in raw:
        try:
            seg = urllib.parse.unquote(item, errors="strict")
        except UnicodeDecodeError:
            fail(HTTPStatus.BAD_REQUEST, "invalid path encoding")
        if not is_safe_filename(seg):
            fail(HTTPStatus.BAD_REQUEST, "invalid path segment")
        segs.append(seg)
    return segs


def parse_limit(query: str) -> int | None:
    values = urllib.parse.parse_qs(query, keep_blank_values=True).get("limit")
    if not values:
        return None
    raw = values[-1]
    if len(values) > 1 or not raw.isascii() or not raw.isdigit() or int(raw) < 1:
        fail(HTTPStatus.BAD_REQUEST, "limit must be a positive integer")
    return int(raw)
