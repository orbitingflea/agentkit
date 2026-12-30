# Stdlib-only Streamable HTTP-to-stdio MCP bridge for Codex inside Windows MXC.
# Runs inside the container so MCP servers use standard anonymous pipes instead of
# Codex's named-pipe transport, which fails with ERROR_ACCESS_DENIED in AppContainer.

from __future__ import annotations

import hmac
import http.server
import json
import os
import queue
import secrets
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlsplit

BRIDGE_TOKEN_ENV = "AGENTKIT_MCP_BRIDGE_TOKEN"
_STDERR_LIMIT = 4096
_TERMINATE_WAIT_SECONDS = 0.5
_SAFE_CHILD_ENV_KEYS = frozenset(
    {
        "AGENTKIT_AUTOMATED",
        "ALLUSERSPROFILE",
        "APPDATA",
        "COMMONPROGRAMFILES",
        "COMMONPROGRAMFILES(X86)",
        "COMMONPROGRAMW6432",
        "COMSPEC",
        "GIT_OPTIONAL_LOCKS",
        "GIT_PAGER",
        "GIT_TERMINAL_PROMPT",
        "HOME",
        "HOMEDRIVE",
        "HOMEPATH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "LOCALAPPDATA",
        "NO_PROXY",
        "NUMBER_OF_PROCESSORS",
        "OS",
        "PATH",
        "PATHEXT",
        "PROCESSOR_ARCHITECTURE",
        "PROCESSOR_IDENTIFIER",
        "PROCESSOR_LEVEL",
        "PROCESSOR_REVISION",
        "PROGRAMDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "PROGRAMW6432",
        "PYTHONIOENCODING",
        "PYTHONUTF8",
        "SYSTEMDRIVE",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "TMPDIR",
        "USERPROFILE",
        "WINDIR",
    }
)


def _child_env(server_env: Mapping[str, str]) -> dict[str, str]:
    base = {
        key: value
        for key, value in os.environ.items()
        if key.upper() in _SAFE_CHILD_ENV_KEYS
    }
    base.update(server_env)
    return base


def bridge_script_path() -> Path:
    """Return the resolved path of this standalone bridge script."""
    return Path(os.path.realpath(__file__))


def build_bridge_config(
    servers: Mapping[str, tuple[Sequence[str], Mapping[str, str]]],
    codex_argv: Sequence[str],
    *,
    insert_at: int,
    token_env: str = BRIDGE_TOKEN_ENV,
) -> dict[str, Any]:
    """Build the JSON configuration consumed by ``_mcp_http_bridge.py``."""
    return {
        "servers": {
            name: {"command": list(command), "env": dict(env)}
            for name, (command, env) in servers.items()
        },
        "codex_argv": list(codex_argv),
        "insert_at": insert_at,
        "token_env": token_env,
    }


def _toml_str(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _id_key(msg_id: Any) -> tuple[str, Any]:
    return (type(msg_id).__name__, msg_id)


def _with_loopback_no_proxy(env: dict[str, str]) -> dict[str, str]:
    existing_upper = env.get("NO_PROXY", "")
    existing_lower = env.get("no_proxy", "")

    def merge(raw: str) -> str:
        items = [part.strip() for part in raw.split(",") if part.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in items:
                items.append(host)
        return ",".join(items)

    out = dict(env)
    out["NO_PROXY"] = merge(existing_upper)
    if "no_proxy" in out or not existing_upper:
        out["no_proxy"] = merge(existing_lower)
    return out


class _StdioMcpServer:
    """One stdio JSON-RPC MCP child process bridged for Streamable HTTP requests."""

    def __init__(
        self,
        name: str,
        command: Sequence[str],
        env: Mapping[str, str],
    ) -> None:
        self.name = name
        self.session_id = secrets.token_hex(16)
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[tuple[str, Any], queue.Queue[dict[str, Any] | None]] = {}
        self._stderr_chunks: list[bytes] = []
        self._stderr_bytes = 0
        self._closed = False
        self._start_error: str | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_thread: threading.Thread | None = None
        try:
            proc = subprocess.Popen(
                list(command),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=_child_env(env),
            )
        except OSError as exc:
            self._start_error = str(exc)
            self._closed = True
            return
        self._proc = proc
        threading.Thread(
            target=self._read_stdout, name=f"mcp-out-{name}", daemon=True
        ).start()
        self._stderr_thread = threading.Thread(
            target=self._read_stderr, name=f"mcp-err-{name}", daemon=True
        )
        self._stderr_thread.start()

    def _stderr_tail(self) -> str:
        if not self._stderr_chunks:
            return ""
        text = b"".join(self._stderr_chunks).decode("utf-8", "replace").strip()
        return text[-1000:]

    def _failure_detail(self) -> str:
        if self._start_error is not None:
            return f"failed to start MCP server {self.name}: {self._start_error}"
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                pass
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=0.5)
        tail = self._stderr_tail()
        code = None if self._proc is None else self._proc.poll()
        suffix = f": {tail}" if tail else ""
        if code is not None:
            return f"MCP server {self.name} exited with code {code}{suffix}"
        return f"MCP server {self.name} closed stdout unexpectedly{suffix}"

    def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        stream = self._proc.stderr
        try:
            while True:
                chunk = stream.read(1024)
                if not chunk:
                    break
                if self._stderr_bytes < _STDERR_LIMIT:
                    keep = chunk[: _STDERR_LIMIT - self._stderr_bytes]
                    self._stderr_chunks.append(keep)
                    self._stderr_bytes += len(keep)
        except OSError:
            pass

    def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        stream = self._proc.stdout
        try:
            while True:
                raw = stream.readline()
                if not raw:
                    break
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    continue
                if (
                    not isinstance(msg, dict)
                    or "method" in msg
                    or "id" not in msg
                    or msg["id"] is None
                ):
                    continue
                key = _id_key(msg["id"])
                with self._pending_lock:
                    waiter = self._pending.pop(key, None)
                if waiter is not None:
                    waiter.put(msg)
        except OSError:
            pass
        finally:
            with self._pending_lock:
                self._closed = True
                waiters = list(self._pending.values())
                self._pending.clear()
            for waiter in waiters:
                waiter.put(None)

    def send(self, msg: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
        """Forward one JSON-RPC message; return ``(response, error)``."""
        has_id = "id" in msg and msg["id"] is not None
        key = _id_key(msg["id"]) if has_id else None
        waiter: queue.Queue[dict[str, Any] | None] | None = None
        if has_id:
            waiter = queue.Queue(maxsize=1)
        with self._pending_lock:
            if self._closed or self._proc is None or self._proc.stdin is None:
                return None, self._failure_detail()
            if has_id and key is not None and waiter is not None:
                self._pending[key] = waiter
        line = (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            with self._write_lock:
                assert self._proc is not None and self._proc.stdin is not None
                self._proc.stdin.write(line)
                self._proc.stdin.flush()
        except OSError as exc:
            if has_id and key is not None:
                with self._pending_lock:
                    self._pending.pop(key, None)
            return None, f"write to MCP server {self.name} failed: {exc}"
        if not has_id or waiter is None:
            return None, None
        reply = waiter.get()
        if reply is None:
            return None, self._failure_detail()
        return reply, None

    def close(self) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=_TERMINATE_WAIT_SECONDS)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=_TERMINATE_WAIT_SECONDS)
        except (OSError, subprocess.TimeoutExpired):
            try:
                proc.kill()
                proc.wait(timeout=_TERMINATE_WAIT_SECONDS)
            except (OSError, subprocess.TimeoutExpired):
                pass


def _make_handler(
    servers: Mapping[str, _StdioMcpServer],
    token: str,
) -> type[http.server.BaseHTTPRequestHandler]:
    expected_auth = f"Bearer {token}"

    class BridgeHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(
            self,
            status: int,
            body: bytes = b"",
            *,
            content_type: str | None = None,
            extra_headers: Mapping[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            if content_type is not None:
                self.send_header("Content-Type", content_type)
            if extra_headers is not None:
                for key, value in extra_headers.items():
                    self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

        def _resolve_server(self) -> _StdioMcpServer | None:
            auth = self.headers.get("Authorization", "")
            if not hmac.compare_digest(auth, expected_auth):
                self._send_bytes(401, b"unauthorized", content_type="text/plain")
                return None
            name = urlsplit(self.path).path.lstrip("/")
            server = servers.get(name)
            if server is None:
                self._send_bytes(404, b"unknown server", content_type="text/plain")
                return None
            return server

        def do_GET(self) -> None:
            if self._resolve_server() is None:
                return
            self._send_bytes(405, extra_headers={"Allow": "POST, DELETE"})

        def do_DELETE(self) -> None:
            if self._resolve_server() is None:
                return
            self._send_bytes(204)

        def do_POST(self) -> None:
            server = self._resolve_server()
            if server is None:
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_bytes(400, b"bad content-length", content_type="text/plain")
                return
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                self._send_bytes(400, b"bad json", content_type="text/plain")
                return
            headers = {"Mcp-Session-Id": server.session_id}
            if isinstance(payload, dict):
                reply, err = server.send(payload)
                if err is not None:
                    self._send_bytes(
                        502, err.encode("utf-8", "replace"), content_type="text/plain"
                    )
                    return
                if reply is None:
                    self._send_bytes(202, extra_headers=headers)
                    return
                body = json.dumps(reply, separators=(",", ":")).encode("utf-8")
                self._send_bytes(
                    200,
                    body,
                    content_type="application/json",
                    extra_headers=headers,
                )
                return
            if isinstance(payload, list) and all(isinstance(x, dict) for x in payload):
                replies: list[dict[str, Any]] = []
                for item in payload:
                    reply, err = server.send(item)
                    if err is not None:
                        self._send_bytes(
                            502,
                            err.encode("utf-8", "replace"),
                            content_type="text/plain",
                        )
                        return
                    if reply is not None:
                        replies.append(reply)
                if not replies:
                    self._send_bytes(202, extra_headers=headers)
                    return
                body = json.dumps(replies, separators=(",", ":")).encode("utf-8")
                self._send_bytes(
                    200,
                    body,
                    content_type="application/json",
                    extra_headers=headers,
                )
                return
            self._send_bytes(
                400, b"invalid json-rpc payload", content_type="text/plain"
            )

    return BridgeHandler


class McpHttpBridge:
    """Lifecycle wrapper owning stdio MCP servers and the local Streamable HTTP server."""

    def __init__(
        self,
        server_specs: Mapping[str, Mapping[str, Any]],
        *,
        token: str | None = None,
    ) -> None:
        self.token = token or secrets.token_hex(32)
        self.servers: dict[str, _StdioMcpServer] = {
            name: _StdioMcpServer(
                name,
                tuple(spec["command"]),
                dict(spec.get("env", {})),
            )
            for name, spec in server_specs.items()
        }
        self._http = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), _make_handler(self.servers, self.token)
        )
        self._http.daemon_threads = True
        self.port: int = self._http.server_address[1]
        self._thread = threading.Thread(
            target=self._http.serve_forever, name="mcp-http-bridge", daemon=True
        )
        self._thread.start()

    def url_for(self, name: str) -> str:
        return f"http://127.0.0.1:{self.port}/{name}"

    def close(self) -> None:
        self._http.shutdown()
        self._http.server_close()
        self._thread.join(timeout=2.0)
        for server in self.servers.values():
            server.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def run_bridge(config_path: str) -> int:
    """Start bridged MCP servers, run Codex with Streamable HTTP flags, and clean up."""
    with open(config_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    server_specs: Mapping[str, Mapping[str, Any]] = cfg["servers"]
    codex_argv: list[str] = list(cfg["codex_argv"])
    insert_at = int(cfg["insert_at"])
    token_env = str(cfg.get("token_env", BRIDGE_TOKEN_ENV))

    with McpHttpBridge(server_specs) as bridge:
        extra: list[str] = []
        for name in server_specs:
            prefix = f"mcp_servers.{name}"
            extra += [
                "-c",
                f"{prefix}.url={_toml_str(bridge.url_for(name))}",
                "-c",
                f"{prefix}.bearer_token_env_var={_toml_str(token_env)}",
            ]
        argv = [*codex_argv[:insert_at], *extra, *codex_argv[insert_at:]]
        child_env = _with_loopback_no_proxy({**os.environ, token_env: bridge.token})
        done = subprocess.run(argv, env=child_env, check=False)
        return done.returncode


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.stderr.write("usage: _mcp_http_bridge.py <config.json>\n")
        sys.exit(2)
    sys.exit(run_bridge(sys.argv[1]))
