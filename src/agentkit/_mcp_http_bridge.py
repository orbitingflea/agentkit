# Stdlib-only Streamable HTTP-to-stdio MCP bridge for Codex inside Windows MXC.
# Runs inside the container so MCP servers use standard anonymous pipes instead of
# Codex's named-pipe transport, which fails with ERROR_ACCESS_DENIED in AppContainer.

from __future__ import annotations

import contextlib
import hmac
import http.server
import json
import os
import queue
import secrets
import subprocess
import sys
import threading
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlsplit

BRIDGE_TOKEN_ENV = "AGENTKIT_MCP_BRIDGE_TOKEN"
_STDERR_LIMIT = 4096
_REPLY_QUEUE_MAXSIZE = 64
_STDOUT_EXIT_GRACE_SECONDS = 0.2
_TERMINATE_WAIT_SECONDS = 0.5
_CLOSE_WRITE_LOCK_TIMEOUT_SECONDS = 0.05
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


def _id_key(msg_id: Any) -> tuple[str, Any] | None:
    if isinstance(msg_id, bool) or not isinstance(msg_id, (str, int)):
        return None
    return (type(msg_id).__name__, msg_id)


def _safe_compare(left: str, right: str) -> bool:
    return hmac.compare_digest(
        left.encode("utf-8", "surrogateescape"),
        right.encode("utf-8", "surrogateescape"),
    )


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


class _StdioSession:
    """One stdio JSON-RPC MCP child process and its active Streamable HTTP session."""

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
        self._reply_cond = threading.Condition(self._pending_lock)
        self._pending: dict[tuple[str, Any], queue.Queue[dict[str, Any] | None]] = {}
        self._reply_queue: deque[dict[str, Any]] = deque()
        self._reply_started = False
        self._stderr_chunks: list[bytes] = []
        self._stderr_bytes = 0
        self._closed = False
        self._start_error: str | None = None
        self._abort_detail: str | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._stdout_thread: threading.Thread | None = None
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
        self._stdout_thread = threading.Thread(
            target=self._read_stdout, name=f"mcp-out-{name}", daemon=True
        )
        self._stdout_thread.start()
        self._stderr_thread = threading.Thread(
            target=self._read_stderr, name=f"mcp-err-{name}", daemon=True
        )
        self._stderr_thread.start()
        threading.Thread(
            target=self._wait_child, name=f"mcp-wait-{name}", daemon=True
        ).start()

    def _stderr_tail(self) -> str:
        if not self._stderr_chunks:
            return ""
        text = b"".join(self._stderr_chunks).decode("utf-8", "replace").strip()
        return text[-1000:]

    def _failure_detail(self) -> str:
        if self._start_error is not None:
            return f"failed to start MCP server {self.name}: {self._start_error}"
        if self._abort_detail is not None:
            return self._abort_detail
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

    def _write_message(self, msg: Mapping[str, Any]) -> str | None:
        line = (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            with self._write_lock:
                proc = self._proc
                if (
                    self._closed
                    or proc is None
                    or proc.stdin is None
                    or proc.stdin.closed
                    or proc.poll() is not None
                ):
                    return self._failure_detail()
                proc.stdin.write(line)
                proc.stdin.flush()
        except (OSError, ValueError) as exc:
            return f"write to MCP server {self.name} failed: {exc}"
        return None

    @property
    def crashed_after_start(self) -> bool:
        with self._pending_lock:
            closed = self._closed
            start_error = self._start_error
            proc = self._proc
        if start_error is not None:
            return False
        return closed or (proc is not None and proc.poll() is not None)

    def _wait_child(self) -> None:
        proc = self._proc
        if proc is None:
            return
        proc.wait()
        if self._stdout_thread is not None:
            self._stdout_thread.join(timeout=_STDOUT_EXIT_GRACE_SECONDS)
        self._fail_pending()

    def _drain_server_replies(self) -> None:
        while True:
            with self._reply_cond:
                while not self._reply_queue and not self._closed:
                    self._reply_cond.wait()
                if self._closed:
                    return
                reply = self._reply_queue.popleft()
            self._write_message(reply)

    def _reply_server_request(self, msg_id: Any, method: Any) -> bool:
        if method == "ping":
            reply: dict[str, Any] = {"jsonrpc": "2.0", "id": msg_id, "result": {}}
        else:
            reply = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": "Method not found"},
            }
        with self._reply_cond:
            if self._closed:
                return False
            if len(self._reply_queue) >= _REPLY_QUEUE_MAXSIZE:
                self._abort_detail = (
                    f"MCP server {self.name} reply queue exceeded "
                    f"{_REPLY_QUEUE_MAXSIZE} pending replies"
                )
                return False
            self._reply_queue.append(reply)
            if not self._reply_started:
                self._reply_started = True
                threading.Thread(
                    target=self._drain_server_replies,
                    name=f"mcp-reply-{self.name}",
                    daemon=True,
                ).start()
            self._reply_cond.notify()
            return True

    def _fail_pending(self) -> None:
        with self._reply_cond:
            self._closed = True
            self._reply_queue.clear()
            self._reply_cond.notify_all()
            waiters = list(self._pending.values())
            self._pending.clear()
        for waiter in waiters:
            waiter.put(None)

    def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        stream = self._proc.stdout
        try:
            while not self._closed:
                raw = stream.readline()
                if not raw or self._closed:
                    break
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    continue
                if not isinstance(msg, dict):
                    continue
                msg_id = msg.get("id")
                if "method" in msg:
                    if msg_id is not None and not self._reply_server_request(
                        msg_id, msg.get("method")
                    ):
                        break
                    continue
                key = _id_key(msg_id) if msg_id is not None else None
                if key is None:
                    continue
                with self._pending_lock:
                    waiter = self._pending.pop(key, None)
                if waiter is not None:
                    waiter.put(msg)
        except OSError:
            pass
        finally:
            self._fail_pending()
            with contextlib.suppress(OSError):
                stream.close()
            if self._abort_detail is not None:
                self.close()

    def send(self, msg: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
        """Forward one JSON-RPC message; return ``(response, error)``."""
        has_id = "id" in msg
        key = _id_key(msg["id"]) if has_id else None
        if has_id and key is None:
            return None, "invalid JSON-RPC request id"
        waiter: queue.Queue[dict[str, Any] | None] | None = (
            queue.Queue(maxsize=1) if has_id else None
        )
        with self._pending_lock:
            if (
                self._closed
                or self._proc is None
                or self._proc.stdin is None
                or self._proc.poll() is not None
            ):
                return None, self._failure_detail()
            if key is not None and waiter is not None:
                self._pending[key] = waiter
        err = self._write_message(msg)
        if err is not None:
            if key is not None:
                with self._pending_lock:
                    self._pending.pop(key, None)
            return None, err
        if waiter is None:
            return None, None
        reply = waiter.get()
        return (None, self._failure_detail()) if reply is None else (reply, None)

    def _try_close_stdin(self, proc: subprocess.Popen[bytes]) -> bool:
        if not self._write_lock.acquire(timeout=_CLOSE_WRITE_LOCK_TIMEOUT_SECONDS):
            return False
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                with contextlib.suppress(OSError):
                    proc.stdin.close()
            return True
        finally:
            self._write_lock.release()

    def close(self) -> None:
        self._fail_pending()
        proc = self._proc
        if proc is None:
            return
        stdin_closed = self._try_close_stdin(proc)
        if stdin_closed:
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=_TERMINATE_WAIT_SECONDS)
                return
        try:
            proc.terminate()
            proc.wait(timeout=_TERMINATE_WAIT_SECONDS)
        except (OSError, subprocess.TimeoutExpired):
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                proc.kill()
                proc.wait(timeout=_TERMINATE_WAIT_SECONDS)
        if not stdin_closed:
            self._try_close_stdin(proc)


class _StdioMcpServer:
    """Lifecycle manager for one bridged MCP server with resettable sessions."""

    def __init__(
        self,
        name: str,
        command: Sequence[str],
        env: Mapping[str, str],
    ) -> None:
        self.name = name
        self._command = tuple(command)
        self._env = dict(env)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._shutdown = False
        self._closing: set[_StdioSession] = set()
        self._session: _StdioSession | None = _StdioSession(
            self.name, self._command, self._env
        )

    def _close_tracked(self, session: _StdioSession) -> None:
        try:
            session.close()
        finally:
            with self._lock:
                self._closing.discard(session)
                self._cond.notify_all()

    def acquire_session(
        self,
        requested_session_id: str | None = None,
        *,
        restart_crashed: bool = False,
    ) -> tuple[_StdioSession | None, bool]:
        """Return ``(session, session_not_found)`` for an incoming HTTP POST."""
        stale: _StdioSession | None = None
        with self._lock:
            if self._shutdown:
                return None, False
            if requested_session_id is not None:
                if (
                    self._session is None
                    or self._session.crashed_after_start
                    or not _safe_compare(requested_session_id, self._session.session_id)
                ):
                    return None, True
                return self._session, False
            if (
                restart_crashed
                and self._session is not None
                and self._session.crashed_after_start
            ):
                stale = self._session
                self._closing.add(stale)
                self._session = None
            if self._session is None:
                self._session = _StdioSession(self.name, self._command, self._env)
            session = self._session
        if stale is not None:
            self._close_tracked(stale)
        return session, False

    def terminate_session(self, requested_session_id: str | None = None) -> bool:
        """Close the active session on DELETE; return False if session ID mismatches."""
        with self._lock:
            session = self._session
            if requested_session_id is not None and (
                session is None
                or session.crashed_after_start
                or not _safe_compare(requested_session_id, session.session_id)
            ):
                return False
            self._session = None
            if session is not None:
                self._closing.add(session)
        if session is not None:
            self._close_tracked(session)
        return True

    def close(self) -> None:
        with self._lock:
            self._shutdown = True
            session = self._session
            self._session = None
            if session is not None:
                self._closing.add(session)
        if session is not None:
            self._close_tracked(session)
        with self._lock:
            self._cond.wait_for(lambda: not self._closing, timeout=2.0)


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

        def _send_text(self, status: int, text: str) -> None:
            self._send_bytes(
                status, text.encode("utf-8", "replace"), content_type="text/plain"
            )

        def _send_json(self, value: Any, *, extra_headers: Mapping[str, str]) -> None:
            body = json.dumps(value, separators=(",", ":")).encode("utf-8")
            self._send_bytes(
                200,
                body,
                content_type="application/json",
                extra_headers=extra_headers,
            )

        def _resolve_server(self) -> _StdioMcpServer | None:
            auth = self.headers.get("Authorization", "")
            if not _safe_compare(auth, expected_auth):
                self._send_text(401, "unauthorized")
                return None
            name = urlsplit(self.path).path.lstrip("/")
            server = servers.get(name)
            if server is None:
                self._send_text(404, "unknown server")
                return None
            return server

        def do_GET(self) -> None:
            if self._resolve_server() is None:
                return
            self._send_bytes(405, extra_headers={"Allow": "POST, DELETE"})

        def do_DELETE(self) -> None:
            server = self._resolve_server()
            if server is None:
                return
            if not server.terminate_session(self.headers.get("Mcp-Session-Id")):
                self._send_text(404, "unknown session")
                return
            self._send_bytes(204)

        def do_POST(self) -> None:
            server = self._resolve_server()
            if server is None:
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_text(400, "bad content-length")
                return
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                self._send_text(400, "bad json")
                return
            is_single = isinstance(payload, dict)
            if not is_single and not (
                isinstance(payload, list) and all(isinstance(x, dict) for x in payload)
            ):
                self._send_text(400, "invalid json-rpc payload")
                return
            restart_crashed = is_single and payload.get("method") == "initialize"
            session, not_found = server.acquire_session(
                self.headers.get("Mcp-Session-Id"),
                restart_crashed=restart_crashed,
            )
            if not_found:
                self._send_text(404, "unknown session")
                return
            if session is None:
                self._send_text(502, "MCP bridge closed")
                return
            items = [payload] if is_single else payload
            replies: list[dict[str, Any]] = []
            for item in items:
                reply, err = session.send(item)
                if err is not None:
                    self._send_text(502, err)
                    return
                if reply is not None:
                    replies.append(reply)
            headers = {"Mcp-Session-Id": session.session_id}
            if not replies:
                self._send_bytes(202, extra_headers=headers)
            else:
                self._send_json(
                    replies[0] if is_single else replies, extra_headers=headers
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
