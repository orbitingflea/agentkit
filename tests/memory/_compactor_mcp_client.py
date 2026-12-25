"""Stdio JSON-RPC 2.0 MCP client helper for Compactor tests."""

from __future__ import annotations

import json
import os
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Self

from agentkit._mcp import McpToolReply, serve_stdio_mcp
from agentkit.memory import AgentKitMemoryError
from agentkit.memory._compactor_mcp import (
    _HANDLERS,
    COMPACTOR_TOOL_SPECS,
    SERVER_NAME,
)
from agentkit.memory._compactor_tool_state import CompactorToolContext
from agentkit.memory._compactor_tools import CompactorToolSession
from agentkit.memory._runners import _scrub_secret_text
from agentkit.memory._types import (
    OrganizerMcpServer,
    OrganizerRequest,
    OrganizerResult,
)

_SRC_DIR = str(Path(__file__).resolve().parents[2] / "src")


def mcp_test_env() -> dict[str, str]:
    """Build subprocess env with this repo's `src/` prepended to `PYTHONPATH`."""
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_SRC_DIR}{os.pathsep}{existing}" if existing else _SRC_DIR
    return env


@dataclass(frozen=True, slots=True)
class McpCallResult:
    """Decoded response from one MCP `tools/call` request."""

    text: str
    is_error: bool
    data: dict[str, Any] | None = None


class CompactorMcpClient:
    """Interactive stdio JSON-RPC 2.0 client talking to `req.mcp_server`."""

    def __init__(
        self, server: OrganizerMcpServer | None, *, use_subprocess: bool = False
    ) -> None:
        assert server is not None, "OrganizerRequest.mcp_server must be set"
        self._command = list(server.command)
        self._use_subprocess = use_subprocess
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._in_w: BinaryIO | None = None
        self._out_r: BinaryIO | None = None
        self._next_id = 1

    def __enter__(self) -> Self:
        if self._use_subprocess:
            self._proc = subprocess.Popen(
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=mcp_test_env(),
            )
        else:
            in_r_fd, in_w_fd = os.pipe()
            out_r_fd, out_w_fd = os.pipe()
            in_r = os.fdopen(in_r_fd, "rb")
            out_w = os.fdopen(out_w_fd, "wb")
            self._in_w = os.fdopen(in_w_fd, "wb")
            self._out_r = os.fdopen(out_r_fd, "rb")
            ctx_path = Path(self._command[-1])

            def _serve() -> None:
                try:
                    tools = CompactorToolSession(CompactorToolContext.load(ctx_path))

                    def _call(name: str, arguments: dict[str, Any]) -> McpToolReply:
                        try:
                            return _HANDLERS[name](tools, arguments)
                        except (AgentKitMemoryError, OSError) as exc:
                            return McpToolReply(
                                text=_scrub_secret_text(str(exc)), is_error=True
                            )

                    serve_stdio_mcp(
                        server_name=SERVER_NAME,
                        tools=COMPACTOR_TOOL_SPECS,
                        call_tool=_call,
                        stdin=in_r,
                        stdout=out_w,
                    )
                finally:
                    in_r.close()
                    out_w.close()

            self._thread = threading.Thread(target=_serve, daemon=True)
            self._thread.start()
        ok = False
        try:
            reply = self._request("initialize", {})
            assert "result" in reply, f"MCP initialize failed: {reply}"
            ok = True
        finally:
            if not ok:
                self.__exit__(None, None, None)
        return self

    def __exit__(self, *_exc: object) -> None:
        proc = self._proc
        if proc is not None:
            self._proc = None
            if proc.stdin is not None:
                proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
            return
        if self._in_w is not None:
            self._in_w.close()
            self._in_w = None
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None
        if self._out_r is not None:
            self._out_r.close()
            self._out_r = None

    def _request(self, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": dict(params)}
        payload = (json.dumps(msg) + "\n").encode("utf-8")
        if self._proc is not None:
            assert self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(payload)
            self._proc.stdin.flush()
            raw = self._proc.stdout.readline()
            if not raw:
                err = (
                    self._proc.stderr.read().decode("utf-8", errors="replace")
                    if self._proc.stderr
                    else ""
                )
                raise RuntimeError(f"MCP server closed stdout unexpectedly: {err}")
            return json.loads(raw.decode("utf-8"))
        assert self._in_w is not None and self._out_r is not None
        self._in_w.write(payload)
        self._in_w.flush()
        raw = self._out_r.readline()
        if not raw:
            raise RuntimeError("MCP server closed stdout unexpectedly")
        return json.loads(raw.decode("utf-8"))

    def call(
        self, name: str, arguments: Mapping[str, Any] | None = None
    ) -> McpCallResult:
        reply = self._request(
            "tools/call",
            {"name": name, "arguments": dict(arguments or {})},
        )
        assert "result" in reply, f"MCP tools/call RPC error: {reply}"
        result = reply["result"]
        text = result["content"][0]["text"]
        is_error = bool(result.get("isError", False))
        data: dict[str, Any] | None = None
        if not is_error:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    data = parsed
            except ValueError:
                pass
        return McpCallResult(text=text, is_error=is_error, data=data)


def noop_compactor_runner(req: OrganizerRequest) -> OrganizerResult:
    """Explicit no-op Compactor runner that calls `apply_operations([])` via MCP."""
    with CompactorMcpClient(req.mcp_server) as mcp:
        res = mcp.call("apply_operations", {"operations": []})
        assert not res.is_error, res.text
    return OrganizerResult(reply="No changes needed.")


def ops_runner(
    operations: Sequence[Mapping[str, Any]],
    *,
    notes: str | None = None,
    expect_error: str | None = None,
    reply: str = "Done.",
) -> Callable[[OrganizerRequest], OrganizerResult]:
    """Return a Compactor runner that submits `operations` via MCP `apply_operations`."""

    def _run(req: OrganizerRequest) -> OrganizerResult:
        args: dict[str, Any] = {"operations": list(operations)}
        if notes is not None:
            args["notes"] = notes
        with CompactorMcpClient(req.mcp_server) as mcp:
            res = mcp.call("apply_operations", args)
            if expect_error is None:
                assert not res.is_error, res.text
            else:
                assert res.is_error and expect_error in res.text, res.text
        return OrganizerResult(reply=reply)

    return _run
