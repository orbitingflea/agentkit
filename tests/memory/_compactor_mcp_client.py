"""Stdio JSON-RPC 2.0 MCP client helper for Compactor tests."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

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

    def __init__(self, server: OrganizerMcpServer | None) -> None:
        assert server is not None, "OrganizerRequest.mcp_server must be set"
        self._command = list(server.command)
        self._proc: subprocess.Popen[bytes] | None = None
        self._next_id = 1

    def __enter__(self) -> Self:
        self._proc = subprocess.Popen(
            self._command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=mcp_test_env(),
        )
        reply = self._request("initialize", {})
        assert "result" in reply, f"MCP initialize failed: {reply}"
        return self

    def __exit__(self, *_exc: object) -> None:
        proc = self._proc
        if proc is None:
            return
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

    def _request(self, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        proc = self._proc
        assert proc is not None and proc.stdin is not None and proc.stdout is not None
        req_id = self._next_id
        self._next_id += 1
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": dict(params)}
        proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
        proc.stdin.flush()
        raw = proc.stdout.readline()
        if not raw:
            err = (
                proc.stderr.read().decode("utf-8", errors="replace")
                if proc.stderr
                else ""
            )
            raise RuntimeError(f"MCP server closed stdout unexpectedly: {err}")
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
