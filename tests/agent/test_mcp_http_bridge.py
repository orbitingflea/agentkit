from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from agentkit._mcp_http_bridge import (
    BRIDGE_TOKEN_ENV,
    McpHttpBridge,
    bridge_script_path,
    build_bridge_config,
)

_ECHO_STDIO_MCP = """
import json, os, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    if "id" not in msg or msg["id"] is None:
        continue
    if msg.get("method") == "crash":
        sys.stderr.write("boom from mcp\\n")
        sys.stderr.flush()
        sys.exit(7)
    reply = {
        "jsonrpc": "2.0",
        "id": msg["id"],
        "result": {
            "method": msg.get("method"),
            "params": msg.get("params"),
            "srv_env": os.environ.get("MCP_SRV_VAR"),
            "leaked_token": os.environ.get("AGENTKIT_MCP_BRIDGE_TOKEN"),
        },
    }
    sys.stdout.write(json.dumps(reply) + "\\n")
    sys.stdout.flush()
"""


def _request(
    url: str,
    *,
    method: str = "POST",
    token: str | None = None,
    body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    headers: dict[str, str] = {}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers.items()), err.read()


def test_bridge_auth_methods_requests_notifications_and_batches(tmp_path: Path) -> None:
    srv_script = tmp_path / "echo_mcp.py"
    srv_script.write_text(_ECHO_STDIO_MCP, encoding="utf-8")
    specs = {
        "review": {
            "command": [sys.executable, "-u", str(srv_script)],
            "env": {"MCP_SRV_VAR": "from-server-env"},
        }
    }
    with McpHttpBridge(specs) as bridge:
        url = bridge.url_for("review")

        status, _, _ = _request(url, body=b"{}")
        assert status == 401
        status, _, _ = _request(url, token="wrong", body=b"{}")
        assert status == 401
        status, _, _ = _request(
            bridge.url_for("missing"), token=bridge.token, body=b"{}"
        )
        assert status == 404

        status, headers, _ = _request(url, method="GET", token=bridge.token)
        assert status == 405
        assert "POST" in headers.get("Allow", "")

        status, headers, raw = _request(
            url,
            token=bridge.token,
            body=json.dumps(
                {"jsonrpc": "2.0", "id": 0, "method": "initialize"}
            ).encode(),
        )
        assert status == 200
        assert headers.get("Mcp-Session-Id")
        data = json.loads(raw)
        assert data["id"] == 0
        assert data["result"]["method"] == "initialize"
        assert data["result"]["srv_env"] == "from-server-env"
        assert data["result"]["leaked_token"] is None

        status, _, raw = _request(
            url,
            token=bridge.token,
            body=json.dumps(
                {"jsonrpc": "2.0", "method": "notifications/initialized"}
            ).encode(),
        )
        assert status == 202
        assert raw == b""

        status, _, raw = _request(
            url,
            token=bridge.token,
            body=json.dumps(
                [
                    {"jsonrpc": "2.0", "method": "notifications/ping"},
                    {"jsonrpc": "2.0", "id": "a", "method": "tools/list"},
                ]
            ).encode(),
        )
        assert status == 200
        batch = json.loads(raw)
        assert len(batch) == 1 and batch[0]["id"] == "a"

        status, _, _ = _request(url, method="DELETE", token=bridge.token)
        assert status == 204


def test_bridge_reports_502_on_missing_binary_and_child_crash(tmp_path: Path) -> None:
    srv_script = tmp_path / "echo_mcp.py"
    srv_script.write_text(_ECHO_STDIO_MCP, encoding="utf-8")
    specs = {
        "missing": {"command": [str(tmp_path / "no-such-program")], "env": {}},
        "crasher": {"command": [sys.executable, "-u", str(srv_script)], "env": {}},
    }
    with McpHttpBridge(specs) as bridge:
        status, _, raw = _request(
            bridge.url_for("missing"),
            token=bridge.token,
            body=json.dumps(
                {"jsonrpc": "2.0", "id": 1, "method": "initialize"}
            ).encode(),
        )
        assert status == 502
        assert b"failed to start MCP server missing" in raw

        status, _, raw = _request(
            bridge.url_for("crasher"),
            token=bridge.token,
            body=json.dumps({"jsonrpc": "2.0", "id": 2, "method": "crash"}).encode(),
        )
        assert status == 502
        assert b"boom from mcp" in raw


def test_bridge_cli_injects_http_flags_token_no_proxy_and_passes_stdio(
    tmp_path: Path,
) -> None:
    srv_script = tmp_path / "echo_mcp.py"
    srv_script.write_text(_ECHO_STDIO_MCP, encoding="utf-8")
    fake_codex = tmp_path / "fake_codex.py"
    fake_codex.write_text(
        """
import json, os, sys, urllib.request
prompt = sys.stdin.read()
args = sys.argv[1:]
url = None
token_env = None
for i, arg in enumerate(args):
    if arg == "-c" and i + 1 < len(args):
        val = args[i + 1]
        if val.startswith("mcp_servers.review.url="):
            url = json.loads(val.split("=", 1)[1])
        elif val.startswith("mcp_servers.review.bearer_token_env_var="):
            token_env = json.loads(val.split("=", 1)[1])
token = os.environ[token_env]
req = urllib.request.Request(
    url,
    data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call"}).encode(),
    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=5) as resp:
    reply = json.loads(resp.read())
print(json.dumps({
    "prompt": prompt,
    "argv": args,
    "no_proxy": os.environ.get("NO_PROXY"),
    "mcp_reply": reply["result"],
}))
sys.stderr.write("codex-stderr-ok\\n")
sys.exit(3)
""",
        encoding="utf-8",
    )
    codex_argv = [sys.executable, str(fake_codex), "exec", "--json", "-"]
    cfg = build_bridge_config(
        {"review": ([sys.executable, "-u", str(srv_script)], {"MCP_SRV_VAR": "ok"})},
        codex_argv,
        insert_at=len(codex_argv) - 1,
    )
    cfg_file = tmp_path / "bridge.json"
    cfg_file.write_text(json.dumps(cfg), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-IB", str(bridge_script_path()), str(cfg_file)],
        input=b"hello prompt",
        capture_output=True,
        env={**os.environ, "NO_PROXY": "internal.local"},
        timeout=15,
        check=False,
    )
    assert proc.returncode == 3
    assert b"codex-stderr-ok" in proc.stderr
    out = json.loads(proc.stdout.decode("utf-8"))
    assert out["prompt"] == "hello prompt"
    assert out["argv"][-1] == "-"
    assert (
        f'mcp_servers.review.bearer_token_env_var="{BRIDGE_TOKEN_ENV}"' in out["argv"]
    )
    assert "internal.local" in out["no_proxy"]
    assert "127.0.0.1" in out["no_proxy"]
    assert "localhost" in out["no_proxy"]
    assert out["mcp_reply"] == {
        "method": "tools/call",
        "params": None,
        "srv_env": "ok",
        "leaked_token": None,
    }


def test_bridge_strips_runner_secrets_and_ignores_server_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "placeholder-runner-value")
    monkeypatch.setenv("HOOK_LEASE_TOKEN", "placeholder-lease-value")
    script = tmp_path / "env_and_ping_srv.py"
    script.write_text(
        """
import json, os, sys
for raw in sys.stdin:
    msg = json.loads(raw)
    if "id" not in msg:
        continue
    # Emit a server-initiated request with the same id before the real response.
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "method": "ping"}) + "\\n")
    sys.stdout.write(json.dumps({
        "jsonrpc": "2.0",
        "id": msg["id"],
        "result": {
            "openai_key": os.environ.get("OPENAI_API_KEY"),
            "hook_token": os.environ.get("HOOK_LEASE_TOKEN"),
            "explicit": os.environ.get("EXPLICIT_MCP_VAR"),
        },
    }) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )
    spec = {
        "review": {
            "command": [sys.executable, "-u", str(script)],
            "env": {"EXPLICIT_MCP_VAR": "allowed"},
        }
    }
    with McpHttpBridge(spec, token="tok") as bridge:
        status, _, body = _request(
            bridge.url_for("review"),
            token="tok",
            body=json.dumps(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
            ).encode(),
        )
        assert status == 200
        assert json.loads(body) == {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "openai_key": None,
                "hook_token": None,
                "explicit": "allowed",
            },
        }
