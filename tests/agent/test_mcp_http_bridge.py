from __future__ import annotations

import contextlib
import http.client
import json
import os
import subprocess
import sys
import threading
import time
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


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _request(
    url: str,
    *,
    method: str = "POST",
    token: str | None = None,
    body: bytes | None = None,
    session_id: str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    headers: dict[str, str] = {}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if body is not None:
        headers["Content-Type"] = "application/json"
    if session_id is not None:
        headers["Mcp-Session-Id"] = session_id
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with _NO_PROXY_OPENER.open(req, timeout=5) as resp:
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

        status, _, raw = _request(
            bridge.url_for("crasher"),
            token=bridge.token,
            body=json.dumps(
                {"jsonrpc": "2.0", "id": 3, "method": "initialize"}
            ).encode(),
        )
        assert status == 200 and json.loads(raw)["id"] == 3

        status, _, raw = _request(
            bridge.url_for("crasher"),
            token=bridge.token,
            body=json.dumps({"jsonrpc": "2.0", "id": 1.5, "method": "ping"}).encode(),
        )
        assert status == 502 and b"invalid JSON-RPC request id" in raw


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


def test_bridge_strips_runner_secrets_and_answers_server_requests(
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
    if "method" not in msg or "id" not in msg:
        continue
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "method": "ping"}) + "\\n")
    sys.stdout.flush()
    ping_reply = json.loads(sys.stdin.readline())
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": "srv-2", "method": "roots/list"}) + "\\n")
    sys.stdout.flush()
    unsupported_reply = json.loads(sys.stdin.readline())
    sys.stdout.write(json.dumps({
        "jsonrpc": "2.0",
        "id": msg["id"],
        "result": {
            "openai_key": os.environ.get("OPENAI_API_KEY"),
            "hook_token": os.environ.get("HOOK_LEASE_TOKEN"),
            "explicit": os.environ.get("EXPLICIT_MCP_VAR"),
            "ping_reply": ping_reply,
            "unsupported_code": unsupported_reply["error"]["code"],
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
                "ping_reply": {"jsonrpc": "2.0", "id": 1, "result": {}},
                "unsupported_code": -32601,
            },
        }


def test_bridge_delete_resets_child_and_session_id_for_reconnect(
    tmp_path: Path,
) -> None:
    repo_src = str(Path(__file__).resolve().parents[2] / "src")
    srv_script = tmp_path / "real_mcp.py"
    srv_script.write_text(
        f"""
import os, sys
sys.path.insert(0, {repo_src!r})
from agentkit._mcp import McpToolReply, McpToolSpec, object_schema, serve_stdio_mcp
serve_stdio_mcp(
    server_name="demo",
    tools=[McpToolSpec("pid", "pid", object_schema({{}}))],
    call_tool=lambda _name, _args: McpToolReply(str(os.getpid())),
)
""",
        encoding="utf-8",
    )
    spec = {"demo": {"command": [sys.executable, "-u", str(srv_script)], "env": {}}}
    init_body = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    ).encode()
    call_body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "pid", "arguments": {}},
        }
    ).encode()
    with McpHttpBridge(spec, token="tok") as bridge:
        url = bridge.url_for("demo")
        status, h1, raw = _request(url, token="tok", body=init_body)
        assert status == 200 and "result" in json.loads(raw)
        sid1 = h1["Mcp-Session-Id"]

        status, _, raw = _request(url, token="tok", body=call_body, session_id=sid1)
        assert status == 200
        pid1 = json.loads(raw)["result"]["content"][0]["text"]

        status, _, _ = _request(url, method="DELETE", token="tok", session_id="wrong")
        assert status == 404

        status, _, _ = _request(url, method="DELETE", token="tok", session_id=sid1)
        assert status == 204

        status, _, _ = _request(url, token="tok", body=call_body, session_id=sid1)
        assert status == 404

        status, h2, raw = _request(url, token="tok", body=init_body)
        assert status == 200 and "result" in json.loads(raw)
        sid2 = h2["Mcp-Session-Id"]
        assert sid2 != sid1

        status, _, raw = _request(url, token="tok", body=call_body, session_id=sid2)
        assert status == 200
        pid2 = json.loads(raw)["result"]["content"][0]["text"]
        assert pid2 != pid1


def test_bridge_close_does_not_hang_when_child_stops_reading_full_pipe(
    tmp_path: Path,
) -> None:
    stalled = tmp_path / "stalled.py"
    stalled.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    spec = {"stalled": {"command": [sys.executable, "-u", str(stalled)], "env": {}}}
    bridge = McpHttpBridge(spec, token="tok")
    huge = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"blob": "x" * (4 * 1024 * 1024)},
        }
    ).encode()
    done = threading.Event()
    statuses: list[int] = []

    def _send_huge() -> None:
        try:
            with contextlib.suppress(OSError, http.client.HTTPException):
                st, _, _ = _request(bridge.url_for("stalled"), token="tok", body=huge)
                statuses.append(st)
        finally:
            done.set()

    writer = threading.Thread(target=_send_huge, daemon=True)
    writer.start()
    session = bridge.servers["stalled"]._session
    assert session is not None
    deadline = time.monotonic() + 5.0
    while not session._write_lock.locked() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert session._write_lock.locked()
    assert not done.is_set()
    started = time.monotonic()
    bridge.close()
    elapsed = time.monotonic() - started
    assert elapsed < 3.0
    assert done.wait(timeout=3.0)
    assert session._proc is not None and session._proc.poll() is not None


def test_direct_bridge_request_ignores_host_proxy_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    srv_script = tmp_path / "echo_mcp.py"
    srv_script.write_text(_ECHO_STDIO_MCP, encoding="utf-8")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    spec = {"review": {"command": [sys.executable, "-u", str(srv_script)], "env": {}}}
    with McpHttpBridge(spec, token="tok") as bridge:
        status, _, raw = _request(
            bridge.url_for("review"),
            token="tok",
            body=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode(),
        )
        assert status == 200
        assert json.loads(raw)["id"] == 1


def test_bridge_rejects_explicit_null_request_id_and_non_ascii_headers(
    tmp_path: Path,
) -> None:
    srv_script = tmp_path / "echo_mcp.py"
    srv_script.write_text(_ECHO_STDIO_MCP, encoding="utf-8")
    spec = {"review": {"command": [sys.executable, "-u", str(srv_script)], "env": {}}}
    with McpHttpBridge(spec, token="tok") as bridge:
        url = bridge.url_for("review")

        status, _, raw = _request(
            url,
            token="tok",
            body=json.dumps({"jsonrpc": "2.0", "id": None, "method": "ping"}).encode(),
        )
        assert status == 502
        assert b"invalid JSON-RPC request id" in raw

        status, _, raw = _request(
            url,
            token="tok",
            body=json.dumps(
                [
                    {"jsonrpc": "2.0", "method": "notifications/initialized"},
                    {"jsonrpc": "2.0", "id": None, "method": "tools/list"},
                ]
            ).encode(),
        )
        assert status == 502
        assert b"invalid JSON-RPC request id" in raw

        status, _, _ = _request(
            url,
            token="tok",
            session_id="caf\u00e9",
            body=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode(),
        )
        assert status == 404

        status, _, _ = _request(
            url,
            method="DELETE",
            token="tok",
            session_id="caf\u00e9",
        )
        assert status == 404

        status, _, _ = _request(
            url,
            token="t\u00f6k",
            body=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode(),
        )
        assert status == 401


def test_bridge_bounds_server_reply_queue_when_child_stops_reading_stdin(
    tmp_path: Path,
) -> None:
    flooder = tmp_path / "flooder.py"
    flooder.write_text(
        """
import json, sys, time
pad = "y" * 2048
for i in range(400):
    sys.stdout.write(json.dumps({
        "jsonrpc": "2.0",
        "id": f"srv-{i}-{pad}",
        "method": "ping",
    }) + "\\n")
    sys.stdout.flush()
time.sleep(30)
""",
        encoding="utf-8",
    )
    spec = {"flood": {"command": [sys.executable, "-u", str(flooder)], "env": {}}}
    with McpHttpBridge(spec, token="tok") as bridge:
        started = time.monotonic()
        status, _, raw = _request(
            bridge.url_for("flood"),
            token="tok",
            body=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode(),
        )
        elapsed = time.monotonic() - started
        assert status == 502
        assert b"reply queue" in raw
        assert elapsed < 5.0


def test_bridge_detects_child_crash_when_descendant_keeps_stdout_open(
    tmp_path: Path,
) -> None:
    holder_pid_file = tmp_path / "holder.pid"
    crash_script = tmp_path / "crash_with_descendant.py"
    crash_script.write_text(
        f"""
import json, os, subprocess, sys
from pathlib import Path
holder_file = Path({str(holder_pid_file)!r})
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    if msg.get("method") == "crash_with_holder":
        holder = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdin=subprocess.DEVNULL,
            stdout=sys.stdout,
            stderr=sys.stderr,
        )
        holder_file.write_text(str(holder.pid), encoding="utf-8")
        sys.exit(9)
    if "id" in msg:
        sys.stdout.write(json.dumps({{
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": {{"pid": os.getpid()}},
        }}) + "\\n")
        sys.stdout.flush()
""",
        encoding="utf-8",
    )
    spec = {"holder": {"command": [sys.executable, "-u", str(crash_script)], "env": {}}}
    try:
        with McpHttpBridge(spec, token="tok") as bridge:
            url = bridge.url_for("holder")
            init_body = json.dumps(
                {"jsonrpc": "2.0", "id": 1, "method": "initialize"}
            ).encode()
            status, headers, raw = _request(url, token="tok", body=init_body)
            assert status == 200
            sid1 = headers["Mcp-Session-Id"]
            pid1 = json.loads(raw)["result"]["pid"]

            started = time.monotonic()
            status, _, raw = _request(
                url,
                token="tok",
                session_id=sid1,
                body=json.dumps(
                    {"jsonrpc": "2.0", "id": 2, "method": "crash_with_holder"}
                ).encode(),
            )
            elapsed = time.monotonic() - started
            assert status == 502
            assert b"exited with code 9" in raw
            assert elapsed < 3.0

            status, _, _ = _request(
                url,
                token="tok",
                session_id=sid1,
                body=json.dumps({"jsonrpc": "2.0", "id": 3, "method": "ping"}).encode(),
            )
            assert status == 404

            status, _, _ = _request(
                url,
                method="DELETE",
                token="tok",
                session_id=sid1,
            )
            assert status == 404

            status, headers2, raw2 = _request(url, token="tok", body=init_body)
            assert status == 200
            assert headers2["Mcp-Session-Id"] != sid1
            assert json.loads(raw2)["result"]["pid"] != pid1
    finally:
        if holder_pid_file.exists():
            holder_pid = int(holder_pid_file.read_text(encoding="utf-8").strip())
            with contextlib.suppress(OSError):
                os.kill(holder_pid, 9)
