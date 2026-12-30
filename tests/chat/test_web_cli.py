"""CLI, config, adapter validation, and server lifecycle tests for `agentkit.chat.web`."""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import signal
import socket
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

import pytest
from support.chat import chat
from support.cli import SRC_DIR, run_python, write_config
from support.status_feed import KillpgAudit

from agentkit.chat import Core, MockRuntime, _web_cli, autotitle
from agentkit.chat._web_adapter import Subscriber
from agentkit.chat._web_cli import load_config
from agentkit.chat._web_http import LOOPBACK_HOSTS, origin_allowed
from agentkit.chat.web import WebAdapter, WebServer, cli_entrypoint

P = "proj"


def _write_config(tmp_path: Path, **overrides: Any) -> Path:
    data: dict[str, Any] = {
        "data_dir": str(tmp_path / "data"),
        "socket_path": str(tmp_path / "bridge.sock"),
        "t3code": {"base_url": "http://127.0.0.1:9"},
        **overrides,
    }
    return write_config(tmp_path, data, "web.json")


def test_untokened_server_rejects_non_loopback_host(tmp_path: Path) -> None:
    adapter = WebAdapter(tmp_path)
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        for bad_host in ("0.0.0.0", "::", "192.0.2.1", "example.com"):
            with pytest.raises(ValueError, match="Non-loopback host requires"):
                WebServer(router, adapter, host=bad_host, port=0)


def test_tokened_server_skips_host_check(tmp_path: Path) -> None:
    adapter = WebAdapter(tmp_path)
    with (
        chat(tmp_path, adapter, MockRuntime()) as (_, router),
        WebServer(router, adapter, token="s3cret") as server,
    ):
        conn = http.client.HTTPConnection(*server.address, timeout=5)
        hdr = {"Host": "agentkit.chat.example", "Authorization": "Bearer s3cret"}
        conn.request("GET", f"/v1/projects/{P}/threads", headers=hdr)
        assert conn.getresponse().status == 200
        conn.close()


def test_server_binds_ipv6_loopback(tmp_path: Path) -> None:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
            probe.bind(("::1", 0))
    except OSError:
        pytest.skip("IPv6 loopback is unavailable")
    adapter = WebAdapter(tmp_path)
    with (
        chat(tmp_path, adapter, MockRuntime()) as (_, router),
        WebServer(router, adapter, host="::1") as server,
    ):
        assert server.address[0] == "::1"
        assert server.url.startswith("http://[::1]:")
        conn = http.client.HTTPConnection(*server.address, timeout=5)
        conn.request("GET", f"/v1/projects/{P}/threads")
        resp = conn.getresponse()
        body = json.loads(resp.read())
        conn.close()
        assert (resp.status, body) == (200, {"threads": []})


def test_slow_subscriber_is_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = WebAdapter(tmp_path, queue_size=2)
    real_unsub = adapter.unsubscribe
    unsubscribed: list[Subscriber] = []

    def track_unsub(sub: Subscriber) -> None:
        unsubscribed.append(sub)
        real_unsub(sub)

    monkeypatch.setattr(adapter, "unsubscribe", track_unsub)
    sub = adapter.subscribe(P, "k")
    for _ in range(3):
        adapter.on_change(P, "k")
    assert sub.closed and sub.get(0.01) is None
    assert unsubscribed == [sub]
    adapter.on_change(P, "k")
    assert unsubscribed == [sub]
    adapter.close()
    assert adapter.subscribe(P, "k").closed


def test_send_rejects_large_and_unsafe_files(tmp_path: Path) -> None:
    adapter = WebAdapter(tmp_path, max_file_bytes=4)
    big = io.BytesIO(b"12345")
    path = tmp_path / "big.bin"
    path.write_bytes(b"12345")
    with path.open("rb") as fp, pytest.raises(ValueError, match="exceeds"):
        adapter.send(P, "k", "", files=[("big.bin", fp)])
    assert list(adapter.attachment_dir(P, "k").iterdir()) == []
    with path.open("rb") as fp:
        for name in ("..", "a/b", "a\\b", "new\nline"):
            with pytest.raises(ValueError):
                adapter.send(P, "k", "", files=[(name, fp)])
    with pytest.raises(ValueError, match="regular file"):
        adapter.send(P, "k", "", files=[("x", big)])
    with path.open("rb") as fp, pytest.raises(ValueError, match="Invalid"):
        adapter.send(P, "k", "", files=[("x" * 250, fp)])
    a, b = adapter.send(P, "k", "plain"), adapter.send(P, "k", "plain")
    assert a != b and len(a) == 32
    adapter.edit(P, "k", a, "new")


def test_close_without_streams_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit = KillpgAudit(monkeypatch)
    adapter = WebAdapter(tmp_path)
    with chat(tmp_path, adapter, MockRuntime()) as (_, router):
        server = WebServer(router, adapter)
        with server:
            conn = http.client.HTTPConnection(*server.address, timeout=5)
            conn.request("GET", "/v1/health")
            assert conn.getresponse().status == 200
            conn.close()
            [delivery_program] = audit.procs.values()
            delivery_program.kill()
            delivery_program.wait()
            conn.request("GET", "/v1/health")
            answer = conn.getresponse()
            assert (answer.status, answer.read()) == (503, b'{"ok": false}')
            conn.close()
        server.close()


def test_load_config_defaults_and_validation(tmp_path: Path) -> None:
    config = load_config(_write_config(tmp_path))
    assert (config.host, config.port, config.max_open_threads) == (
        "127.0.0.1",
        17920,
        15,
    )
    assert config.t3code == {"base_url": "http://127.0.0.1:9", "timeout": 30.0}
    assert config.autotitle is None
    auto = {"command": ["echo"], "milestones": [1]}
    assert load_config(_write_config(tmp_path, autotitle=auto)).autotitle == auto
    bad_cases: list[tuple[dict[str, Any], str]] = [
        ({"token": "x"}, "secrets"),
        ({"t3code": {"base_url": "http://h", "token": "x"}}, "secrets"),
        ({"t3code": {"base_url": "http://h", "project_id": "p"}}, "unknown"),
        ({"t3code": {"base_url": "http://h", "hidden": False}}, "unknown"),
        ({"t3code": {}}, "base_url"),
        ({"t3code": {"base_url": "http://h", "timeout": 0}}, "timeout"),
        ({"port": 70000}, "port"),
        ({"port": True}, "port"),
        ({"host": ""}, "host"),
        ({"max_open_threads": 0}, "max_open_threads"),
        ({"data_dir": ""}, "data_dir"),
        ({"autotitle": {"milestones": [1]}}, "command"),
        ({"autotitle": {"command": ["x"], "bogus": 1}}, "unknown"),
        ({"autotitle": {"command": ["x"], "max_title_chars": -1}}, "max_title_chars"),
        ({"extra": 1}, "unknown"),
    ]
    for overrides, match in bad_cases:
        with pytest.raises((TypeError, ValueError), match=match):
            load_config(_write_config(tmp_path, **overrides))
    with pytest.raises(TypeError):
        load_config(_write_config(tmp_path, t3code=[]))


def test_cli_entrypoint_wires_autotitle_and_forwards_max_title_chars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import agentkit.chat.t3code as t3code_mod

    made: list[tuple[Any, dict[str, Any]]] = []

    class FakeWatcher:
        def __init__(self, core: Any, **kwargs: Any) -> None:
            made.append((core, kwargs))

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

    class DummyCM:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)
            self.url = "http://127.0.0.1:0"

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

    def stop_now(stack: contextlib.ExitStack, stop: Callable[[], None]) -> None:
        _ = stack
        stop()

    monkeypatch.setattr(autotitle, "AutoTitleWatcher", FakeWatcher)
    monkeypatch.setattr(_web_cli, "install_signals", stop_now)
    monkeypatch.setattr(_web_cli, "WebServer", DummyCM)
    monkeypatch.setattr(t3code_mod, "T3Bridge", DummyCM)
    monkeypatch.setattr(t3code_mod, "T3FailureWatcher", DummyCM)

    echo_cmd = [sys.executable, "-c", "print('a' * 30)"]
    cfg_custom = _write_config(
        tmp_path,
        port=0,
        autotitle={"command": echo_cmd, "interval": 3, "max_title_chars": 12},
    )
    assert cli_entrypoint(["--config", str(cfg_custom)]) == 0
    cfg_default = _write_config(tmp_path, port=0, autotitle={"command": echo_cmd})
    assert cli_entrypoint(["--config", str(cfg_default)]) == 0

    (c_core, custom), (d_core, default) = made
    assert isinstance(c_core, Core) and isinstance(d_core, Core)
    custom_gen = custom.pop("generate")
    default_gen = default["generate"]
    assert custom == {"interval": 3, "project_filter": None}
    assert custom_gen("old", [], True) == autotitle.SetTitle("a" * 12)
    assert default_gen("old", [], True) == autotitle.SetTitle("a" * 24)


def test_cli_rejects_missing_or_bad_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("AGENTKIT_CHAT_WEB_CONFIG", raising=False)
    assert cli_entrypoint([]) == 2
    assert "--config" in capsys.readouterr().err
    assert cli_entrypoint(["--config", str(_write_config(tmp_path, port=-1))]) == 2
    assert "config.port" in capsys.readouterr().err
    bad_url = {"base_url": "ftp://x"}
    assert cli_entrypoint(["--config", str(_write_config(tmp_path, t3code=bad_url))])
    assert "base_url" in capsys.readouterr().err


def test_cli_requires_websockets_before_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_server(*_: object, **__: object) -> None:
        raise AssertionError("WebServer must not start")

    monkeypatch.setitem(sys.modules, "websockets", None)
    monkeypatch.setattr(_web_cli, "WebServer", no_server)
    assert cli_entrypoint(["--config", str(_write_config(tmp_path))]) == 2
    err = capsys.readouterr().err
    assert "agentkit chat web requires agentkit[t3code] (websockets>=15)" in err
    assert "listening" not in err


def test_cli_serves_until_sigterm(tmp_path: Path) -> None:
    config = _write_config(tmp_path, port=0)
    proc_env = {
        **os.environ,
        "PYTHONPATH": SRC_DIR,
        "AGENTKIT_CHAT_WEB_TOKEN": "tok",
    }
    code = "import sys; from agentkit.chat.web import cli_entrypoint; sys.exit(cli_entrypoint())"
    proc = subprocess.Popen(
        [sys.executable, "-c", code, "--config", str(config)],
        env=proc_env,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stderr is not None
        line = ""
        while "listening on" not in line:
            line = proc.stderr.readline()
            assert line, "server exited before listening"
        host, port = line.rsplit("http://", 1)[1].strip().rsplit(":", 1)
        conn = http.client.HTTPConnection(host, int(port), timeout=5)
        conn.request("GET", "/v1/projects/p/threads")
        assert conn.getresponse().status == 401
        conn.close()
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=15) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_core_package_does_not_import_web() -> None:
    code = "import sys, agentkit.chat; print('agentkit.chat.web' in sys.modules)"
    assert run_python(code).strip() == "False"


@pytest.mark.parametrize(
    ("origin", "port", "expected"),
    [
        ("http://localhost:17920", 17920, True),
        ("https://localhost:17920", 17920, True),
        ("http://[::1]:17920", 17920, True),
        ("HTTP://LOCALHOST:17920", 17920, True),
        ("http://localhost", 17920, False),
        ("http://[::1]", 17920, False),
        ("http://localhost:80", 17920, False),
        ("http://localhost:17921", 17920, False),
        ("http://localhost", 80, True),
        ("http://[::1]", 80, True),
        ("http://localhost:80", 80, True),
        ("https://localhost", 80, False),
        ("http://localhost:443", 80, False),
        ("https://localhost", 443, True),
        ("https://[::1]", 443, True),
        ("http://localhost", 443, False),
        ("http://localhost:", 80, False),
        ("http://localhost:17920/", 17920, False),
        ("http://localhost:17920?", 17920, False),
        ("http://localhost:17920#", 17920, False),
        ("http://user@localhost:17920", 17920, False),
        ("ftp://localhost:17920", 17920, False),
        ("http://evil.example:17920", 17920, False),
        ("null", 17920, False),
    ],
)
def test_origin_allowed_requires_exact_effective_port(
    origin: str, port: int, expected: bool
) -> None:
    assert origin_allowed(origin, LOOPBACK_HOSTS, port) is expected


def test_web_adapter_notices_bounded_at_1024_threads(tmp_path: Path) -> None:
    adapter = WebAdapter(tmp_path)
    for i in range(1024):
        adapter.notify(P, f"k{i}", f"notice-{i}")

    adapter.notify(P, "k0", "notice-0-fresh")
    for i in range(1024, 1034):
        adapter.notify(P, f"k{i}", f"notice-{i}")

    assert [n["text"] for n in adapter.list_notices(P, "k0")] == [
        "notice-0",
        "notice-0-fresh",
    ]
    for i in range(1, 11):
        assert adapter.list_notices(P, f"k{i}") == []

    retained = [i for i in range(1034) if adapter.list_notices(P, f"k{i}")]
    assert len(retained) == 1024
    assert retained == [0, *range(11, 1034)]
