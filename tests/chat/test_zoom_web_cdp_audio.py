"""Tests for visible Chrome CDP client and isolated 16 kHz PCM16 audio capture."""

from __future__ import annotations

import logging
import stat
import sys
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from agentkit.chat._zoom_web_audio import (
    IsolatedAudioSink,
    PcmAudioCapture,
    parec_command,
)
from agentkit.chat._zoom_web_cdp import (
    CdpClient,
    CdpError,
    VisibleChromeProcess,
    validate_cdp_url,
)
from tests.chat.support.zoom_web_cdp import FakeCdpServer


def _write_exec(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_isolated_audio_sink_and_pcm_capture(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log = tmp_path / "pactl.log"
    fake_pactl = _write_exec(
        tmp_path / "pactl",
        f"#!{sys.executable}\nimport sys\n"
        f"open({str(log)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1] == 'load-module': print('42')\n",
    )
    with IsolatedAudioSink("zoom_sink", pactl_binary=str(fake_pactl)) as sink:
        assert sink.monitor_source == "zoom_sink.monitor"
        assert sink.module_id == "42"
    lines = log.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("load-module module-null-sink sink_name=zoom_sink")
    assert lines[1] == "unload-module 42"
    assert parec_command("zoom_sink.monitor", parec_binary="/usr/bin/parec")[:3] == [
        "/usr/bin/parec",
        "--device=zoom_sink.monitor",
        "--format=s16le",
    ]

    frames: list[bytes] = []
    done = threading.Event()

    def on_pcm(frame: bytes) -> None:
        frames.append(frame)
        if len(frames) == 2:
            done.set()

    script = (
        "import sys; p = bytes(range(16))\n"
        "sys.stdout.buffer.write(p[:5]); sys.stdout.buffer.flush()\n"
        "sys.stdout.buffer.write(p[5:]); sys.stdout.buffer.flush()\n"
    )
    cap = PcmAudioCapture([sys.executable, "-c", script], on_pcm=on_pcm, frame_bytes=8)
    with cap:
        assert done.wait(timeout=5.0)
    assert frames == [bytes(range(8)), bytes(range(8, 16))]

    with caplog.at_level(logging.ERROR, logger="agentkit.chat.zoom_web.audio"):
        caplog.clear()
        failing = PcmAudioCapture(
            [
                sys.executable,
                "-c",
                "import sys; sys.stderr.write('boom\\n'); sys.exit(3)",
            ],
            on_pcm=lambda _b: None,
            frame_bytes=8,
        )
        failing.start()
        deadline = time.monotonic() + 5.0
        while (
            not any("rc=3" in rec.message for rec in caplog.records)
            and time.monotonic() < deadline
        ):
            time.sleep(0.05)
        failing.start()
        failing.stop()
    assert any(
        "rc=3" in rec.message and "boom" in rec.message for rec in caplog.records
    )


def test_visible_chrome_argv_and_cdp_url(tmp_path: Path) -> None:
    fake_chrome = _write_exec(tmp_path / "google-chrome", "#!/bin/sh\nexit 0\n")
    proc = VisibleChromeProcess(
        profile_dir=tmp_path / "profile",
        initial_url="https://app.zoom.us/wc/home",
        chrome_binary=str(fake_chrome),
    )
    joined = " ".join(proc.argv).lower()
    assert "--remote-debugging-address=127.0.0.1" in proc.argv
    assert "--remote-debugging-port=0" in proc.argv
    assert "headless" not in joined
    assert "automationcontrolled" not in joined
    assert validate_cdp_url("http://127.0.0.1:9222/") == "http://127.0.0.1:9222"
    with pytest.raises(ValueError):
        validate_cdp_url("http://example.com:9222")


def test_cdp_client_zoom_tab_selection_and_enter_events() -> None:
    with FakeCdpServer() as s, CdpClient(s.cdp_url) as client:
        assert client.evaluate("1+1") == "1+1"
        client.insert_text("Hi")
        client.dispatch_enter(shift=True)
        client.dispatch_enter(shift=False)
        assert s.inserted == ["Hi"]
        downs = [e for e in s.keys if e["type"] == "keyDown"]
        assert [(e["modifiers"], e["text"]) for e in downs] == [(8, "\r"), (0, "\r")]

    with (
        FakeCdpServer() as s,
        CdpClient(s.cdp_url, target_url_hint="9999999999") as client,
        pytest.raises(CdpError, match="no matching Zoom Web Chrome tab"),
    ):
        client.evaluate("1")

    other = [
        {
            "type": "page",
            "url": "https://mail.example.com/",
            "webSocketDebuggerUrl": "ws://127.0.0.1:1/x",
        }
    ]
    with (
        FakeCdpServer(targets=other) as s,
        CdpClient(s.cdp_url) as client,
        pytest.raises(CdpError, match="no matching Zoom Web Chrome tab"),
    ):
        client.evaluate("1")

    with (
        FakeCdpServer(page_url="https://app.zoom.us/wc/home") as home_srv,
        FakeCdpServer(
            page_url="https://app.zoom.us/wc/1234567890/join",
            on_evaluate=lambda _e: "meeting-tab",
        ) as meeting_srv,
    ):
        home_srv.targets = [
            {
                "type": "page",
                "url": "https://app.zoom.us/wc/home",
                "webSocketDebuggerUrl": home_srv.ws_url,
            }
        ]
        with CdpClient(home_srv.cdp_url) as client:
            assert client.evaluate("1") == "1"
            assert client.refresh_target() is False
            home_srv.targets.append(
                {
                    "type": "page",
                    "url": "https://app.zoom.us/wc/1234567890/join",
                    "webSocketDebuggerUrl": meeting_srv.ws_url,
                }
            )
            assert client.refresh_target() is True
            assert client.evaluate("1") == "meeting-tab"


def test_refresh_target_tries_each_tab_that_may_show_the_meeting() -> None:
    with (
        FakeCdpServer(on_evaluate=lambda _e: "first") as first,
        FakeCdpServer(on_evaluate=lambda _e: "second") as second,
    ):

        def tab(url: str, server: FakeCdpServer) -> dict[str, str]:
            return {"type": "page", "url": url, "webSocketDebuggerUrl": server.ws_url}

        web_client = "https://app.zoom.us/wc/1234567890/join"
        launcher = "https://us05web.zoom.us/j/1234567890"
        first.targets = [
            tab(web_client, first),
            tab(web_client, second),
            tab(launcher, second),
        ]
        with CdpClient(first.cdp_url) as client:
            for shown in ("first", "second", "first"):
                assert client.evaluate("1") == shown
                assert client.refresh_target() is True
            first.targets = [tab(web_client, second), tab(launcher, first)]
            assert client.evaluate("1") == "second"
            assert client.refresh_target() is False

        first.on_evaluate = Mock(side_effect=ConnectionError)
        first.targets = [tab(web_client, first), tab(web_client, second)]
        with CdpClient(first.cdp_url) as client:
            with pytest.raises(CdpError):
                client.evaluate("1")
            assert client.evaluate("1") == "second"

        first.on_evaluate = lambda _e: "first"
        first.targets = [tab(launcher, first)]
        with CdpClient(first.cdp_url) as client:
            assert client.evaluate("1") == "first"
            first.targets.append(tab(web_client, second))
            first.targets.append(tab(web_client, second))
            first.targets[1]["webSocketDebuggerUrl"] = "ws://127.0.0.1:1/closed"
            assert client.refresh_target() is True
            with pytest.raises(CdpError):
                client.evaluate("1")
            assert client.evaluate("1") == "second"
