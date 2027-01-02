"""Tests for `agentkit chat zoom-web` config loading and CLI startup."""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import signal
import threading
import time
from pathlib import Path
from typing import Any, Self

import pytest
from support.cli import bridge_config, stop_at_voice, write_config
from support.t3_server import FakeT3
from support.zoom_web_cdp import FakeCdpServer

from agentkit.chat._app import ENV_T3_TOKEN
from agentkit.chat._prompts import meeting_call_prompt
from agentkit.chat._zoom_web_cli import ENV_ZOOM_WEB_CONFIG, load_config
from agentkit.chat.zoom_web import cli_entrypoint


def _base_config(
    tmp_path: Path, base_url: str = "http://127.0.0.1:3773"
) -> dict[str, Any]:
    return bridge_config(
        tmp_path,
        socket_name="t3.sock",
        t3code_overrides={
            "base_url": base_url,
            "provider": "claudeAgent",
            "model": "claude-sonnet-4-5",
        },
        meeting_url="https://app.zoom.us/wc/1234567890/join",
        audio_capture=False,
        poll_interval=0.05,
    )


def test_load_config_example_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_ZOOM_WEB_CONFIG, raising=False)
    example = Path(__file__).resolve().parents[2] / "examples" / "zoom-web.json"
    cfg = load_config(example)
    assert cfg.project == "zoom-web"
    assert cfg.audio_capture is True

    bad = write_config(
        tmp_path, {"data_dir": "d", "socket_path": "s", "t3_token": "x"}, "bad.json"
    )
    with pytest.raises(ValueError, match="secrets"):
        load_config(bad)

    for patch, exc_type in (
        ({"project": None}, TypeError),
        ({"meeting_url": None}, TypeError),
        ({"audio_capture": "false"}, TypeError),
        ({"self_names": "Alice"}, TypeError),
        ({"max_chat_chars": 0}, ValueError),
        ({"poll_interval": 0}, ValueError),
        ({"voice": {"silence_commit_s": "1"}}, ValueError),
        ({"voice": {"silence_commit_s": -1}}, ValueError),
        ({"voice": {"silence_comit_s": 1}}, ValueError),
        ({"voice": {"sample_rate": 16000.0}}, TypeError),
    ):
        p = write_config(
            tmp_path,
            {**_base_config(tmp_path), **patch},
            f"bad_{next(iter(patch))}.json",
        )
        with pytest.raises(exc_type):
            load_config(p)

    assert cli_entrypoint([]) == 2


def test_cli_entrypoint_boots_attach_mode_and_validates_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = {
        "url": "https://app.zoom.us/wc/1234567890/join",
        "title": "Sync - Zoom",
        "inMeeting": False,
        "activeSpeaker": "",
        "selfName": "",
        "chatInputReady": False,
        "chatMessages": [],
    }
    with (
        contextlib.closing(FakeT3()) as t3,
        FakeCdpServer(on_evaluate=lambda _expr: state) as cdp,
    ):
        sock = tmp_path / "t3.sock"
        cfg_path = tmp_path / "zoom-web.json"
        cfg_path.write_text(
            json.dumps(_base_config(tmp_path, t3.base_url)), encoding="utf-8"
        )
        monkeypatch.setenv(ENV_T3_TOKEN, t3.token)

        assert (
            cli_entrypoint(
                [
                    "--config",
                    str(cfg_path),
                    "--cdp-url",
                    cdp.cdp_url,
                    "--session-id",
                    "missing-session",
                ]
            )
            == 2
        )

        t3.threads["sess-a"] = {
            "id": "sess-a",
            "title": "Meeting A",
            "runtimeMode": "approval-required",
            "messages": [],
        }
        t3.threads["sess-b"] = {
            "id": "sess-b",
            "title": "Meeting B",
            "runtimeMode": "approval-required",
            "messages": [],
        }
        base_cfg = _base_config(tmp_path, t3.base_url)
        base_cfg["meeting_url"] = "https://app.zoom.us/wc/home"
        cfg_path.write_text(json.dumps(base_cfg), encoding="utf-8")

        for sid in ("sess-a", "sess-b"):
            done = threading.Event()

            def _stop_soon(stop_evt: threading.Event = done) -> None:
                deadline = time.monotonic() + 10.0
                while (
                    not stop_evt.is_set()
                    and not sock.exists()
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.05)
                if not stop_evt.is_set():
                    time.sleep(0.1)
                    if not stop_evt.is_set():
                        os.kill(os.getpid(), signal.SIGTERM)

            stopper = threading.Thread(target=_stop_soon, daemon=True)
            stopper.start()
            try:
                rc = cli_entrypoint(
                    [
                        "--config",
                        str(cfg_path),
                        "--cdp-url",
                        cdp.cdp_url,
                        "--session-id",
                        sid,
                    ]
                )
            finally:
                done.set()
                stopper.join(timeout=3.0)
            assert rc == 0


def test_the_bridge_tells_the_agents_how_to_speak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts = stop_at_voice(monkeypatch)
    with contextlib.closing(FakeT3()) as t3, FakeCdpServer() as cdp:
        monkeypatch.setenv(ENV_T3_TOKEN, t3.token)
        config = _base_config(tmp_path, t3.base_url)
        path = write_config(tmp_path, config)
        flags = ["--config", str(path), "--cdp-url", cdp.cdp_url]
        assert cli_entrypoint(flags) == 2
    assert prompts == [meeting_call_prompt(config["socket_path"])]


def test_the_connector_exits_when_the_meeting_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    polls = itertools.count()
    stop = threading.Timer(10, os.kill, (os.getpid(), signal.SIGTERM))
    with (
        contextlib.closing(FakeT3()) as t3,
        FakeCdpServer(
            on_evaluate=lambda _expr: {"inMeeting": True, "hasEnded": next(polls) > 1}
        ) as cdp,
    ):
        monkeypatch.setenv(ENV_T3_TOKEN, t3.token)
        path = write_config(tmp_path, _base_config(tmp_path, t3.base_url))
        stop.start()
        try:
            assert (
                cli_entrypoint(["--config", str(path), "--cdp-url", cdp.cdp_url]) == 0
            )
            assert not stop.finished.is_set()
        finally:
            stop.cancel()


def test_stalled_delivery_does_not_keep_chrome_or_connector_alive_past_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import agentkit.chat._zoom_web_cli as zoom_cli
    import agentkit.chat.zoom_web as zoom_web_mod

    monkeypatch.setattr(zoom_web_mod, "_LAST_MESSAGES_TIMEOUT_S", 0.2)
    polls = itertools.count()
    chrome_closed = threading.Event()
    chrome_wait_release = threading.Event()

    with contextlib.closing(FakeT3()) as t3, FakeCdpServer() as cdp:
        t3.threads["sess-1"] = {
            "id": "sess-1",
            "title": "Sync",
            "runtimeMode": "approval-required",
            "messages": [],
        }

        def on_eval(_expr: str) -> dict[str, Any]:
            n = next(polls)
            if n == 0:
                return {
                    "url": "https://app.zoom.us/wc/1234567890/join",
                    "title": "Sync - Zoom",
                    "inMeeting": True,
                    "hasEnded": False,
                    "chatInputReady": True,
                    "chatMessages": [],
                }
            t3.hang = True
            return {
                "url": "https://app.zoom.us/wc/1234567890/join",
                "title": "Sync - Zoom",
                "inMeeting": True,
                "hasEnded": True,
                "chatInputReady": True,
                "chatMessages": [
                    {
                        "id": "final-1",
                        "sender": "Alice",
                        "text": "final message before stall",
                    }
                ],
            }

        cdp.on_evaluate = on_eval

        class FakeChrome:
            def __init__(self, **_kwargs: Any) -> None:
                self.cdp_url = cdp.cdp_url

            def __enter__(self) -> Self:
                return self

            def __exit__(self, *_: object) -> None:
                self.close()

            def wait(self, timeout: float | None = None) -> int | None:
                chrome_wait_release.wait(timeout)
                return 0

            def close(self) -> None:
                chrome_closed.set()
                chrome_wait_release.set()

        monkeypatch.setattr(zoom_cli, "VisibleChromeProcess", FakeChrome)
        monkeypatch.setenv(ENV_T3_TOKEN, t3.token)
        cfg = _base_config(tmp_path, t3.base_url)
        cfg["t3code"]["timeout"] = 10.0
        path = write_config(tmp_path, cfg)

        started = time.monotonic()
        try:
            rc = cli_entrypoint(["--config", str(path), "--session-id", "sess-1"])
        finally:
            chrome_wait_release.set()
        elapsed = time.monotonic() - started
        assert rc == 0
        assert chrome_closed.is_set()
        assert elapsed < 3.0
        from agentkit.chat._core import Core
        from agentkit.chat.testing import MockAdapter

        with Core(data_dir=cfg["data_dir"], adapter=MockAdapter()) as core:
            saved = [
                m
                for thread in core.list_threads("zoom-web")
                for m in core.list_messages("zoom-web", thread.key)
            ]
        assert any("final message before stall" in m.text for m in saved)


def test_sigterm_does_not_abort_healthy_in_flight_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    polls = itertools.count()
    sigterm_sent = threading.Event()
    dispatches: list[dict[str, Any]] = []

    with contextlib.closing(FakeT3()) as t3, FakeCdpServer() as cdp:
        t3.threads["sess-1"] = {
            "id": "sess-1",
            "title": "Sync",
            "runtimeMode": "approval-required",
            "messages": [],
        }

        def on_dispatch(payload: dict[str, Any]) -> None:
            dispatches.append(payload)
            if not sigterm_sent.is_set():
                sigterm_sent.set()
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(0.15)

        t3.on_dispatch = on_dispatch

        def on_eval(_expr: str) -> dict[str, Any]:
            n = next(polls)
            msgs = (
                []
                if n == 0
                else [{"id": "m-1", "sender": "Alice", "text": "healthy turn"}]
            )
            return {
                "url": "https://app.zoom.us/wc/1234567890/join",
                "title": "Sync - Zoom",
                "inMeeting": True,
                "hasEnded": False,
                "chatInputReady": True,
                "chatMessages": msgs,
            }

        cdp.on_evaluate = on_eval
        monkeypatch.setenv(ENV_T3_TOKEN, t3.token)
        cfg = _base_config(tmp_path, t3.base_url)
        path = write_config(tmp_path, cfg)
        stop = threading.Timer(10, os.kill, (os.getpid(), signal.SIGTERM))
        stop.start()
        try:
            rc = cli_entrypoint(
                [
                    "--config",
                    str(path),
                    "--cdp-url",
                    cdp.cdp_url,
                    "--session-id",
                    "sess-1",
                ]
            )
        finally:
            stop.cancel()

        assert rc == 0
        assert sigterm_sent.is_set()
        assert len(dispatches) == 1
        from agentkit.chat._router_store import RouterStore

        rows, _ = RouterStore(cfg["data_dir"]).load_v2()
        assert len(rows) == 1
        assert rows[0].cur == 0
