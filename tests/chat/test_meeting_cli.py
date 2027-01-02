"""Tests for `agentkit chat meeting` CLI config and default socket discovery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Self

import pytest
from support.attendee import receiver, sample_meeting_config
from support.cli import stop_at_voice, write_config
from support.t3_server import FakeT3

from agentkit.chat import _meeting_cli
from agentkit.chat._app import ENV_T3_TOKEN
from agentkit.chat._meeting_attendee import ENV_ATTENDEE_API_KEY
from agentkit.chat._prompts import meeting_call_prompt
from agentkit.chat.meeting import cli_entrypoint


def test_meeting_join_resolves_default_control_socket(
    tmp_path: Path,
    sock_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = tmp_path / "agentkit-chat-meeting" / "config.json"
    default_sock = sock_dir / "agentkit-chat-meeting" / "meeting.sock"
    for folder in (config.parent, default_sock.parent):
        folder.mkdir()
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(sock_dir))
    monkeypatch.setenv("T3CODE_THREAD_ID", "tid-existing")
    monkeypatch.delenv("AGENTKIT_CHAT_MEETING_SOCKET", raising=False)
    monkeypatch.delenv("AGENTKIT_CHAT_MEETING_CONFIG", raising=False)

    def join(*flags: str) -> int:
        return cli_entrypoint(["join", "https://meet.google.com/abc-defg-hij", *flags])

    assert join() == 2
    assert "AGENTKIT_CHAT_MEETING_SOCKET" in capsys.readouterr().err

    sock = sock_dir / "meeting.sock"
    with receiver(sock, on_control=lambda session, _c, _a: {"session": session}):
        sample = sample_meeting_config(tmp_path, control_socket_path=str(sock))
        config.write_text(json.dumps(sample), encoding="utf-8")
        assert join() == 0
        assert json.loads(capsys.readouterr().out) == {"session": "tid-existing"}

        # A config that the user names must be there.
        with monkeypatch.context() as named:
            named.setenv("AGENTKIT_CHAT_MEETING_CONFIG", str(tmp_path / "missing.json"))
            assert join() == 2

        # The named socket goes before the default config.
        config.write_text("{invalid json", encoding="utf-8")
        with monkeypatch.context() as named:
            named.setenv("AGENTKIT_CHAT_MEETING_SOCKET", str(sock))
            assert join("--new-thread") == 0
        assert json.loads(capsys.readouterr().out) == {"session": ""}

        # Without a config, the socket in the default data folder is used.
        config.unlink()
        default_sock.symlink_to(sock)
        assert join() == 0


def test_meeting_server_reports_a_value_that_a_client_rejects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(ENV_ATTENDEE_API_KEY, "key")
    monkeypatch.setenv(ENV_T3_TOKEN, "token")
    config = sample_meeting_config(tmp_path)
    config["t3code"]["base_url"] = "ftp://127.0.0.1"
    path = write_config(tmp_path, config, "meeting.json")
    assert cli_entrypoint(["--config", str(path)]) == 2
    assert "base_url" in capsys.readouterr().err


def test_the_end_of_speech_detector_is_used_only_if_t3_can_prepare_it(
    tmp_path: Path, fake: FakeT3, monkeypatch: pytest.MonkeyPatch
) -> None:
    detectors: list[object] = []

    def stop_before_serving(**options: Any) -> None:
        detectors.append(options["turn_endpoint_fn"])
        raise ValueError("stop here")

    monkeypatch.setattr(_meeting_cli, "MeetingAdapter", stop_before_serving)
    monkeypatch.setenv(ENV_ATTENDEE_API_KEY, "key")
    path = tmp_path / "meeting.json"
    monkeypatch.setenv(ENV_T3_TOKEN, fake.token)
    for base_url in (fake.base_url, "http://127.0.0.1:1"):
        config = sample_meeting_config(tmp_path, use_t3_turn_endpoint=True)
        config["t3code"]["base_url"] = base_url
        path.write_text(json.dumps(config), encoding="utf-8")
        assert cli_entrypoint(["--config", str(path)]) == 2
    assert fake.turn_endpoint_prepares == 1
    assert callable(detectors[0]) and detectors[1] is None


def test_the_bridge_tells_the_agents_how_to_speak(
    tmp_path: Path, fake: FakeT3, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompts = stop_at_voice(monkeypatch)
    monkeypatch.setenv(ENV_ATTENDEE_API_KEY, "key")
    monkeypatch.setenv(ENV_T3_TOKEN, fake.token)
    config = sample_meeting_config(tmp_path)
    config["t3code"]["base_url"] = fake.base_url
    path = write_config(tmp_path, config, "meeting.json")
    with pytest.raises(ValueError, match="stop here"):
        cli_entrypoint(["--config", str(path)])
    assert prompts == [meeting_call_prompt(config["socket_path"])]
    assert "voice_speak" in prompts[0] and "${" not in prompts[0]


def test_meeting_shutdown_stops_receiver_before_flush_and_stack_close(
    tmp_path: Path, fake: FakeT3, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []

    class FakeStack:
        router = object()
        core = object()

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            events.append("stack_close")

    class FakeReceiver:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            events.append("receiver_close")

    monkeypatch.setattr(_meeting_cli, "open_t3_stack", lambda **_kw: FakeStack())
    monkeypatch.setattr(_meeting_cli, "MeetingReceiverServer", FakeReceiver)
    monkeypatch.setattr(
        _meeting_cli, "install_signals", lambda _s, set_stop: set_stop()
    )
    monkeypatch.setattr(
        _meeting_cli.MeetingAdapter,
        "bind",
        lambda self, _router, **_kw: None,
    )
    monkeypatch.setattr(
        _meeting_cli.MeetingAdapter,
        "flush_all",
        lambda self: events.append("flush_all"),
    )
    monkeypatch.setenv(ENV_ATTENDEE_API_KEY, "key")
    monkeypatch.setenv(ENV_T3_TOKEN, fake.token)
    config = sample_meeting_config(tmp_path)
    config["t3code"]["base_url"] = fake.base_url
    path = write_config(tmp_path, config, "meeting.json")
    assert cli_entrypoint(["--config", str(path)]) == 0
    assert events == ["receiver_close", "flush_all", "stack_close"]
