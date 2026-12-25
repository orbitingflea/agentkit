"""`agentkit chat zoom-web` config loading and CLI runner on `_app_config` and `_app`."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import logging
import os
import signal
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import Any

from agentkit.chat._app import open_t3_stack
from agentkit.chat._app_config import (
    load_object,
    parse_t3code,
    reject_unknown_keys,
    require_path,
)
from agentkit.chat._core import Core
from agentkit.chat._prompts import t3_reply_hint
from agentkit.chat._router import Router
from agentkit.chat._validate import check_seconds, positive_int, segment
from agentkit.chat._voice_segmenter import VoiceSegmenterConfig
from agentkit.chat._zoom_web_audio import (
    CAPTURE_BACKENDS,
    IsolatedAudioSink,
    PcmAudioCapture,
    resolve_capture_command,
    validate_sink_name,
)
from agentkit.chat._zoom_web_cdp import (
    DEFAULT_ZOOM_HOME_URL,
    CdpClient,
    VisibleChromeProcess,
    validate_cdp_url,
)
from agentkit.chat._zoom_web_dom import ZoomWebDom
from agentkit.chat.zoom_web import (
    DEFAULT_MAX_CHAT_CHARS,
    DEFAULT_POLL_INTERVAL,
    DEFAULT_SPEAKER_HOLD_SECONDS,
    ZoomWebAdapter,
    derive_meeting_key,
    zoom_web_system_prompt,
)

__all__ = [
    "ENV_T3_TOKEN",
    "ENV_ZOOM_WEB_CONFIG",
    "ZoomWebConfig",
    "load_config",
    "run",
]

ENV_ZOOM_WEB_CONFIG = "AGENTKIT_CHAT_ZOOM_WEB_CONFIG"
ENV_T3_TOKEN = "AGENTKIT_CHAT_T3_TOKEN"

_SECRET_HINT = f"set {ENV_T3_TOKEN} for T3 Code authentication"
_SECRET_KEY_PARTS = ("token", "secret", "password", "cookie")
_CONFIG_KEYS = frozenset(
    {
        "data_dir",
        "socket_path",
        "project",
        "meeting_url",
        "meeting_key",
        "meeting_title",
        "session_id",
        "profile_dir",
        "chrome_binary",
        "cdp_url",
        "cdp_port",
        "display",
        "audio_sink_name",
        "audio_capture",
        "poll_interval",
        "speaker_hold_seconds",
        "max_chat_chars",
        "self_names",
        "require_in_meeting",
        "voice",
        "t3code",
    }
)
_VOICE_KEYS = frozenset(
    {
        "speech_rms_start",
        "speech_rms_continue",
        "pre_roll_s",
        "min_speech_s",
        "pause_check_s",
        "silence_commit_s",
        "early_chunk_s",
        "max_utterance_s",
        "endpoint_window_s",
    }
)


@dataclass(frozen=True, slots=True)
class ZoomWebConfig:
    """Validated JSON configuration for `agentkit chat zoom-web`."""

    data_dir: str
    socket_path: str
    project: str
    t3code: dict[str, Any]
    meeting_url: str = DEFAULT_ZOOM_HOME_URL
    meeting_key: str | None = None
    meeting_title: str | None = None
    session_id: str | None = None
    profile_dir: str | None = None
    chrome_binary: str | None = None
    cdp_url: str | None = None
    cdp_port: int = 0
    display: str | None = None
    audio_sink_name: str | None = None
    audio_capture: str = "auto"
    poll_interval: float = DEFAULT_POLL_INTERVAL
    speaker_hold_seconds: float = DEFAULT_SPEAKER_HOLD_SECONDS
    max_chat_chars: int = DEFAULT_MAX_CHAT_CHARS
    self_names: tuple[str, ...] = ()
    require_in_meeting: bool = True
    voice: VoiceSegmenterConfig = field(default_factory=VoiceSegmenterConfig)


def _check_config_keys(data: Mapping[str, Any]) -> None:
    unknown = sorted(set(data) - _CONFIG_KEYS)
    if any(any(part in key.lower() for part in _SECRET_KEY_PARTS) for key in unknown):
        raise ValueError(f"config must not hold secrets; {_SECRET_HINT}")
    reject_unknown_keys(data, _CONFIG_KEYS, "config", secret_hint=_SECRET_HINT)


def _optional_str(data: Mapping[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"config.{key} must be a non-empty string")
    return value.strip()


def _parse_voice(value: object) -> VoiceSegmenterConfig:
    if value is None:
        return VoiceSegmenterConfig()
    if not isinstance(value, Mapping):
        raise TypeError("config.voice must be a JSON object")
    reject_unknown_keys(value, _VOICE_KEYS, "config.voice")
    kwargs: dict[str, Any] = {}
    for key, raw in value.items():
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise TypeError(f"config.voice.{key} must be a number")
        kwargs[key] = float(raw)
    return VoiceSegmenterConfig(**kwargs)


def _parse_self_names(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError("config.self_names must be a list of non-empty strings")
    return tuple(item.strip() for item in value)


def load_config(path: str | Path) -> ZoomWebConfig:
    """Load and validate an `agentkit chat zoom-web` JSON config file."""
    data = load_object(path)
    _check_config_keys(data)
    t3code = parse_t3code(
        data.get("t3code"), attach_only=False, secret_hint=_SECRET_HINT
    )
    project = data.get("project", "zoom-web")
    segment(project, "config.project")
    meeting_url = _optional_str(data, "meeting_url") or DEFAULT_ZOOM_HOME_URL
    cdp_url = _optional_str(data, "cdp_url")
    if cdp_url is not None:
        cdp_url = validate_cdp_url(cdp_url)
    cdp_port = data.get("cdp_port", 0)
    if (
        isinstance(cdp_port, bool)
        or not isinstance(cdp_port, int)
        or not 0 <= cdp_port <= 65535
    ):
        raise ValueError("config.cdp_port must be an integer from 0 to 65535")
    audio_sink_name = _optional_str(data, "audio_sink_name")
    if audio_sink_name is not None:
        audio_sink_name = validate_sink_name(audio_sink_name)
    audio_capture = data.get("audio_capture", "auto")
    if not isinstance(audio_capture, str) or audio_capture not in CAPTURE_BACKENDS:
        raise ValueError(
            f"config.audio_capture must be one of {sorted(CAPTURE_BACKENDS)}"
        )
    poll_interval = check_seconds(
        data.get("poll_interval", DEFAULT_POLL_INTERVAL),
        "config.poll_interval",
        allow_zero=False,
    )
    speaker_hold = check_seconds(
        data.get("speaker_hold_seconds", DEFAULT_SPEAKER_HOLD_SECONDS),
        "config.speaker_hold_seconds",
        allow_zero=True,
    )
    max_chat_chars = positive_int(
        data.get("max_chat_chars", DEFAULT_MAX_CHAT_CHARS), "config.max_chat_chars"
    )
    require_in_meeting = data.get("require_in_meeting", True)
    if not isinstance(require_in_meeting, bool):
        raise TypeError("config.require_in_meeting must be a bool")
    return ZoomWebConfig(
        data_dir=require_path(data, "data_dir"),
        socket_path=require_path(data, "socket_path"),
        project=project,
        t3code=t3code,
        meeting_url=meeting_url,
        meeting_key=_optional_str(data, "meeting_key"),
        meeting_title=_optional_str(data, "meeting_title"),
        session_id=_optional_str(data, "session_id"),
        profile_dir=_optional_str(data, "profile_dir"),
        chrome_binary=_optional_str(data, "chrome_binary"),
        cdp_url=cdp_url,
        cdp_port=cdp_port,
        display=_optional_str(data, "display"),
        audio_sink_name=audio_sink_name,
        audio_capture=audio_capture,
        poll_interval=poll_interval,
        speaker_hold_seconds=speaker_hold,
        max_chat_chars=max_chat_chars,
        self_names=_parse_self_names(data.get("self_names")),
        require_in_meeting=require_in_meeting,
        voice=_parse_voice(data.get("voice")),
    )


def _install_stop_signals(stack: contextlib.ExitStack, stop_fn: Any) -> None:
    def handle(_signum: int, _frame: FrameType | None) -> None:
        stop_fn()

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous = signal.signal(signum, handle)
        stack.callback(signal.signal, signum, previous)


def run(argv: Sequence[str] | None = None) -> int:
    """Run the `agentkit chat zoom-web` bridge using a visible Chrome window."""
    parser = argparse.ArgumentParser(
        prog="agentkit chat zoom-web",
        description=(
            "Run the transitional visible-Chrome Zoom Web connector for T3 Code. "
            "Sign in, click Join, and complete any verification manually in Chrome."
        ),
    )
    parser.add_argument(
        "--config",
        help=f"Path to the JSON config file (defaults to {ENV_ZOOM_WEB_CONFIG}).",
    )
    parser.add_argument("--url", help="Zoom Web meeting URL to open in visible Chrome.")
    parser.add_argument("--meeting-key", help="Override the chat thread key.")
    parser.add_argument("--title", help="Override the chat thread title.")
    parser.add_argument(
        "--cdp-url",
        help="Attach to an already-running visible Chrome CDP URL (e.g. http://127.0.0.1:9222).",
    )
    parser.add_argument(
        "--session-id",
        help="Bind this meeting thread to an existing T3 Code session ID.",
    )
    args = parser.parse_args(argv)
    config_path = args.config or os.environ.get(ENV_ZOOM_WEB_CONFIG, "")
    if not config_path:
        print(
            f"agentkit chat zoom-web: pass --config or set {ENV_ZOOM_WEB_CONFIG}",
            file=sys.stderr,
        )
        return 2
    if importlib.util.find_spec("websockets") is None:
        print(
            "agentkit chat zoom-web requires agentkit[t3code] (websockets>=15)",
            file=sys.stderr,
        )
        return 2
    try:
        config = load_config(config_path)
        meeting_url = args.url.strip() if args.url else config.meeting_url
        meeting_key = (
            args.meeting_key.strip()
            if args.meeting_key
            else (config.meeting_key or derive_meeting_key(meeting_url))
        )
        meeting_title = (
            args.title.strip() if args.title else (config.meeting_title or meeting_key)
        )
        cdp_url = validate_cdp_url(args.cdp_url) if args.cdp_url else config.cdp_url
        session_id = args.session_id.strip() if args.session_id else config.session_id
        from agentkit.chat.t3code import T3Bridge, T3FailureWatcher, T3Runtime

        prompt = zoom_web_system_prompt(config.socket_path)
        t3_kwargs: dict[str, Any] = {
            "runtime_mode": "approval-required",
            **config.t3code,
        }
        runtime = T3Runtime(
            **t3_kwargs,
            token=os.environ.get(ENV_T3_TOKEN, ""),
            system_prompt=prompt,
            reply_hint=t3_reply_hint(config.socket_path, supports_edit=False),
        )
    except (OSError, TypeError, ValueError) as exc:
        print(f"agentkit chat zoom-web: {exc}", file=sys.stderr)
        return 2

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    with contextlib.ExitStack() as stack:
        try:
            sink: IsolatedAudioSink | None = None
            audio_source: str | None = None
            if config.audio_capture != "disabled":
                if cdp_url is None:
                    sink_name = config.audio_sink_name or f"agentkit_zoom_{os.getpid()}"
                    sink = stack.enter_context(IsolatedAudioSink(sink_name))
                    audio_source = sink.monitor_source
                elif config.audio_sink_name:
                    audio_source = f"{config.audio_sink_name}.monitor"

            if cdp_url is None:
                profile_dir = (
                    Path(config.profile_dir)
                    if config.profile_dir
                    else Path(config.data_dir) / "zoom_web_profile"
                )
                chrome = stack.enter_context(
                    VisibleChromeProcess(
                        profile_dir=profile_dir,
                        initial_url=meeting_url,
                        chrome_binary=config.chrome_binary,
                        cdp_port=config.cdp_port,
                        pulse_sink=sink.sink_name if sink is not None else None,
                        display=config.display,
                    )
                )
                cdp_url = chrome.cdp_url

            cdp_client = stack.enter_context(
                CdpClient(cdp_url, target_url_hint=meeting_url)
            )
            dom = ZoomWebDom(cdp_client)
            capture_cmd = (
                resolve_capture_command(
                    audio_source,
                    backend=config.audio_capture,
                    sample_rate=config.voice.sample_rate,
                    frame_ms=config.voice.frame_ms,
                )
                if audio_source is not None
                else None
            )
            adapter_holder: list[ZoomWebAdapter] = []

            def _on_pcm(pcm: bytes) -> None:
                adapter_holder[0].push_audio_pcm(pcm)

            audio_capture = (
                PcmAudioCapture(
                    capture_cmd,
                    on_pcm=_on_pcm,
                    frame_bytes=config.voice.frame_bytes,
                )
                if capture_cmd is not None
                else None
            )
            adapter = ZoomWebAdapter(
                data_dir=config.data_dir,
                dom=dom,
                project=config.project,
                meeting_key=meeting_key,
                meeting_title=meeting_title,
                audio_capture=audio_capture,
                segmenter_config=config.voice,
                poll_interval=config.poll_interval,
                speaker_hold_seconds=config.speaker_hold_seconds,
                max_chat_chars=config.max_chat_chars,
                self_names=config.self_names,
                require_in_meeting=config.require_in_meeting,
            )
            adapter_holder.append(adapter)
            _install_stop_signals(stack, adapter.stop)
            t3 = stack.enter_context(
                open_t3_stack(
                    data_dir=config.data_dir,
                    adapter=adapter,
                    runtime=runtime,
                    socket_path=config.socket_path,
                    system_prompt=prompt,
                    validate_bind_session=runtime.validate_session,
                    core_factory=Core,
                    router_factory=Router,
                    bridge_factory=T3Bridge,
                    watcher_factory=T3FailureWatcher,
                )
            )
            if session_id is not None:
                t3.router.bind_thread(
                    config.project, meeting_key, session_id, title=meeting_title
                )
            adapter.bind(t3.router)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            print(f"agentkit chat zoom-web: {exc}", file=sys.stderr)
            return 2

        print(
            f"agentkit chat zoom-web: connected to visible Chrome ({cdp_url}); "
            f"sign in, click Join, and handle any verification manually in Chrome "
            f"(thread key: {meeting_key})",
            file=sys.stderr,
            flush=True,
        )
        with contextlib.suppress(KeyboardInterrupt):
            adapter.run()
    return 0
