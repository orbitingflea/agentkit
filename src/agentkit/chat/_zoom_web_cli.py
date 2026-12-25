"""CLI configuration and runner for the standalone visible-Chrome Zoom Web bridge."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import logging
import os
import signal
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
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
from agentkit.chat._validate import check_seconds, opt_bool, positive_int, segment
from agentkit.chat._voice_segmenter import VoiceSegmenterConfig
from agentkit.chat._zoom_web_audio import (
    IsolatedAudioSink,
    PcmAudioCapture,
    parec_command,
)
from agentkit.chat._zoom_web_cdp import (
    CdpClient,
    VisibleChromeProcess,
    validate_cdp_url,
)
from agentkit.chat._zoom_web_dom import (
    DEFAULT_MAX_CHAT_CHARS,
    ZoomWebDom,
    derive_meeting_key,
    extract_meeting_id_key,
)
from agentkit.chat.zoom_web import (
    DEFAULT_POLL_INTERVAL,
    DEFAULT_SPEAKER_HOLD_SECONDS,
    ZoomWebAdapter,
    zoom_web_system_prompt,
)

__all__ = [
    "DEFAULT_MEETING_URL",
    "ENV_T3_TOKEN",
    "ENV_ZOOM_WEB_CONFIG",
    "ZoomWebConfig",
    "load_config",
    "run",
]

logger = logging.getLogger("agentkit.chat.zoom_web.cli")

ENV_ZOOM_WEB_CONFIG = "AGENTKIT_CHAT_ZOOM_WEB_CONFIG"
ENV_T3_TOKEN = "AGENTKIT_CHAT_T3_TOKEN"
DEFAULT_MEETING_URL = "https://app.zoom.us/wc/home"

_TOP_KEYS = frozenset(
    {
        "data_dir",
        "socket_path",
        "project",
        "meeting_url",
        "meeting_key",
        "meeting_title",
        "cdp_url",
        "chrome_binary",
        "profile_dir",
        "display",
        "audio_capture",
        "audio_sink_name",
        "poll_interval",
        "speaker_hold_seconds",
        "max_chat_chars",
        "self_names",
        "require_in_meeting",
        "session_id",
        "voice",
        "t3code",
    }
)


@dataclass(frozen=True, slots=True)
class ZoomWebConfig:
    """Validated configuration for `agentkit chat zoom-web`."""

    data_dir: str
    socket_path: str
    t3code: dict[str, Any]
    project: str = "zoom-web"
    meeting_url: str = DEFAULT_MEETING_URL
    meeting_key: str | None = None
    meeting_title: str | None = None
    cdp_url: str | None = None
    chrome_binary: str | None = None
    profile_dir: str | None = None
    display: str | None = None
    audio_capture: bool = True
    audio_sink_name: str | None = None
    poll_interval: float = DEFAULT_POLL_INTERVAL
    speaker_hold_seconds: float = DEFAULT_SPEAKER_HOLD_SECONDS
    max_chat_chars: int = DEFAULT_MAX_CHAT_CHARS
    self_names: tuple[str, ...] = ()
    require_in_meeting: bool = True
    session_id: str | None = None
    voice: VoiceSegmenterConfig = field(default_factory=VoiceSegmenterConfig)


def _check_str(raw: dict[str, Any], key: str, default: str) -> str:
    if key not in raw:
        return default
    val = raw[key]
    if not isinstance(val, str) or not val.strip():
        raise TypeError(f"config.{key} must be a non-empty string")
    return val.strip()


def _check_opt_str(raw: dict[str, Any], key: str) -> str | None:
    if key not in raw or raw[key] is None:
        return None
    val = raw[key]
    if not isinstance(val, str):
        raise TypeError(f"config.{key} must be a string")
    return val.strip() or None


def load_config(path: str | Path) -> ZoomWebConfig:
    """Load and validate a Zoom Web connector JSON config file."""
    raw = load_object(path)
    reject_unknown_keys(
        raw,
        _TOP_KEYS,
        "config",
        secret_hint=f"pass T3 tokens via {ENV_T3_TOKEN}",
    )
    data_dir = require_path(raw, "data_dir")
    socket_path = require_path(raw, "socket_path")
    project = _check_str(raw, "project", "zoom-web")
    segment(project, "config.project")
    t3code = parse_t3code(
        raw.get("t3code"),
        secret_hint=f"pass T3 tokens via {ENV_T3_TOKEN}",
    )
    raw_cdp = _check_opt_str(raw, "cdp_url")
    cdp_url = validate_cdp_url(raw_cdp) if raw_cdp else None
    voice_raw = raw.get("voice", {})
    if not isinstance(voice_raw, dict):
        raise TypeError("config.voice must be a JSON object")
    voice = VoiceSegmenterConfig(**voice_raw)
    self_raw = raw.get("self_names", [])
    if not isinstance(self_raw, list) or not all(isinstance(n, str) for n in self_raw):
        raise TypeError("config.self_names must be a list of strings")
    self_names = tuple(n.strip() for n in self_raw if n.strip())
    return ZoomWebConfig(
        data_dir=data_dir,
        socket_path=socket_path,
        t3code=t3code,
        project=project,
        meeting_url=_check_str(raw, "meeting_url", DEFAULT_MEETING_URL),
        meeting_key=_check_opt_str(raw, "meeting_key"),
        meeting_title=_check_opt_str(raw, "meeting_title"),
        cdp_url=cdp_url,
        chrome_binary=_check_opt_str(raw, "chrome_binary"),
        profile_dir=_check_opt_str(raw, "profile_dir"),
        display=_check_opt_str(raw, "display"),
        audio_capture=opt_bool(raw, "audio_capture", default=True),
        audio_sink_name=_check_opt_str(raw, "audio_sink_name"),
        poll_interval=check_seconds(
            raw.get("poll_interval", DEFAULT_POLL_INTERVAL),
            "config.poll_interval",
            allow_zero=False,
        ),
        speaker_hold_seconds=check_seconds(
            raw.get("speaker_hold_seconds", DEFAULT_SPEAKER_HOLD_SECONDS),
            "config.speaker_hold_seconds",
            allow_zero=True,
        ),
        max_chat_chars=positive_int(
            raw.get("max_chat_chars", DEFAULT_MAX_CHAT_CHARS),
            "config.max_chat_chars",
        ),
        self_names=self_names,
        require_in_meeting=opt_bool(raw, "require_in_meeting", default=True),
        session_id=_check_opt_str(raw, "session_id"),
        voice=voice,
    )


def _install_stop_signals(
    stack: contextlib.ExitStack, stop_cb: Callable[[], None]
) -> None:
    def _handle(_signum: int, _frame: Any) -> None:
        stop_cb()

    for sig in (signal.SIGINT, signal.SIGTERM):
        prev = signal.getsignal(sig)
        signal.signal(sig, _handle)
        stack.callback(signal.signal, sig, prev)


def run(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `agentkit chat zoom-web`."""
    parser = argparse.ArgumentParser(
        prog="agentkit chat zoom-web",
        description="Connect a visible Chrome Zoom Web meeting tab to T3 Code.",
    )
    parser.add_argument(
        "--config", help=f"JSON config path (default {ENV_ZOOM_WEB_CONFIG})."
    )
    parser.add_argument("--url", help="Zoom Web meeting URL to open in visible Chrome.")
    parser.add_argument("--meeting-key", help="Override the chat thread key.")
    parser.add_argument("--title", help="Override the chat thread title.")
    parser.add_argument("--cdp-url", help="Attach to an existing local Chrome CDP URL.")
    parser.add_argument("--session-id", help="Bind to an existing T3 Code session ID.")
    args = parser.parse_args(argv)
    config_path = args.config or os.environ.get(ENV_ZOOM_WEB_CONFIG, "")
    if not config_path:
        print(
            f"agentkit chat zoom-web: pass --config or set {ENV_ZOOM_WEB_CONFIG}",
            file=sys.stderr,
        )
        return 2
    if importlib.util.find_spec("websockets") is None:
        print("agentkit chat zoom-web requires websockets>=15", file=sys.stderr)
        return 2
    try:
        config = load_config(config_path)
        meeting_url = args.url.strip() if args.url else config.meeting_url
        explicit_key = bool(args.meeting_key or config.meeting_key)
        session_id = args.session_id.strip() if args.session_id else config.session_id
        if args.meeting_key:
            meeting_key = args.meeting_key.strip()
        elif config.meeting_key:
            meeting_key = config.meeting_key
        elif session_id is not None:
            digest = hashlib.sha256(session_id.encode()).hexdigest()[:10]
            meeting_key = f"zoom-session-{digest}"
        else:
            meeting_key = derive_meeting_key(meeting_url)
        meeting_title = args.title.strip() if args.title else config.meeting_title
        cdp_url = validate_cdp_url(args.cdp_url) if args.cdp_url else config.cdp_url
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
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    adapter_holder: list[ZoomWebAdapter] = []

    def _on_stop() -> None:
        if adapter_holder:
            adapter_holder[0].stop()
        else:
            raise KeyboardInterrupt

    with contextlib.ExitStack() as stack:
        _install_stop_signals(stack, _on_stop)
        try:
            with contextlib.suppress(KeyboardInterrupt):
                if session_id is not None:
                    runtime.validate_session(session_id)
                sink: IsolatedAudioSink | None = None
                audio_source: str | None = None
                if config.audio_capture:
                    if cdp_url is None:
                        sink = stack.enter_context(
                            IsolatedAudioSink(
                                config.audio_sink_name or f"agentkit_zoom_{os.getpid()}"
                            )
                        )
                        audio_source = sink.monitor_source
                    elif config.audio_sink_name:
                        audio_source = f"{config.audio_sink_name}.monitor"
                    else:
                        logger.warning(
                            "Attach mode (--cdp-url) without audio_sink_name: audio capture disabled"
                        )
                chrome: VisibleChromeProcess | None = None
                if cdp_url is None:
                    profile = (
                        Path(config.profile_dir)
                        if config.profile_dir
                        else Path(config.data_dir) / "zoom_web_profile"
                    )
                    chrome = stack.enter_context(
                        VisibleChromeProcess(
                            profile_dir=profile,
                            initial_url=meeting_url,
                            chrome_binary=config.chrome_binary,
                            pulse_sink=sink.sink_name if sink is not None else None,
                            display=config.display,
                        )
                    )
                    cdp_url = chrome.cdp_url

                numeric_key = extract_meeting_id_key(meeting_url)
                url_hint = numeric_key.removeprefix("zoom-") if numeric_key else ""
                dom = ZoomWebDom(
                    stack.enter_context(CdpClient(cdp_url, target_url_hint=url_hint))
                )

                def _on_pcm(pcm: bytes) -> None:
                    adapter_holder[0].push_audio_pcm(pcm)

                capture = (
                    PcmAudioCapture(
                        parec_command(
                            audio_source,
                            sample_rate=config.voice.sample_rate,
                            frame_ms=config.voice.frame_ms,
                        ),
                        on_pcm=_on_pcm,
                        frame_bytes=config.voice.frame_bytes,
                    )
                    if audio_source is not None
                    else None
                )
                adapter = ZoomWebAdapter(
                    dom=dom,
                    project=config.project,
                    meeting_key=meeting_key,
                    meeting_title=meeting_title,
                    dynamic_meeting_key=not explicit_key and session_id is None,
                    audio_capture=capture,
                    segmenter_config=config.voice,
                    poll_interval=config.poll_interval,
                    speaker_hold_seconds=config.speaker_hold_seconds,
                    max_chat_chars=config.max_chat_chars,
                    self_names=config.self_names,
                    require_in_meeting=config.require_in_meeting,
                )
                adapter_holder.append(adapter)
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
                        config.project,
                        meeting_key,
                        session_id,
                        title=meeting_title,
                    )
                adapter.bind(t3.router)
                if chrome is not None:
                    managed_chrome = chrome

                    def _watch_chrome() -> None:
                        if managed_chrome.wait() is not None and adapter_holder:
                            logger.info(
                                "Visible Chrome exited; stopping Zoom Web connector"
                            )
                            adapter_holder[0].stop()

                    threading.Thread(
                        target=_watch_chrome, name="zoom-web-chrome-watch", daemon=True
                    ).start()
                print(
                    f"Zoom Web connector ready (cdp={cdp_url}, meeting={meeting_key}, "
                    f"audio={audio_source or 'disabled'}). Sign in and join in Chrome.",
                    file=sys.stderr,
                )
                adapter.run()
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            print(f"agentkit chat zoom-web: {exc}", file=sys.stderr)
            return 2
    return 0
