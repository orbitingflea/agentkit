"""CLI entry point and config loader for `agentkit chat meeting`."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import secrets
import sys
import threading
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit.chat._app import install_signals, open_t3_stack, start_autotitle
from agentkit.chat._app_config import (
    load_object,
    parse_autotitle,
    parse_t3code,
    reject_unknown_keys,
    require_path,
)
from agentkit.chat._ipc import IPCError, send_command
from agentkit.chat._meeting_attendee import (
    DEFAULT_MAX_CHAT_CHARS,
    ENV_ATTENDEE_API_KEY,
    ENV_MEETING_CONFIG,
    ENV_MEETING_SECRET,
    ENV_MEETING_SOCKET,
    ENV_T3_TOKEN,
    AttendeeClient,
    ListenAddress,
)
from agentkit.chat._meeting_server import MeetingReceiverServer, append_query_token
from agentkit.chat._prompts import meeting_reply_hint, meeting_system_prompt
from agentkit.chat._t3_client import validate_http_url
from agentkit.chat._validate import check_seconds, positive_int, segment
from agentkit.chat._voice_segmenter import TurnEndpointFn, VoiceSegmenterConfig
from agentkit.chat.meeting import MeetingAdapter
from agentkit.chat.t3code import ENV_T3_THREAD_ID, T3Runtime

__all__ = ["MeetingConfig", "cli_entrypoint", "load_config"]

logger = logging.getLogger("agentkit.chat.meeting")

_TOP_KEYS = frozenset(
    {
        "data_dir",
        "socket_path",
        "control_socket_path",
        "project",
        "bot_name",
        "attendee_url",
        "webhook_url",
        "websocket_url",
        "webhook_listen",
        "websocket_listen",
        "zoom_oauth_connection_user_id",
        "use_t3_turn_endpoint",
        "max_message_chars",
        "voice",
        "t3code",
        "autotitle",
    }
)
_LISTEN_KEYS = frozenset({"host", "port"})
_VOICE_INT_KEYS = frozenset({"sample_rate", "frame_ms"})
_VOICE_NONNEG_KEYS = frozenset({"pre_roll_s", "early_chunk_s"})
_VOICE_POS_KEYS = frozenset(
    {
        "speech_rms_start",
        "speech_rms_continue",
        "min_speech_s",
        "pause_check_s",
        "silence_commit_s",
        "max_utterance_s",
        "endpoint_window_s",
    }
)
_VOICE_KEYS = _VOICE_INT_KEYS | _VOICE_NONNEG_KEYS | _VOICE_POS_KEYS


@dataclass(frozen=True, slots=True)
class MeetingConfig:
    """Validated JSON configuration for `agentkit chat meeting`."""

    data_dir: str
    socket_path: str
    control_socket_path: str
    project: str
    bot_name: str
    attendee_url: str
    webhook_url: str
    websocket_url: str
    webhook_listen: ListenAddress
    websocket_listen: ListenAddress
    zoom_oauth_connection_user_id: str | None
    use_t3_turn_endpoint: bool
    max_message_chars: int
    voice: VoiceSegmenterConfig
    t3code: dict[str, Any]
    autotitle: dict[str, Any] | None


def _validate_ws_url(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a non-empty ws(s):// URL")
    cleaned = value.strip()
    parts = urllib.parse.urlsplit(cleaned)
    if parts.scheme not in ("ws", "wss") or not parts.hostname or parts.fragment:
        raise ValueError(f"{where} must be a ws(s):// URL: {value!r}")
    return cleaned


def _parse_listen(
    value: object, *, default_host: str, default_port: int, where: str
) -> ListenAddress:
    if value is None:
        return ListenAddress(default_host, default_port)
    if not isinstance(value, dict):
        raise TypeError(f"{where} must be an object")
    reject_unknown_keys(value, _LISTEN_KEYS, where)
    host = value.get("host", default_host)
    if not isinstance(host, str) or not host.strip():
        raise ValueError(f"{where}.host must be a non-empty string")
    port = value.get("port", default_port)
    if isinstance(port, bool) or not isinstance(port, int) or not (0 <= port <= 65535):
        raise ValueError(f"{where}.port must be an integer between 0 and 65535")
    return ListenAddress(host.strip(), port)


def _parse_voice(value: object, where: str) -> VoiceSegmenterConfig:
    if value is None:
        return VoiceSegmenterConfig()
    if not isinstance(value, dict):
        raise TypeError(f"{where} must be an object")
    reject_unknown_keys(value, _VOICE_KEYS, where)
    kwargs: dict[str, Any] = {}
    for key, raw in value.items():
        if key in _VOICE_INT_KEYS:
            kwargs[key] = positive_int(raw, f"{where}.{key}")
        elif key in _VOICE_NONNEG_KEYS:
            kwargs[key] = float(check_seconds(raw, f"{where}.{key}", allow_zero=True))
        else:
            kwargs[key] = float(check_seconds(raw, f"{where}.{key}", allow_zero=False))
    return VoiceSegmenterConfig(**kwargs)


def _reject_secret_keys(data: Mapping[str, Any], where: str) -> None:
    for key in data:
        low = key.lower()
        if any(word in low for word in ("token", "secret", "api_key", "password")):
            raise ValueError(
                f"{where} must not hold secrets ({key!r}); supply credentials via environment variables"
            )


def load_config(path: str | Path) -> MeetingConfig:
    """Load and validate a `MeetingConfig` JSON file."""
    data = load_object(path)
    _reject_secret_keys(data, "config")
    reject_unknown_keys(data, _TOP_KEYS, "config")
    data_dir = require_path(data, "data_dir")
    socket_path = require_path(data, "socket_path")
    control_raw = data.get("control_socket_path")
    if control_raw is None:
        control_socket_path = str(Path(data_dir) / "meeting.sock")
    else:
        control_socket_path = require_path(data, "control_socket_path")
    project = data.get("project", "meeting")
    if not isinstance(project, str):
        raise TypeError("config.project must be a string")
    segment(project, "config.project")
    bot_name = data.get("bot_name", "MeetBot")
    if not isinstance(bot_name, str) or not bot_name.strip():
        raise ValueError("config.bot_name must be a non-empty string")
    attendee_url, _ = validate_http_url(
        data.get("attendee_url", ""), "config.attendee_url"
    )
    webhook_raw = data.get("webhook_url", "")
    if not isinstance(webhook_raw, str) or not webhook_raw.strip():
        raise ValueError("config.webhook_url must be a non-empty http(s) URL")
    webhook_parts = urllib.parse.urlsplit(webhook_raw.strip())
    if (
        webhook_parts.scheme not in ("http", "https")
        or not webhook_parts.hostname
        or webhook_parts.fragment
    ):
        raise ValueError(f"config.webhook_url must be an http(s) URL: {webhook_raw!r}")
    webhook_url = webhook_raw.strip()
    websocket_url = _validate_ws_url(
        data.get("websocket_url", ""), "config.websocket_url"
    )
    webhook_listen = _parse_listen(
        data.get("webhook_listen"),
        default_host="127.0.0.1",
        default_port=8790,
        where="config.webhook_listen",
    )
    websocket_listen = _parse_listen(
        data.get("websocket_listen"),
        default_host="127.0.0.1",
        default_port=8789,
        where="config.websocket_listen",
    )
    zoom_user = data.get("zoom_oauth_connection_user_id")
    if zoom_user is not None:
        if not isinstance(zoom_user, str) or not zoom_user.strip():
            raise ValueError(
                "config.zoom_oauth_connection_user_id must be a non-empty string or null"
            )
        zoom_user = zoom_user.strip()
    use_endpoint = data.get("use_t3_turn_endpoint", False)
    if not isinstance(use_endpoint, bool):
        raise TypeError("config.use_t3_turn_endpoint must be a boolean")
    max_chars = positive_int(
        data.get("max_message_chars", DEFAULT_MAX_CHAT_CHARS),
        "config.max_message_chars",
    )
    voice = _parse_voice(data.get("voice"), "config.voice")
    t3code = parse_t3code(
        data.get("t3code"),
        secret_hint=f"set {ENV_T3_TOKEN} instead",
    )
    autotitle = parse_autotitle(
        data.get("autotitle"),
        allow_title_hold=False,
    )
    return MeetingConfig(
        data_dir=data_dir,
        socket_path=socket_path,
        control_socket_path=control_socket_path,
        project=project,
        bot_name=bot_name.strip(),
        attendee_url=attendee_url,
        webhook_url=webhook_url,
        websocket_url=websocket_url,
        webhook_listen=webhook_listen,
        websocket_listen=websocket_listen,
        zoom_oauth_connection_user_id=zoom_user,
        use_t3_turn_endpoint=use_endpoint,
        max_message_chars=max_chars,
        voice=voice,
        t3code=t3code,
        autotitle=autotitle,
    )


def _xdg_dir(env_var: str, fallback_rel: tuple[str, ...]) -> Path:
    raw = os.environ.get(env_var, "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home().joinpath(*fallback_rel)


def _default_config_path() -> Path:
    return (
        _xdg_dir("XDG_CONFIG_HOME", (".config",))
        / "agentkit-chat-meeting"
        / "config.json"
    )


def _default_socket_path() -> Path:
    return (
        _xdg_dir("XDG_DATA_HOME", (".local", "share"))
        / "agentkit-chat-meeting"
        / "meeting.sock"
    )


def _resolve_control_socket(explicit: str | None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    env_sock = os.environ.get(ENV_MEETING_SOCKET, "").strip()
    if env_sock:
        return env_sock
    cfg_env = os.environ.get(ENV_MEETING_CONFIG, "").strip()
    if cfg_env:
        return load_config(cfg_env).control_socket_path
    default_cfg = _default_config_path()
    if default_cfg.is_file():
        return load_config(default_cfg).control_socket_path
    default_sock = _default_socket_path()
    if default_sock.exists():
        return str(default_sock)
    raise ValueError(
        f"pass --socket, set {ENV_MEETING_SOCKET}, or configure {default_cfg}"
    )


def _run_join(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="agentkit chat meeting join",
        description="Invite the sandbox's meeting bot into a Zoom or Google Meet URL.",
    )
    parser.add_argument("meeting_url", help="Zoom or Google Meet URL to join.")
    parser.add_argument(
        "--socket",
        help=(
            f"Path to the meeting control Unix socket (defaults to {ENV_MEETING_SOCKET}, "
            f"{ENV_MEETING_CONFIG}, or ~/.config/agentkit-chat-meeting/config.json)."
        ),
    )
    parser.add_argument("--title", help="Optional thread title for the meeting.")
    parser.add_argument("--bot-name", help="Optional display name for the meeting bot.")
    parser.add_argument(
        "--new-thread",
        action="store_true",
        help="Start a fresh T3 thread instead of binding the current T3CODE_THREAD_ID.",
    )
    args = parser.parse_args(argv)
    try:
        socket_path = _resolve_control_socket(args.socket)
    except (OSError, TypeError, ValueError) as exc:
        print(f"agentkit chat meeting join: {exc}", file=sys.stderr)
        return 2
    session_id = "" if args.new_thread else os.environ.get(ENV_T3_THREAD_ID, "")
    payload: dict[str, Any] = {
        "meeting_url": args.meeting_url,
        "new_thread": bool(args.new_thread),
    }
    if args.title is not None:
        payload["title"] = args.title
    if args.bot_name is not None:
        payload["bot_name"] = args.bot_name
    try:
        result = send_command(socket_path, session_id, "join", payload)
    except (IPCError, OSError, ValueError) as exc:
        print(f"agentkit chat meeting join: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


def cli_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Run `agentkit chat meeting` daemon or `agentkit chat meeting join <url>`."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "join":
        return _run_join(args_list[1:])

    parser = argparse.ArgumentParser(
        prog="agentkit chat meeting",
        description="Run the Attendee-backed Zoom and Google Meet bridge to T3 Code. "
        "Use `agentkit chat meeting join <url>` to invite the bot into a meeting.",
    )
    parser.add_argument(
        "--config",
        help=(
            f"Path to the meeting bridge JSON config (defaults to {ENV_MEETING_CONFIG} "
            "or ~/.config/agentkit-chat-meeting/config.json)."
        ),
    )
    args = parser.parse_args(args_list)
    config_path = args.config or os.environ.get(ENV_MEETING_CONFIG, "")
    if not config_path:
        default_cfg = _default_config_path()
        if default_cfg.is_file():
            config_path = str(default_cfg)
    if not config_path:
        print(
            f"agentkit chat meeting: pass --config, set {ENV_MEETING_CONFIG}, "
            f"or create {_default_config_path()}",
            file=sys.stderr,
        )
        return 2
    api_key = os.environ.get(ENV_ATTENDEE_API_KEY, "").strip()
    if not api_key:
        print(
            f"agentkit chat meeting: {ENV_ATTENDEE_API_KEY} must be set",
            file=sys.stderr,
        )
        return 2

    try:
        cfg = load_config(config_path)
    except (OSError, TypeError, ValueError) as exc:
        print(f"agentkit chat meeting: {exc}", file=sys.stderr)
        return 2

    secret = os.environ.get(ENV_MEETING_SECRET, "").strip() or secrets.token_urlsafe(32)
    t3_token = os.environ.get(ENV_T3_TOKEN, "")

    sys_prompt = meeting_system_prompt(cfg.socket_path)
    reply_hint = meeting_reply_hint(cfg.socket_path)
    runtime = T3Runtime(
        **cfg.t3code,
        token=t3_token,
        system_prompt=sys_prompt,
        reply_hint=reply_hint,
    )
    turn_endpoint_fn: TurnEndpointFn | None = None
    if cfg.use_t3_turn_endpoint:
        try:
            runtime.client.prepare_voice_turn_endpoint()
            turn_endpoint_fn = runtime.client.detect_voice_turn_endpoint
        except Exception:
            logger.warning(
                "T3 voice turn-endpoint unavailable; falling back to silence threshold",
                exc_info=True,
            )

    client = AttendeeClient(base_url=cfg.attendee_url, api_key=api_key)
    adapter = MeetingAdapter(
        client=client,
        webhook_url=append_query_token(cfg.webhook_url, secret),
        websocket_url=append_query_token(cfg.websocket_url, secret),
        project=cfg.project,
        bot_name=cfg.bot_name,
        zoom_oauth_connection_user_id=cfg.zoom_oauth_connection_user_id,
        max_message_chars=cfg.max_message_chars,
        voice_config=cfg.voice,
        turn_endpoint_fn=turn_endpoint_fn,
    )

    stop = threading.Event()
    with contextlib.ExitStack() as stack:
        install_signals(stack, stop)
        t3_stack = stack.enter_context(
            open_t3_stack(
                data_dir=cfg.data_dir,
                adapter=adapter,
                runtime=runtime,
                socket_path=cfg.socket_path,
                system_prompt=sys_prompt,
                validate_bind_session=runtime.validate_session,
            )
        )
        adapter.bind(t3_stack.router, validate_session=runtime.validate_session)
        if cfg.autotitle is not None:
            start_autotitle(stack, t3_stack.core, cfg.data_dir, cfg.autotitle)
        stack.enter_context(
            MeetingReceiverServer(
                secret_token=secret,
                webhook_listen=cfg.webhook_listen,
                websocket_listen=cfg.websocket_listen,
                control_socket_path=cfg.control_socket_path,
                on_webhook=adapter.handle_webhook,
                on_audio_frame=adapter.handle_audio_frame,
                on_tick=adapter.tick,
                on_control=adapter.handle_control_command,
            )
        )
        try:
            while not stop.wait(0.5):
                pass
        finally:
            adapter.flush_all()
    return 0
