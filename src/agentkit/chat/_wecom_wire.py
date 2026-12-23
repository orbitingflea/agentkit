"""WeCom AI Bot wire parsing, markdown splitting, media decryption, and config."""

from __future__ import annotations

import base64
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit.chat._app_config import (
    load_object,
    parse_autotitle,
    parse_t3code,
    reject_unknown_keys,
    require_path,
)
from agentkit.chat._validate import check_seconds, segment

DEFAULT_WS_URL = "wss://openws.work.weixin.qq.com"
DEFAULT_SEND_TIMEOUT = 15.0
DEFAULT_HEARTBEAT_INTERVAL = 30.0
MAX_MARKDOWN_BYTES = 4000
UPLOAD_CHUNK_BYTES = 512 * 1024
MAX_UPLOAD_CHUNKS = 100
MAX_DOWNLOAD_BYTES = 25 * 1024 * 1024

ENV_WECOM_CONFIG = "AGENTKIT_CHAT_WECOM_CONFIG"
ENV_WECOM_BOT_ID = "AGENTKIT_CHAT_WECOM_BOT_ID"
ENV_WECOM_SECRET = "AGENTKIT_CHAT_WECOM_SECRET"
ENV_WECOM_MSG_MCP_URL = "AGENTKIT_CHAT_WECOM_MSG_MCP_URL"
ENV_T3_TOKEN = "AGENTKIT_CHAT_T3_TOKEN"

_SECRET_HINT = (
    f"put credentials in {ENV_WECOM_BOT_ID}, {ENV_WECOM_SECRET}, "
    f"{ENV_WECOM_MSG_MCP_URL}, or {ENV_T3_TOKEN}"
)
_SECRET_KEY_PARTS = ("token", "key", "secret", "password", "bot_id", "mcp_url")
_CONFIG_KEYS = frozenset(
    {
        "data_dir",
        "socket_path",
        "project",
        "allowed_user_ids",
        "send_timeout",
        "heartbeat_interval",
        "ws_url",
        "t3code",
        "autotitle",
        "history_poll",
    }
)
_HISTORY_POLL_KEYS = frozenset(
    {
        "fast_interval",
        "fast_window",
        "slow_interval",
        "slow_window",
        "lookback_days",
        "timeout",
    }
)
DEFAULT_HISTORY_FAST_INTERVAL = 10.0
DEFAULT_HISTORY_FAST_WINDOW = 900.0
DEFAULT_HISTORY_SLOW_INTERVAL = 30.0
DEFAULT_HISTORY_SLOW_WINDOW = 900.0
DEFAULT_HISTORY_LOOKBACK_DAYS = 7
DEFAULT_HISTORY_TIMEOUT = 15.0
_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".bmp"})
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_QUOTE_SNIPPET_CHARS = 120


@dataclass(frozen=True, slots=True)
class WeComHistoryPollConfig:
    """Validated settings for WeCom group history backfill and active-window polling."""

    fast_interval: float = DEFAULT_HISTORY_FAST_INTERVAL
    fast_window: float = DEFAULT_HISTORY_FAST_WINDOW
    slow_interval: float = DEFAULT_HISTORY_SLOW_INTERVAL
    slow_window: float = DEFAULT_HISTORY_SLOW_WINDOW
    lookback_days: int = DEFAULT_HISTORY_LOOKBACK_DAYS
    timeout: float = DEFAULT_HISTORY_TIMEOUT


@dataclass(frozen=True, slots=True)
class WeComConfig:
    """Validated JSON configuration for `agentkit chat wecom`."""

    data_dir: str
    socket_path: str
    project: str
    allowed_user_ids: frozenset[str] | None
    send_timeout: float
    heartbeat_interval: float
    ws_url: str
    t3code: dict[str, Any]
    autotitle: dict[str, Any] | None = None
    history_poll: WeComHistoryPollConfig = WeComHistoryPollConfig()


@dataclass(frozen=True, slots=True)
class InboundMedia:
    """Encrypted or plain media attachment reference from a WeCom callback."""

    kind: str
    url: str
    aeskey: str = ""


@dataclass(frozen=True, slots=True)
class InboundMessage:
    """Normalized inbound message parsed from `aibot_msg_callback`."""

    msgid: str
    chatid: str
    chattype: str
    userid: str
    text: str
    media: tuple[InboundMedia, ...] = ()
    quote_text: str = ""
    create_time: int | None = None
    msgtype: str = ""


def _check_config_keys(data: Mapping[str, Any]) -> None:
    unknown = sorted(set(data) - _CONFIG_KEYS)
    if any(any(part in key.lower() for part in _SECRET_KEY_PARTS) for key in unknown):
        raise ValueError(f"config must not hold secrets; {_SECRET_HINT}")
    reject_unknown_keys(data, _CONFIG_KEYS, "config", secret_hint=_SECRET_HINT)


def _parse_user_ids(value: object) -> frozenset[str] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError("config.allowed_user_ids must be a list of non-empty strings")
    return frozenset(item.strip() for item in value)


def _parse_history_poll(value: object) -> WeComHistoryPollConfig:
    if value is None:
        return WeComHistoryPollConfig()
    if not isinstance(value, Mapping):
        raise TypeError("config.history_poll must be a JSON object")
    unknown = sorted(set(value) - _HISTORY_POLL_KEYS)
    if any(any(part in key.lower() for part in _SECRET_KEY_PARTS) for key in unknown):
        raise ValueError(f"config.history_poll must not hold secrets; {_SECRET_HINT}")
    reject_unknown_keys(
        value, _HISTORY_POLL_KEYS, "config.history_poll", secret_hint=_SECRET_HINT
    )
    days = value.get("lookback_days", DEFAULT_HISTORY_LOOKBACK_DAYS)
    if isinstance(days, bool) or not isinstance(days, int) or not (1 <= days <= 7):
        raise ValueError("config.history_poll.lookback_days must be an integer 1..7")
    return WeComHistoryPollConfig(
        fast_interval=check_seconds(
            value.get("fast_interval", DEFAULT_HISTORY_FAST_INTERVAL),
            "config.history_poll.fast_interval",
            allow_zero=False,
        ),
        fast_window=check_seconds(
            value.get("fast_window", DEFAULT_HISTORY_FAST_WINDOW),
            "config.history_poll.fast_window",
            allow_zero=True,
        ),
        slow_interval=check_seconds(
            value.get("slow_interval", DEFAULT_HISTORY_SLOW_INTERVAL),
            "config.history_poll.slow_interval",
            allow_zero=False,
        ),
        slow_window=check_seconds(
            value.get("slow_window", DEFAULT_HISTORY_SLOW_WINDOW),
            "config.history_poll.slow_window",
            allow_zero=True,
        ),
        lookback_days=days,
        timeout=check_seconds(
            value.get("timeout", DEFAULT_HISTORY_TIMEOUT),
            "config.history_poll.timeout",
            allow_zero=False,
        ),
    )


def load_config(path: str | Path) -> WeComConfig:
    """Load and validate an `agentkit chat wecom` JSON config file."""
    data = load_object(path)
    _check_config_keys(data)
    t3code = parse_t3code(
        data.get("t3code"), attach_only=False, secret_hint=_SECRET_HINT
    )
    project = data.get("project", "wecom")
    segment(project, "config.project")
    ws_url = data.get("ws_url", DEFAULT_WS_URL)
    if not isinstance(ws_url, str) or not ws_url.startswith(("ws://", "wss://")):
        raise ValueError("config.ws_url must be a ws:// or wss:// URL")
    send_timeout = check_seconds(
        data.get("send_timeout", DEFAULT_SEND_TIMEOUT),
        "config.send_timeout",
        allow_zero=False,
    )
    heartbeat_interval = check_seconds(
        data.get("heartbeat_interval", DEFAULT_HEARTBEAT_INTERVAL),
        "config.heartbeat_interval",
        allow_zero=False,
    )
    autotitle = parse_autotitle(
        data.get("autotitle"),
        allow_title_hold=False,
        secret_hint=_SECRET_HINT,
    )
    history_poll = _parse_history_poll(data.get("history_poll"))
    return WeComConfig(
        data_dir=require_path(data, "data_dir"),
        socket_path=require_path(data, "socket_path"),
        project=project,
        allowed_user_ids=_parse_user_ids(data.get("allowed_user_ids")),
        send_timeout=send_timeout,
        heartbeat_interval=heartbeat_interval,
        ws_url=ws_url,
        t3code=t3code,
        autotitle=autotitle,
        history_poll=history_poll,
    )


def _extract_quote(quote: object) -> str:
    if not isinstance(quote, Mapping):
        return ""
    msgtype = str(quote.get("msgtype", ""))
    parts: list[str] = []
    if msgtype == "text":
        text = quote.get("text")
        if isinstance(text, Mapping) and isinstance(text.get("content"), str):
            parts.append(text["content"])
    elif msgtype == "voice":
        voice = quote.get("voice")
        if isinstance(voice, Mapping) and isinstance(voice.get("content"), str):
            parts.append(voice["content"])
    elif msgtype == "mixed":
        mixed = quote.get("mixed")
        items = mixed.get("msg_item") if isinstance(mixed, Mapping) else None
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, Mapping):
                    continue
                if item.get("msgtype") == "text":
                    t = item.get("text")
                    if isinstance(t, Mapping) and isinstance(t.get("content"), str):
                        parts.append(t["content"])
                elif item.get("msgtype") == "image":
                    parts.append("[image]")
    elif msgtype in ("image", "file", "video"):
        parts.append(f"[{msgtype}]")
    flat = " ".join(" ".join(parts).split())
    if len(flat) <= _QUOTE_SNIPPET_CHARS:
        return flat
    return flat[: _QUOTE_SNIPPET_CHARS - 3].rstrip() + "..."


def _extract_media(kind: str, payload: object) -> InboundMedia | None:
    if not isinstance(payload, Mapping):
        return None
    url = payload.get("url")
    if not isinstance(url, str) or not url:
        return None
    aeskey = payload.get("aeskey")
    return InboundMedia(
        kind=kind, url=url, aeskey=aeskey if isinstance(aeskey, str) else ""
    )


def parse_callback_message(body: Mapping[str, Any]) -> InboundMessage | None:
    """Parse an `aibot_msg_callback` body into a normalized `InboundMessage`."""
    msgid = body.get("msgid")
    chattype = body.get("chattype")
    sender = body.get("from")
    userid = sender.get("userid") if isinstance(sender, Mapping) else None
    if (
        not isinstance(msgid, str)
        or not msgid
        or not isinstance(userid, str)
        or not userid
    ):
        return None
    if chattype == "group":
        chatid = body.get("chatid")
        if not isinstance(chatid, str) or not chatid:
            return None
    elif chattype == "single":
        chatid = userid
    else:
        return None

    msgtype = str(body.get("msgtype", ""))
    texts: list[str] = []
    media: list[InboundMedia] = []

    if msgtype == "text":
        t = body.get("text")
        if isinstance(t, Mapping) and isinstance(t.get("content"), str):
            texts.append(t["content"])
    elif msgtype == "voice":
        v = body.get("voice")
        if isinstance(v, Mapping) and isinstance(v.get("content"), str):
            texts.append(f"[voice] {v['content']}")
    elif msgtype in ("image", "file", "video"):
        if item := _extract_media(msgtype, body.get(msgtype)):
            media.append(item)
    elif msgtype == "mixed":
        mixed = body.get("mixed")
        items = mixed.get("msg_item") if isinstance(mixed, Mapping) else None
        if isinstance(items, list):
            for entry in items:
                if not isinstance(entry, Mapping):
                    continue
                kind = entry.get("msgtype")
                if kind == "text":
                    t = entry.get("text")
                    if isinstance(t, Mapping) and isinstance(t.get("content"), str):
                        texts.append(t["content"])
                elif kind == "image" and (
                    item := _extract_media("image", entry.get("image"))
                ):
                    media.append(item)
    else:
        texts.append(f"[unsupported message type: {msgtype}]")

    quote_text = _extract_quote(body.get("quote"))
    combined = "\n".join(part for part in texts if part)
    if not combined and not media and not quote_text:
        return None
    raw_create_time = body.get("create_time")
    create_time = (
        raw_create_time
        if isinstance(raw_create_time, int) and not isinstance(raw_create_time, bool)
        else None
    )
    return InboundMessage(
        msgid=msgid,
        chatid=chatid,
        chattype=chattype,
        userid=userid,
        text=combined,
        media=tuple(media),
        quote_text=quote_text,
        create_time=create_time,
        msgtype=msgtype,
    )


def format_inbound_text(
    msg: InboundMessage, saved_media: Sequence[tuple[str, str]] = ()
) -> str:
    """Format a normalized WeCom message with speaker tag, quote, and media paths."""
    clean_user = _SAFE_NAME_RE.sub("_", msg.userid).strip("_") or "user"
    lines: list[str] = []
    header = f"[{clean_user}]"
    if msg.quote_text:
        lines.append(f'{header} [replying to: "{msg.quote_text}"]')
        if msg.text:
            lines.append(msg.text)
    elif msg.text:
        lines.append(f"{header} {msg.text}")
    else:
        lines.append(header)
    for kind, detail in saved_media:
        lines.append(f"[{kind}] {detail}")
    return "\n".join(lines)


def split_markdown(text: str, max_bytes: int = MAX_MARKDOWN_BYTES) -> list[str]:
    """Split `text` into chunks each fitting within `max_bytes` UTF-8 bytes."""
    if not text:
        return []
    if len(text.encode("utf-8")) <= max_bytes:
        return [text]
    chunks: list[str] = []
    remaining = text
    while remaining:
        if len(remaining.encode("utf-8")) <= max_bytes:
            chunks.append(remaining)
            break
        encoded = remaining.encode("utf-8")
        cut = len(encoded[:max_bytes].decode("utf-8", errors="ignore"))
        if cut <= 0:
            cut = 1
        window = remaining[:cut]
        split_at = -1
        skip = 0
        for sep in ("\n\n", "\n", " "):
            idx = window.rfind(sep)
            if idx > 0:
                split_at = idx
                skip = len(sep)
                break
        if split_at <= 0:
            split_at = cut
            skip = 0
        chunk = remaining[:split_at].rstrip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_at + skip :]
    return chunks


def classify_media_type(filename: str) -> str:
    """Return WeCom outbound media type (`image` or `file`) for `filename`."""
    return "image" if Path(filename).suffix.lower() in _IMAGE_SUFFIXES else "file"


def sanitize_filename(name: str, fallback: str = "attachment") -> str:
    """Return a filesystem-safe single path component, preserving safe extensions."""
    base = Path(name).name if name else ""
    if not base:
        return fallback
    p = Path(base)
    stem = _SAFE_NAME_RE.sub("_", p.stem).strip("._")
    suffix = _SAFE_NAME_RE.sub("", p.suffix)
    if suffix and not suffix.startswith("."):
        suffix = ""
    if not stem and not suffix:
        return fallback
    default_stem = Path(fallback).stem if fallback else ""
    safe_stem = (stem or default_stem or "file")[:100]
    return f"{safe_stem}{suffix[:20]}"


def decrypt_wecom_media(encrypted: bytes, aeskey: str) -> bytes:
    """Decrypt WeCom AES-256-CBC media with 32-byte PKCS#7 padding via `openssl`."""
    if not encrypted:
        raise ValueError("encrypted media is empty")
    padded_b64 = aeskey.strip()
    if rem := len(padded_b64) % 4:
        padded_b64 += "=" * (4 - rem)
    key = base64.b64decode(padded_b64)
    if len(key) != 32:
        raise ValueError(f"expected 32-byte AES key, got {len(key)} bytes")
    iv = key[:16]
    try:
        proc = subprocess.run(
            [
                "openssl",
                "enc",
                "-d",
                "-aes-256-cbc",
                "-nopad",
                "-K",
                key.hex(),
                "-iv",
                iv.hex(),
            ],
            input=encrypted,
            capture_output=True,
            check=False,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        raise ValueError("openssl media decryption timed out") from None
    except FileNotFoundError:
        raise ValueError("openssl executable not found on PATH") from None
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"openssl AES-256-CBC decrypt failed: {err}")
    decrypted = proc.stdout
    if not decrypted:
        raise ValueError("decrypted media is empty")
    pad_len = decrypted[-1]
    if pad_len < 1 or pad_len > 32 or pad_len > len(decrypted):
        raise ValueError(f"invalid PKCS#7 padding length: {pad_len}")
    if any(b != pad_len for b in decrypted[-pad_len:]):
        raise ValueError("invalid PKCS#7 padding bytes")
    return decrypted[:-pad_len]
