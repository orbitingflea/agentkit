"""WeCom AI Bot wire parsing, markdown splitting, media decryption, and constants."""

from __future__ import annotations

import base64
import re
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentkit.chat._validate import check_positive_int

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
class InboundMedia:
    """Encrypted or plain media attachment reference from a WeCom callback."""

    kind: str
    url: str
    aeskey: str = ""


@dataclass(frozen=True, slots=True)
class InboundMessage:
    """Normalized inbound message; `create_time` defaults to its arrival."""

    msgid: str
    chatid: str
    chattype: str
    userid: str
    text: str
    create_time: int
    media: tuple[InboundMedia, ...] = ()
    quote_text: str = ""
    msgtype: str = ""


def text_content(payload: object) -> str | None:
    """Return the `content` string of a text or voice payload, or None if it has none."""
    content = payload.get("content") if isinstance(payload, Mapping) else None
    return content if isinstance(content, str) else None


def _extract_quote(quote: object) -> str:
    if not isinstance(quote, Mapping):
        return ""
    msgtype = str(quote.get("msgtype", ""))
    parts: list[str] = []
    if msgtype in ("text", "voice"):
        parts.append(text_content(quote.get(msgtype)) or "")
    elif msgtype == "mixed":
        mixed = quote.get("mixed")
        items = mixed.get("msg_item") if isinstance(mixed, Mapping) else None
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, Mapping):
                    continue
                if item.get("msgtype") == "text":
                    parts.append(text_content(item.get("text")) or "")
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
        texts.append(text_content(body.get("text")) or "")
    elif msgtype == "voice":
        transcript = text_content(body.get("voice"))
        if transcript is not None:
            texts.append(f"[voice] {transcript}")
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
                    texts.append(text_content(entry.get("text")) or "")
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
        else int(time.time())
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
    check_positive_int(max_bytes, "max_bytes")
    chunks: list[str] = []
    while text:
        encoded = text.encode("utf-8")
        if len(encoded) <= max_bytes:
            chunks.append(text)
            break
        cut = len(encoded[:max_bytes].decode("utf-8", errors="ignore"))
        if cut == 0:
            raise ValueError(
                f"max_bytes ({max_bytes}) is smaller than a UTF-8 character"
            )
        skip = 0
        for sep in ("\n\n", "\n", " "):
            idx = text.rfind(sep, 0, cut)
            if idx > 0:
                cut, skip = idx, len(sep)
                break
        chunk = text[:cut].rstrip()
        if chunk:
            chunks.append(chunk)
        text = text[cut + skip :]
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
