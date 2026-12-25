"""WeCom Message MCP Streamable HTTP read client and media/voice conversion."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import http.client
import json
import logging
import os
import subprocess
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from http.client import HTTPMessage
from pathlib import Path
from typing import IO, Any

from agentkit.chat._wecom_wire import MAX_DOWNLOAD_BYTES, sanitize_filename

logger = logging.getLogger("agentkit.chat.wecom")

_BEIJING_TZ = timezone(timedelta(hours=8))
_TIME_FMT = "%Y-%m-%d %H:%M:%S"
_MAX_PAGES = 20
_FFMPEG_TIMEOUT = 20.0


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_RejectRedirects)


@dataclass(frozen=True, slots=True)
class HistoryMessage:
    """Normalized human message returned by WeCom Message MCP `chat_messages_list`."""

    send_time: str
    ts: int
    userid: str
    user_name: str
    msg_type: str
    text: str = ""
    media_ids: tuple[str, ...] = ()
    occurrence: int = 0

    def fingerprint(self) -> str:
        """Return a stable content hash for deduplicating overlapping history queries."""
        media_part = f"media:{len(self.media_ids)}" if self.media_ids else ""
        raw = f"{self.send_time}\0{self.userid}\0{self.msg_type}\0{self.text}\0{media_part}"
        base = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        return base if self.occurrence == 0 else f"{base}#{self.occurrence}"


def _fmt_beijing(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=_BEIJING_TZ).strftime(_TIME_FMT)


def _parse_beijing(raw: str) -> int:
    dt = datetime.strptime(raw.strip(), _TIME_FMT).replace(tzinfo=_BEIJING_TZ)
    return int(dt.timestamp())


def format_history_text(
    msg: HistoryMessage, saved_media: Sequence[tuple[str, str]] = ()
) -> str:
    """Format a backfilled or polled WeCom history message with speaker display name."""
    raw_speaker = msg.user_name or msg.userid or "user"
    speaker = " ".join(
        raw_speaker.replace("[", "").replace("]", "").replace("\r", " ").split()
    )
    if not speaker:
        speaker = "user"
    lines: list[str] = [f"[{speaker}] {msg.text}" if msg.text else f"[{speaker}]"]
    if saved_media:
        lines.extend(f"[{kind}] {detail}" for kind, detail in saved_media)
    elif msg.msg_type not in ("text", "mixed") and not msg.text:
        lines.append(f"[{msg.msg_type}]")
    return "\n".join(lines)


def _is_matching_rpc_response(parsed: object, expected_id: int) -> bool:
    if not isinstance(parsed, dict):
        return False
    msg_id = parsed.get("id")
    return (
        not isinstance(msg_id, bool)
        and msg_id == expected_id
        and "method" not in parsed
        and ("result" in parsed or "error" in parsed)
    )


def _read_rpc_response(
    resp: http.client.HTTPResponse, *, expected_id: int, max_bytes: int
) -> dict[str, Any]:
    content_type = resp.headers.get_content_type()
    if content_type == "text/event-stream":
        read_bytes = 0
        data_lines: list[str] = []
        while True:
            raw_line = resp.readline(max_bytes - read_bytes + 1)
            if not raw_line:
                break
            read_bytes += len(raw_line)
            if read_bytes > max_bytes:
                raise ValueError("WeCom Message MCP event stream exceeded size limit")
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                payload = "\n".join(data_lines).strip()
                data_lines.clear()
                if not payload:
                    continue
                parsed = json.loads(payload)
                if _is_matching_rpc_response(parsed, expected_id):
                    return parsed
            elif line.startswith("data:"):
                data_lines.append(line[6:] if line.startswith("data: ") else line[5:])
        payload = "\n".join(data_lines).strip()
        if payload:
            parsed = json.loads(payload)
            if _is_matching_rpc_response(parsed, expected_id):
                return parsed
        raise RuntimeError(
            "WeCom Message MCP event stream ended without a matching response"
        )
    raw_bytes = resp.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise ValueError("WeCom Message MCP response exceeded size limit")
    parsed = json.loads(raw_bytes.decode("utf-8", errors="replace").strip())
    if not isinstance(parsed, dict):
        raise TypeError("WeCom Message MCP returned a non-object JSON-RPC payload")
    if not _is_matching_rpc_response(parsed, expected_id):
        raise RuntimeError("WeCom Message MCP returned unexpected JSON-RPC message")
    return parsed


def _parse_history_item(raw: Any) -> HistoryMessage | None:
    if not isinstance(raw, dict):
        return None
    send_time = raw.get("send_time")
    userid = raw.get("userid")
    if not isinstance(send_time, str) or not isinstance(userid, str) or not userid:
        return None
    try:
        ts = _parse_beijing(send_time)
    except ValueError:
        return None
    user_name = raw.get("user_name")
    msg_type = str(raw.get("msg_type") or raw.get("msgtype") or "")
    text = ""
    media_ids: list[str] = []
    if msg_type == "text":
        t = raw.get("text")
        if isinstance(t, dict) and isinstance(t.get("content"), str):
            text = t["content"]
    elif msg_type in ("voice", "image", "file", "video"):
        payload = raw.get(msg_type)
        if isinstance(payload, dict):
            mid = payload.get("media_id")
            if isinstance(mid, str) and mid:
                media_ids.append(mid)
            if msg_type == "voice":
                transcript = payload.get("content")
                if isinstance(transcript, str) and transcript.strip():
                    text = transcript.strip()
    elif msg_type == "mixed":
        mixed = raw.get("mixed")
        items = mixed.get("msg_item") if isinstance(mixed, dict) else None
        if isinstance(items, list):
            parts: list[str] = []
            for entry in items:
                if not isinstance(entry, dict):
                    continue
                et = entry.get("msg_type") or entry.get("msgtype")
                if et == "text":
                    t = entry.get("text")
                    if isinstance(t, dict) and isinstance(t.get("content"), str):
                        parts.append(t["content"])
                elif et == "image":
                    img = entry.get("image")
                    mid = img.get("media_id") if isinstance(img, dict) else None
                    if isinstance(mid, str) and mid:
                        media_ids.append(mid)
            text = "\n".join(p for p in parts if p)
    return HistoryMessage(
        send_time=send_time,
        ts=ts,
        userid=userid,
        user_name=user_name if isinstance(user_name, str) else "",
        msg_type=msg_type,
        text=text,
        media_ids=tuple(media_ids),
    )


class HistoryPageLimitError(RuntimeError):
    """Raised when `chat_messages_list` exceeds the per-query page cap."""


class _SessionExpiredError(RuntimeError):
    """Raised when the MCP server rejects an expired session ID with HTTP 404."""


class WeComMsgMcpClient:
    """Minimal Streamable HTTP JSON-RPC client for WeCom Message MCP read tools."""

    def __init__(self, url: str, *, timeout: float = 15.0) -> None:
        if urllib.parse.urlparse(url).scheme.lower() not in ("http", "https"):
            raise ValueError("WeCom Message MCP URL must use http or https")
        self._url = url
        self._timeout = timeout
        self._lock = threading.Lock()
        self._session_id: str | None = None
        self._initialized = False
        self._req_id = 0

    def _send_rpc(
        self,
        body: dict[str, Any],
        *,
        session_id: str | None,
        expected_id: int | None = None,
        max_bytes: int = MAX_DOWNLOAD_BYTES * 2 + 1,
    ) -> tuple[dict[str, Any], str | None]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if session_id:
            headers["Mcp-Session-Id"] = session_id
        req = urllib.request.Request(
            self._url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with _NO_REDIRECT_OPENER.open(req, timeout=self._timeout) as resp:
                new_sid = resp.headers.get("Mcp-Session-Id") or session_id
                if expected_id is None:
                    resp.read(max_bytes)
                    return {}, new_sid
                parsed = _read_rpc_response(
                    resp, expected_id=expected_id, max_bytes=max_bytes
                )
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and session_id:
                raise _SessionExpiredError(
                    "WeCom Message MCP session expired"
                ) from None
            raise RuntimeError(f"WeCom Message MCP HTTP {exc.code}") from None
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            raise RuntimeError(
                f"WeCom Message MCP transport error: {type(exc).__name__}"
            ) from None
        return parsed, new_sid

    def _post(
        self, method: str, params: dict[str, Any], *, session_id: str | None
    ) -> tuple[dict[str, Any], str | None]:
        self._req_id += 1
        req_id = self._req_id
        parsed, new_sid = self._send_rpc(
            {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params},
            session_id=session_id,
            expected_id=req_id,
        )
        if "error" in parsed:
            err = parsed["error"]
            code = err.get("code") if isinstance(err, dict) else None
            raise RuntimeError(f"WeCom Message MCP error (code={code})")
        return parsed, new_sid

    def _initialize_locked(self) -> None:
        _, sid = self._post(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "agentkit-chat-wecom", "version": "1.0"},
            },
            session_id=None,
        )
        self._send_rpc(
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
            session_id=sid,
            max_bytes=4096,
        )
        self._session_id = sid
        self._initialized = True

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            parsed: dict[str, Any] = {}
            for attempt in range(2):
                if not self._initialized:
                    self._initialize_locked()
                try:
                    parsed, sid = self._post(
                        "tools/call",
                        {"name": name, "arguments": arguments},
                        session_id=self._session_id,
                    )
                    self._session_id = sid
                    break
                except _SessionExpiredError:
                    self._session_id = None
                    self._initialized = False
                    if attempt == 1:
                        raise
        result = parsed.get("result")
        if not isinstance(result, dict):
            raise TypeError(f"WeCom Message MCP {name} returned no result")
        if result.get("isError"):
            raise RuntimeError(f"WeCom Message MCP {name} returned an error")
        blocks = result.get("content")
        if not isinstance(blocks, list) or not blocks:
            return {}
        text = blocks[0].get("text") if isinstance(blocks[0], dict) else ""
        if not isinstance(text, str) or not text.strip():
            return {}
        body = json.loads(text)
        if not isinstance(body, dict):
            raise TypeError(f"WeCom Message MCP {name} content is not an object")
        errcode = body.get("errcode", 0)
        if errcode != 0:
            raise RuntimeError(f"WeCom Message MCP {name} failed (errcode={errcode})")
        return body

    def list_messages(
        self, chat_id: str, begin_ts: int, end_ts: int
    ) -> list[HistoryMessage]:
        """Fetch chronological group messages between `begin_ts` and `end_ts`."""
        if end_ts < begin_ts:
            raise ValueError("end_ts must be >= begin_ts")
        begin_str = _fmt_beijing(begin_ts)
        end_str = _fmt_beijing(max(end_ts, begin_ts + 1))
        collected: list[HistoryMessage] = []
        cursor = ""
        for _ in range(_MAX_PAGES):
            args: dict[str, Any] = {
                "chat_id": chat_id,
                "begin_time": begin_str,
                "end_time": end_str,
            }
            if cursor:
                args["cursor"] = cursor
            body = self._call_tool("chat_messages_list", args)
            raw_msgs = body.get("messages")
            if isinstance(raw_msgs, list):
                for item in raw_msgs:
                    parsed = _parse_history_item(item)
                    if parsed is not None and begin_ts <= parsed.ts <= end_ts:
                        collected.append(parsed)
            if not body.get("has_more"):
                break
            next_cursor = body.get("next_cursor")
            if not isinstance(next_cursor, str) or not next_cursor:
                raise RuntimeError(
                    "WeCom Message MCP chat_messages_list reported has_more without a valid next_cursor"
                )
            cursor = next_cursor
        else:
            raise HistoryPageLimitError(
                f"WeCom Message MCP chat_messages_list exceeded {_MAX_PAGES} pages"
            )
        collected.sort(key=lambda msg: msg.ts)
        counts: dict[str, int] = {}
        numbered: list[HistoryMessage] = []
        for msg in collected:
            base_fp = msg.fingerprint()
            occ = counts.get(base_fp, 0)
            counts[base_fp] = occ + 1
            numbered.append(replace(msg, occurrence=occ) if occ else msg)
        return numbered

    def download_file(self, media_id: str) -> tuple[str, bytes]:
        """Fetch and base64-decode a media attachment by `media_id`."""
        body = self._call_tool("message_files_get", {"media_id": media_id})
        item = body.get("media_item")
        file_path = item.get("file_path") if isinstance(item, dict) else None
        if not isinstance(item, dict) or not isinstance(file_path, dict):
            raise TypeError("message_files_get returned no file_path")
        encoded = file_path.get("content")
        if not isinstance(encoded, str) or not encoded:
            raise RuntimeError("message_files_get returned empty content")
        raw = base64.b64decode("".join(encoded.split()), validate=True)
        if len(raw) > MAX_DOWNLOAD_BYTES:
            raise ValueError(f"media exceeds {MAX_DOWNLOAD_BYTES} bytes")
        name = file_path.get("file_name") or item.get("file_name") or ""
        return (name if isinstance(name, str) else ""), raw


def _convert_amr_to_wav(source: Path, wav_target: Path) -> bool:
    tmp_wav = wav_target.with_name(
        f".{wav_target.stem}.{os.getpid()}.{threading.get_ident()}.converting.wav"
    )
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(source),
                str(tmp_wav),
            ],
            capture_output=True,
            timeout=_FFMPEG_TIMEOUT,
            check=False,
        )
        if proc.returncode == 0 and tmp_wav.exists() and tmp_wav.stat().st_size > 0:
            os.replace(tmp_wav, wav_target)
            return True
        tmp_wav.unlink(missing_ok=True)
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        logger.warning(
            "ffmpeg failed to convert WeCom voice: %s", err or proc.returncode
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        tmp_wav.unlink(missing_ok=True)
        logger.warning("ffmpeg unavailable for WeCom voice conversion: %s", exc)
    return False


def _write_atomic(target: Path, data: bytes) -> None:
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def save_history_media(
    client: WeComMsgMcpClient,
    msg: HistoryMessage,
    *,
    media_dir: Path,
) -> list[tuple[str, str]]:
    """Download history attachments for `msg` to `media_dir`, converting AMR voice to WAV."""
    kind = (
        "image"
        if msg.msg_type == "mixed"
        else (
            msg.msg_type
            if msg.msg_type in ("voice", "image", "file", "video")
            else "file"
        )
    )
    default_name = {
        "voice": "voice.amr",
        "image": "image.bin",
        "video": "video.mp4",
    }.get(kind, "file.bin")
    results: list[tuple[str, str]] = []
    for media_id in msg.media_ids:
        try:
            raw_name, data = client.download_file(media_id)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.warning("Failed to fetch WeCom history %s: %s", kind, exc)
            results.append((kind, f"download failed: {exc}"))
            continue
        filename = sanitize_filename(raw_name, fallback=default_name)
        safe_id = hashlib.sha256(media_id.encode("utf-8")).hexdigest()[:16]
        target = media_dir / f"hist_{safe_id}_{filename}"
        is_amr = kind == "voice" and (
            data.startswith(b"#!AMR") or target.suffix.lower() == ".amr"
        )
        if is_amr:
            wav_target = target.with_suffix(".wav")
            amr_target = target.with_suffix(".amr")
            staged = media_dir / (
                f".{amr_target.stem}.{os.getpid()}.{threading.get_ident()}.staging.amr"
            )
            try:
                media_dir.mkdir(parents=True, exist_ok=True)
                staged.write_bytes(data)
                if _convert_amr_to_wav(staged, wav_target):
                    staged.unlink(missing_ok=True)
                    results.append((kind, f"saved: {wav_target}"))
                    continue
                os.replace(staged, amr_target)
                results.append((kind, f"saved: {amr_target}"))
            except OSError as exc:
                with contextlib.suppress(OSError):
                    staged.unlink(missing_ok=True)
                logger.warning("Failed to save WeCom history %s: %s", kind, exc)
                results.append((kind, f"save failed: {exc}"))
            continue
        try:
            media_dir.mkdir(parents=True, exist_ok=True)
            _write_atomic(target, data)
        except OSError as exc:
            logger.warning("Failed to save WeCom history %s: %s", kind, exc)
            results.append((kind, f"save failed: {exc}"))
            continue
        results.append((kind, f"saved: {target}"))
    return results
