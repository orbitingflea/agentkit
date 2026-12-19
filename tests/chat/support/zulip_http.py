"""HTTP handler and multipart/form-data parser for `FakeZulipServer`."""

from __future__ import annotations

import json
import re
import urllib.parse
from http.server import BaseHTTPRequestHandler
from typing import Any

_BOUNDARY_RE = re.compile(r'boundary=(?:"([^"]+)"|([^;\s]+))', re.IGNORECASE)
_FILENAME_RE = re.compile(r'filename="([^"]*)"')
_CTYPE_RE = re.compile(rb"^Content-Type:\s*(.+)$", re.IGNORECASE | re.MULTILINE)


def parse_qs_flat(raw: str) -> dict[str, str]:
    return {
        k: vals[-1]
        for k, vals in urllib.parse.parse_qs(raw, keep_blank_values=True).items()
    }


def parse_multipart_upload(
    content_type: str, body: bytes
) -> tuple[str, bytes, str] | None:
    """Parse a single-file `multipart/form-data` payload into `(filename, data, ctype)`."""
    match = _BOUNDARY_RE.search(content_type)
    if match is None:
        return None
    boundary = (match.group(1) or match.group(2)).encode("ascii", errors="ignore")
    if not boundary:
        return None
    delim = b"--" + boundary
    for part in body.split(delim)[1:]:
        if part.startswith(b"--"):
            break
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        sep = part.find(b"\r\n\r\n")
        if sep < 0:
            continue
        hdr_bytes, data = part[:sep], part[sep + 4 :]
        hdr_text = hdr_bytes.decode("utf-8", errors="replace")
        fn_match = _FILENAME_RE.search(hdr_text)
        if fn_match is None:
            continue
        ct_match = _CTYPE_RE.search(hdr_bytes)
        ctype = (
            ct_match.group(1).decode("ascii", errors="replace").strip()
            if ct_match is not None
            else "application/octet-stream"
        )
        return fn_match.group(1), data, ctype
    return None


def err_payload(code: str, msg: str) -> dict[str, Any]:
    return {"result": "error", "code": code, "msg": msg}


def select_messages(
    messages: dict[int, dict[str, Any]],
    query: dict[str, str],
    *,
    reject_batch: bool,
    empty_topic_display_name: str = "general chat",
) -> tuple[int, dict[str, Any]]:
    """Evaluate `GET /api/v1/messages` query parameters against `messages`."""
    if "message_ids" in query:
        if reject_batch:
            return 400, err_payload("BAD_REQUEST", "message_ids unsupported")
        ids = json.loads(query["message_ids"])
        found = [dict(messages[m]) for m in ids if m in messages]
        return 200, {"result": "success", "messages": found, "found_newest": True}
    raw_anchor = query.get("anchor", "0")
    num_before = int(query.get("num_before", "0"))
    num_after = int(query.get("num_after", "0"))
    msgs = sorted(messages.values(), key=lambda m: m["id"])
    for cond in json.loads(query.get("narrow", "[]")):
        op, val = cond.get("operator"), cond.get("operand")
        if op in ("stream", "channel"):
            msgs = [m for m in msgs if m["stream_id"] == int(val)]
        elif op == "topic":
            raw_val = str(val) or empty_topic_display_name
            fold = raw_val.casefold()
            msgs = [
                m
                for m in msgs
                if (str(m["subject"]) or empty_topic_display_name).casefold() == fold
            ]
    if raw_anchor == "newest":
        selected = msgs[-num_before:] if num_before else []
        found_newest = True
    elif raw_anchor == "oldest":
        selected = msgs[:num_after] if num_after else []
        found_newest = len(msgs) <= num_after
    else:
        anchor = int(raw_anchor)
        before = [m for m in msgs if m["id"] < anchor]
        at_anchor = [m for m in msgs if m["id"] == anchor]
        after = [m for m in msgs if m["id"] > anchor]
        selected = (
            (before[-num_before:] if num_before else [])
            + at_anchor
            + (after[:num_after] if num_after else [])
        )
        found_newest = len(after) <= num_after
    return 200, {
        "result": "success",
        "messages": [dict(m) for m in selected],
        "found_newest": found_newest,
    }


def collect_stream_topics(
    messages: dict[int, dict[str, Any]],
    extra_topics: list[str],
    stream_id: int,
) -> list[dict[str, Any]]:
    """Compute unique case-folded topics for `GET /api/v1/users/me/{id}/topics`."""
    by_fold: dict[str, tuple[str, int]] = {
        name.casefold(): (name, 0) for name in extra_topics
    }
    for msg in messages.values():
        if msg["stream_id"] == stream_id and msg["type"] == "stream":
            subj = str(msg["subject"])
            fold = subj.casefold()
            prev = by_fold.get(fold)
            mid = int(msg["id"])
            if prev is None or mid > prev[1]:
                by_fold[fold] = (subj, mid)
    return [{"name": name, "max_id": mid} for name, mid in by_fold.values()]


def build_register_payload(srv: Any, qid: str) -> dict[str, Any]:
    """Assemble the `/api/v1/register` response snapshot from `FakeZulipServer`."""
    all_streams = [dict(s) for s in srv.streams.values()]
    subs = [dict(s) for sid, s in srv.streams.items() if sid in srv.subscribed_streams]
    unsub = [
        dict(s) for sid, s in srv.streams.items() if sid not in srv.subscribed_streams
    ]
    return {
        "result": "success",
        "msg": "",
        "queue_id": qid,
        "last_event_id": -1,
        "user_id": srv.bot_user_id,
        "zulip_feature_level": srv.feature_level,
        "max_message_length": srv.max_message_length,
        "max_topic_length": srv.max_topic_length,
        "max_file_upload_size_mib": srv.max_file_upload_size_mib,
        "realm_allow_message_editing": srv.allow_message_editing,
        "realm_message_content_edit_limit_seconds": srv.edit_limit_seconds,
        "realm_empty_topic_display_name": srv.empty_topic_display_name,
        "server_typing_started_wait_period_milliseconds": srv.typing_started_wait_ms,
        "realm_users": list(srv.users.values()),
        "subscriptions": subs,
        "unsubscribed": unsub,
        "streams": all_streams,
    }


def build_upload_response(
    seq: int, filename: str, data: bytes, ctype: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return `(record, http_body)` for one fake `/api/v1/user_uploads` upload."""
    safe = urllib.parse.quote(filename, safe=".-_")
    uri = f"/user_uploads/1/ab/{seq}/{safe}"
    rec = {"filename": filename, "data": data, "content_type": ctype, "url": uri}
    body = {
        "result": "success",
        "msg": "",
        "url": uri,
        "uri": uri,
        "filename": filename,
    }
    return rec, body


def make_zulip_handler(srv: Any) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def _handle(self, method: str) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            n = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(n) if n else b""
            ctype = self.headers.get("Content-Type", "")
            upload: tuple[str, bytes, str] | None = None
            form: dict[str, str] = {}
            if ctype.lower().startswith("multipart/form-data"):
                upload = parse_multipart_upload(ctype, raw_body)
            elif raw_body:
                form = parse_qs_flat(raw_body.decode("utf-8", errors="replace"))
            status, payload, hdrs = srv.dispatch_http(
                method,
                parsed.path,
                parse_qs_flat(parsed.query),
                form,
                self.headers.get("Authorization", ""),
                upload=upload,
            )
            if status == "drop":
                self.connection.close()
                return
            if status == "redirect":
                self.send_response(302)
                self.send_header("Location", f"{srv.url}/api/v1/redirected")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            raw = json.dumps(payload or {}).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for k, v in hdrs.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def do_PATCH(self) -> None:
            self._handle("PATCH")

        def do_DELETE(self) -> None:
            self._handle("DELETE")

    return Handler
