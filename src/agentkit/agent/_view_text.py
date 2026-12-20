"""Shared user-channel normalization, proxy unwrapping, and runner error inspection."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from agentkit.agent._parse import clean_text
from agentkit.agent._view_types import SessionEventKind

_MAX_RAW_DECODE_FAILS = 64
_JSON_LINE_STR_RE = re.compile(r'(?:^|\n)[ \t]*"')
_T3_CLOSE = "</t3_code_instructions>"
_USER_REQ_OPEN = "<user_request>"
_USER_REQ_CLOSE = "</user_request>"
_HANDOFF_PREFIX = "Context handoff ("
_HANDOFF_USER_MARKER = "\n\nUser message:\n"
_T3_UNREAD_INBOX = "You have unread inbox message(s). Check and address them."
_T3_BANNER_RE = re.compile(r"^\[T3 Code:[^\n\]]*\]")
_T3_DELEGATED_RE = re.compile(
    r"^Delegated tasks?\s+\S[^\n]*?(?:"
    r"\[(?:completed|failed|cancelled|interrupted)\](?:[:.]|\s|$)"
    r"|reached (?:a )?terminal states?(?:[:.]|\s|$)"
    r"|asked a question and is still working\."
    r"|is blocked on a question and cannot continue until it is answered\."
    r")"
)
_CODEX_EXEC_KEYS = frozenset(
    {
        "chunk_id",
        "wall_time_seconds",
        "exit_code",
        "original_token_count",
        "output",
    }
)
_CODEX_HEADER_RE = re.compile(
    r"^(?:(?:Chunk ID|Wall time):[^\n]*\n)*"
    r"(?:(Script failed)\b|(?:Process exited with code|Exit code:)\s*(-?\d+)\b)"
)
_AGY_GENERIC_EXIT_RE = re.compile(
    r"^(?:(?:Created At|Completed At|Duration): [^\n]+\n)*"
    r"(?:The tool's output was truncated due to being too long\.[^\n]*\n+"
    r"Here is a preview with the middle of the output truncated:\n"
    r"(?:(?:Created At|Completed At|Duration): [^\n]+\n)*)?"
    r"Command exited with code (-?\d+)\."
)
_T3_PROXY_SERVERS = frozenset({"t3-code", "t3_code"})
_T3_EAGER_PROXY_TOOLS = frozenset({"mcp_t3-code_tool_call", "mcp_t3_code_tool_call"})
_T3_PROXY_BLOCKED_TARGETS = frozenset({"tool_call", "tool_search"})


def clean_json_value(value: Any) -> Any:
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, Mapping):
        return {clean_text(str(k)): clean_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean_json_value(v) for v in value]
    return value


def compact_text(text: str, limit: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    if limit <= 1:
        return cleaned[:limit]
    return cleaned[: limit - 1].rstrip() + "…"


def iter_text_blocks(content: object) -> list[str]:
    if isinstance(content, str):
        return [content]
    if not isinstance(content, list):
        return []
    out: list[str] = []
    for block in content:
        if isinstance(block, str):
            out.append(block)
        elif isinstance(block, Mapping) and isinstance(text := block.get("text"), str):
            out.append(text)
    return out


def extract_text_blocks(content: object) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(text for text in iter_text_blocks(content) if text.strip())


def find_tag_content(text: str, open_tag: str, close_tag: str) -> str | None:
    start = text.find(open_tag)
    if start < 0:
        return None
    body_start = start + len(open_tag)
    end = text.find(close_tag, body_start)
    if end < 0:
        return None
    return text[body_start:end]


def _strip_trailing_blocks(text: str, tags: tuple[tuple[str, str], ...]) -> str:
    current = text
    while True:
        matched = False
        for open_tag, close_tag in tags:
            if current.endswith(close_tag):
                idx = current.rfind(open_tag)
                if idx >= 0:
                    current = current[:idx].strip()
                    matched = True
                    break
        if not matched:
            return current


def unwrap_agy_user_envelope(raw: str) -> tuple[str, bool]:
    text = raw.strip()
    if not text:
        return "", False
    trimmed = _strip_trailing_blocks(
        text,
        (
            ("<USER_SETTINGS_CHANGE>", "</USER_SETTINGS_CHANGE>"),
            ("<ADDITIONAL_METADATA>", "</ADDITIONAL_METADATA>"),
        ),
    )
    if trimmed.startswith("<USER_REQUEST>") and trimmed.endswith("</USER_REQUEST>"):
        inner = trimmed[len("<USER_REQUEST>") : -len("</USER_REQUEST>")].strip()
        return inner, True
    return text, False


def _strip_t3_wrappers(raw: str, *, has_wrapper: bool) -> str:
    text = raw.strip()
    if not text:
        return ""
    if has_wrapper:
        prefix = re.match(r"<(external_\w+)>.*?</\1>\s*", text, re.DOTALL)
        if prefix and text.startswith("<t3_code_instructions>", prefix.end()):
            text = text[prefix.end() :]
    if text.startswith("<t3_code_instructions>"):
        has_wrapper = True
        close_idx = text.find(_T3_CLOSE)
        if close_idx >= 0:
            text = text[close_idx + len(_T3_CLOSE) :].strip()
    if has_wrapper or text.startswith(_USER_REQ_OPEN):
        text = _strip_trailing_blocks(
            text,
            (
                ("<t3_chat_mode>", "</t3_chat_mode>"),
                ("<runtime_info>", "</runtime_info>"),
            ),
        )
    if text.startswith(_USER_REQ_OPEN) and text.endswith(_USER_REQ_CLOSE):
        text = text[len(_USER_REQ_OPEN) : -len(_USER_REQ_CLOSE)].strip()
    return text


def classify_user_text(
    raw: str, *, has_wrapper: bool = False
) -> list[tuple[SessionEventKind, str]]:
    """Strip T3 wrappers and classify one user-channel message into typed events."""
    text = _strip_t3_wrappers(raw, has_wrapper=has_wrapper)
    if not text:
        return []
    events: list[tuple[SessionEventKind, str]] = []
    if text.startswith(_HANDOFF_PREFIX):
        marker_idx = text.find(_HANDOFF_USER_MARKER)
        if marker_idx >= 0:
            handoff = text[:marker_idx].strip()
            if handoff:
                events.append(("control", handoff))
            text = text[marker_idx + len(_HANDOFF_USER_MARKER) :].strip()
            if not text:
                return events
    if text.startswith("<task-notification>"):
        events.append(("notice", text))
        return events
    if m := _T3_BANNER_RE.match(text):
        body = text[m.end() :].strip()
        if not body or body == _T3_UNREAD_INBOX:
            events.append(("control", text))
            return events
        if _T3_DELEGATED_RE.match(body):
            events.append(("notice", text))
            return events
        events.append(("agent_message", text))
        return events
    if _T3_DELEGATED_RE.match(text):
        events.append(("notice", text))
        return events
    if text == "/compact" or text.startswith("/compact "):
        events.append(("control", text))
        return events
    events.append(("user", text))
    return events


def decode_agy_arg(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        try:
            decoded = json.loads(value)
        except (ValueError, RecursionError):
            return value
        return decoded
    if value.startswith(("{", "[")):
        try:
            return json.loads(value)
        except (ValueError, RecursionError):
            return value
    return value


def decode_tool_args(raw: Any, *, agy: bool = False) -> Mapping[str, Any] | str | None:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        if agy:
            return {str(k): decode_agy_arg(v) for k, v in raw.items()}
        return {str(k): v for k, v in raw.items()}
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
            except (ValueError, RecursionError):
                return raw
            if isinstance(parsed, Mapping):
                return {str(k): v for k, v in parsed.items()}
        return raw
    return None


def _first_present(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _decode_json_object(value: Any) -> dict[str, Any] | None:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return {str(k): v for k, v in value.items()}
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (ValueError, RecursionError):
            return None
        if isinstance(parsed, Mapping):
            return {str(k): v for k, v in parsed.items()}
    return None


def _unwrap_t3_tool_call_proxy(
    args: Mapping[str, Any] | str | None,
) -> tuple[str, dict[str, Any]] | None:
    if not isinstance(args, Mapping):
        return None
    raw_target = args.get("name")
    if not isinstance(raw_target, str):
        return None
    target = raw_target.strip()
    if not target or target in _T3_PROXY_BLOCKED_TARGETS:
        return None
    if "arguments" not in args:
        return target, {}
    inner = args.get("arguments")
    if not isinstance(inner, Mapping):
        return None
    return target, {str(k): v for k, v in inner.items()}


def unwrap_tool_call(
    raw_name: str,
    args: Mapping[str, Any] | str | None,
) -> tuple[str, str | None, Mapping[str, Any] | str | None]:
    """Unwrap Antigravity call_mcp_tool and T3 tool_call proxy layers."""
    name = raw_name.strip()
    if name == "call_mcp_tool" and isinstance(args, Mapping):
        server = _first_present(args, ("ServerName", "server_name", "server"))
        tool = _first_present(args, ("ToolName", "tool_name", "tool", "name"))
        raw_inner = _first_present(
            args, ("Arguments", "ToolArguments", "arguments", "args", "input")
        )
        inner_args = _decode_json_object(raw_inner)
        if (
            isinstance(server, str)
            and server.strip()
            and isinstance(tool, str)
            and tool.strip()
            and inner_args is not None
        ):
            clean_server = server.strip()
            clean_tool = tool.strip()
            if clean_server.lower() in _T3_PROXY_SERVERS and clean_tool == "tool_call":
                unwrapped = _unwrap_t3_tool_call_proxy(inner_args)
                if unwrapped is not None:
                    return unwrapped[0], "call_mcp_tool/tool_call", unwrapped[1]
            resolved_name = (
                clean_tool
                if clean_server.lower() in _T3_PROXY_SERVERS
                else f"{clean_server}/{clean_tool}"
            )
            return resolved_name, "call_mcp_tool", inner_args
        return name, None, args

    if name.startswith("mcp__"):
        parts = name[5:].split("__")
        if (
            len(parts) == 2
            and parts[0].lower() in _T3_PROXY_SERVERS
            and parts[1] == "tool_call"
        ):
            unwrapped = _unwrap_t3_tool_call_proxy(args)
            if unwrapped is not None:
                return unwrapped[0], name, unwrapped[1]

    if name.lower() in _T3_EAGER_PROXY_TOOLS or name == "tool_call":
        unwrapped = _unwrap_t3_tool_call_proxy(args)
        if unwrapped is not None:
            return unwrapped[0], name, unwrapped[1]

    return name, None, args


def _check_codex_envelope(obj: object) -> tuple[int, str] | None:
    if not isinstance(obj, Mapping) or not (_CODEX_EXEC_KEYS <= obj.keys()):
        return None
    code = obj.get("exit_code")
    if isinstance(code, int) and not isinstance(code, bool) and code != 0:
        out = obj.get("output")
        return code, out if isinstance(out, str) else ""
    return None


def _match_codex_envelope(obj: object) -> tuple[int, str] | None:
    res = _check_codex_envelope(obj)
    if res is not None:
        return res
    if isinstance(obj, Mapping) and obj.get("status") == "fulfilled":
        return _check_codex_envelope(obj.get("value"))
    return None


def _find_codex_exec_error(parsed: object) -> tuple[int, str] | None:
    if isinstance(parsed, Mapping):
        return _match_codex_envelope(parsed)
    if isinstance(parsed, list):
        for item in parsed:
            found = _match_codex_envelope(item)
            if found is not None:
                return found
    return None


def inspect_codex_tool_output(
    payload: Mapping[str, Any], text: str
) -> tuple[bool, int | None, str]:
    """Return (is_error, exit_code, error_excerpt) for a Codex tool output."""
    if (
        payload.get("is_error") is True
        or payload.get("status") == "error"
        or bool(payload.get("error"))
    ):
        err_field = payload.get("error")
        excerpt = (
            text if text.strip() else (err_field if isinstance(err_field, str) else "")
        )
        return True, None, excerpt
    if m := _CODEX_HEADER_RE.match(text):
        if m.group(1):
            return True, None, text
        code = int(m.group(2))
        return (code != 0), code, (text if code != 0 else "")
    if not text.startswith(("Script completed", "Script running")):
        return False, None, ""
    marker = text.find("Output:")
    scan = text[marker + len("Output:") :] if marker >= 0 else text
    decoder = json.JSONDecoder()
    pos = 0
    fails = 0
    length = len(scan)
    while pos < length and fails < _MAX_RAW_DECODE_FAILS:
        b_obj = scan.find("{", pos)
        b_arr = scan.find("[", pos)
        if b_obj < 0 and b_arr < 0:
            break
        start = b_arr if b_obj < 0 else (b_obj if b_arr < 0 else min(b_obj, b_arr))
        try:
            parsed, end = decoder.raw_decode(scan, start)
        except (ValueError, RecursionError):
            fails += 1
            pos = start + 1
            continue
        pos = end
        found = _find_codex_exec_error(parsed)
        if found is not None:
            code, err_out = found
            excerpt = err_out if err_out.strip() else scan[start:end]
            return True, code, excerpt
    return False, None, ""


def _collect_json_strings(value: Any, out: list[str]) -> None:
    stack: list[Any] = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            if node:
                out.append(node)
        elif isinstance(node, Mapping):
            if _check_codex_envelope(node) is not None:
                continue
            stack.extend(reversed(list(node.values())))
        elif isinstance(node, list):
            stack.extend(reversed(node))


def extract_codex_decoded_outputs(text: str) -> list[str]:
    """Decode JSON objects, arrays, or line-leading strings embedded in Codex tool outputs."""
    if text.startswith(("Script completed", "Script running")):
        marker = text.find("Output:")
        scan = text[marker + len("Output:") :] if marker >= 0 else text
    else:
        stripped = text.lstrip()
        if not stripped.startswith(("{", "[", '"')):
            return []
        scan = stripped

    out: list[str] = []
    decoder = json.JSONDecoder()
    pos = 0
    fails = 0
    length = len(scan)
    while pos < length and fails < _MAX_RAW_DECODE_FAILS:
        starts: list[int] = []
        b_obj = scan.find("{", pos)
        if b_obj >= 0:
            starts.append(b_obj)
        b_arr = scan.find("[", pos)
        if b_arr >= 0:
            starts.append(b_arr)
        m_str = _JSON_LINE_STR_RE.search(scan, pos)
        if m_str is not None:
            starts.append(m_str.end() - 1)
        if not starts:
            break
        start = min(starts)
        try:
            parsed, end = decoder.raw_decode(scan, start)
        except (ValueError, RecursionError):
            fails += 1
            pos = start + 1
            continue
        pos = end
        _collect_json_strings(parsed, out)
    return out


def inspect_agy_generic_output(
    obj: Mapping[str, Any],
) -> tuple[bool, int | None, str, str]:
    """Return (is_error, exit_code, full_output, error_excerpt) for Agy GENERIC."""
    status = obj.get("status")
    status_upper = status.upper() if isinstance(status, str) else ""
    content = obj.get("content")
    content_str = content if isinstance(content, str) else ""
    err_field = obj.get("error")
    err_str = err_field if isinstance(err_field, str) else ""

    exit_code: int | None = None
    header_failed = False
    if m := _AGY_GENERIC_EXIT_RE.match(content_str):
        exit_code = int(m.group(1))
        header_failed = exit_code != 0

    is_error = (
        status_upper in ("ERROR", "FAILED") or bool(err_str.strip()) or header_failed
    )
    full_output = content_str if content_str else err_str
    if not is_error:
        return False, exit_code, full_output, ""
    excerpt = err_str if err_str.strip() else content_str
    return True, exit_code, full_output, excerpt


_VOICE_BOOTSTRAP = (
    "[User attached one or more files without additional text. "
    "Respond using the conversation context and the attached files.]"
)
_VOICE_LINK_RE = re.compile(
    r"!?\[[^\[\]\n]{0,512}\]\(t3-context://v1/file/([a-zA-Z0-9_-]{1,128})\)"
)
_FENCE_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})")


def _is_closing_fence(line: str, fence: str) -> bool:
    trimmed = line.lstrip(" ")
    body = trimmed.rstrip(" \t\r\n")
    return (
        len(line) - len(trimmed) <= 3
        and len(body) >= len(fence)
        and set(body) == {fence[0]}
    )


def _fenced_lines(lines: list[str]) -> set[int]:
    fenced: set[int] = set()
    fence: str | None = None
    start = 0
    for idx, line in enumerate(lines):
        if fence is None:
            fm = _FENCE_RE.match(line)
            if fm and not (fm.group(1)[0] == "`" and "`" in line[fm.end() :]):
                fence, start = fm.group(1), idx
        elif _is_closing_fence(line, fence):
            fenced.update(range(start, idx + 1))
            fence = None
    return fenced


def _voice_piece(entry: Mapping[str, Any]) -> str:
    status = entry.get("status")
    if status == "completed" and isinstance(entry.get("transcript"), str):
        return entry["transcript"]
    if status == "failed":
        return "[Voice message: transcription failed]"
    return "[Voice message: transcription pending]"


def render_t3_voice_text(text: str, payload: Mapping[str, Any]) -> str:
    """Replace inline T3 voice links in place with completed or status text."""
    vt = payload.get("voiceTranscripts")
    if not isinstance(vt, Mapping) or not vt:
        return text
    raw = (
        text[: -len(_VOICE_BOOTSTRAP)].rstrip()
        if re.sub(r"(?i)^Ultrathink:\s*", "", text) == _VOICE_BOOTSTRAP
        else text
    )
    ctx = payload.get("context")
    records = ctx.get("records") if isinstance(ctx, Mapping) else None
    by_ctx = {
        r["contextId"]: r["attachmentId"]
        for r in (records if isinstance(records, list) else ())
        if isinstance(r, Mapping)
        and r.get("kind") == "file"
        and isinstance(r.get("contextId"), str)
        and isinstance(r.get("attachmentId"), str)
        and r["attachmentId"] in vt
    }
    out: list[str] = []
    emitted: set[str] = set()

    def _append_voice(att_id: str) -> None:
        entry = vt.get(att_id)
        if att_id in emitted or not isinstance(entry, Mapping):
            return
        emitted.add(att_id)
        piece = _voice_piece(entry)
        if not piece:
            return
        if out and out[-1] and not out[-1][-1].isspace():
            out.append("\n\n")
        out.append(piece)

    lines = raw.splitlines(keepends=True)
    fenced = _fenced_lines(lines)
    for idx, line in enumerate(lines):
        if idx in fenced:
            out.append(line)
            continue
        cursor = 0
        for m in _VOICE_LINK_RE.finditer(line):
            att_id = by_ctx.get(m.group(1))
            if att_id is None:
                continue
            if m.start() > cursor:
                out.append(line[cursor : m.start()])
            _append_voice(att_id)
            cursor = m.end()
        if cursor < len(line):
            out.append(line[cursor:])
    atts = payload.get("attachments")
    order = [
        a["id"]
        for a in (atts if isinstance(atts, list) else ())
        if isinstance(a, Mapping) and isinstance(a.get("id"), str) and a["id"] in vt
    ]
    for att_id in (*order, *vt):
        _append_voice(att_id)
    return "".join(out)
