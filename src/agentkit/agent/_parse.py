# Strict parsing of claude JSON, codex NDJSON, and agy JSON/stream-json stdout.

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from agentkit.agent._types import ErrorKind, TokenUsage

_MAX_SESSION_ID_CHARS = 256


@dataclass(frozen=True, slots=True)
class ParsedOutput:
    reply: str | None = None
    error_kind: ErrorKind | None = None
    error_message: str = ""
    usage: TokenUsage = field(default_factory=TokenUsage)
    session_id: str | None = None
    invalid_session_id: bool = False


def clean_text(text: str) -> str:
    # Lone UTF-16 surrogates from JSON escapes cannot be printed or stored as UTF-8.
    return text.encode("utf-8", "replace").decode("utf-8")


def sanitize_session_id(raw: object) -> str | None:
    if not isinstance(raw, str) or not 0 < len(raw) <= _MAX_SESSION_ID_CHARS:
        return None
    if (
        raw.startswith(("-", "."))
        or ".." in raw
        or "/" in raw
        or "\\" in raw
        or not all(0x21 <= ord(ch) <= 0x7E for ch in raw)
    ):
        return None
    return raw


def _session_id_field(data: Mapping[str, Any], key: str) -> tuple[str | None, bool]:
    raw = data.get(key)
    if raw is None or raw == "":
        return None, False
    clean = sanitize_session_id(raw)
    return clean, clean is None


def _split_ascii_lines(text: str) -> list[str]:
    # Split only on CR and LF: JSON strings may hold U+2028 and other separators.
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _count(raw: object) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, int) or not 0 <= raw < 2**63:
        return None
    return raw


def _sum(values: Sequence[int | None]) -> int | None:
    # One missing count makes the sum unknown rather than too small.
    if not values or any(v is None for v in values):
        return None
    total = sum(v for v in values if v is not None)
    return total if total < 2**63 else None


def _text_field(raw: object) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        return clean_text(raw.strip())
    return clean_text(json.dumps(raw, sort_keys=True))


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _usage_map(data: Mapping[str, Any]) -> Mapping[str, Any]:
    usage = data.get("usage")
    return usage if isinstance(usage, Mapping) else {}


def _claude_usage(data: Mapping[str, Any]) -> TokenUsage:
    # Claude input_tokens already excludes cache reads and cache writes.
    usage = _usage_map(data)
    keys = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    fresh, read, write = (_count(usage.get(k)) for k in keys)
    context = None
    iterations = usage.get("iterations")
    if isinstance(iterations, list) and iterations and isinstance(iterations[-1], dict):
        context = _sum([_count(iterations[-1].get(k)) for k in keys])
    elif data.get("num_turns") == 1:
        context = _sum([fresh, read, write])
    return TokenUsage(fresh, read, write, _count(usage.get("output_tokens")), context)


def _parse_claude_result(
    data: Mapping[str, Any],
    *,
    init_sid: str | None = None,
    bad_init_sid: bool = False,
    failed_mcp: Sequence[str] = (),
    missing_init_mcp: Sequence[str] = (),
) -> ParsedOutput:
    if data.get("session_id") not in (None, ""):
        sid, bad_sid = _session_id_field(data, "session_id")
    else:
        sid, bad_sid = init_sid, bad_init_sid
    usage = _claude_usage(data)
    result = data.get("result")
    errors = data.get("errors")
    subtype = data.get("subtype")
    if failed_mcp:
        detail = f"claude MCP servers failed to connect: {', '.join(failed_mcp)}"
        return ParsedOutput(None, "setup_failed", detail, usage, sid, bad_sid)
    if data.get("is_error") is not False or subtype != "success" or errors:
        detail = _text_field(result) or _text_field(errors) or f"claude {subtype}"
        return ParsedOutput(None, "cli_reported_error", detail, usage, sid, bad_sid)
    if missing_init_mcp:
        detail = "claude MCP servers missing from init event: " + ", ".join(
            missing_init_mcp
        )
        return ParsedOutput(None, "setup_failed", detail, usage, sid, bad_sid)
    if not isinstance(result, str):
        detail = "claude output has no result text"
        return ParsedOutput(None, "invalid_output", detail, usage, sid, bad_sid)
    return ParsedOutput(clean_text(result), None, "", usage, sid, bad_sid)


def _claude_failed_mcp_servers(
    event: Mapping[str, Any],
    required_mcp_servers: Sequence[str] = (),
) -> list[str]:
    servers = event.get("mcp_servers")
    failed: list[str] = []
    connected: set[str] = set()
    reported: set[str] = set()
    if isinstance(servers, list):
        for entry in servers:
            if not isinstance(entry, Mapping):
                continue
            raw_name = entry.get("name")
            name = _text_field(raw_name) or "unknown"
            status = entry.get("status")
            if status == "connected":
                if isinstance(raw_name, str):
                    connected.add(raw_name)
                continue
            if isinstance(raw_name, str):
                reported.add(raw_name)
            status_text = _text_field(status) or "unknown"
            failed.append(f"{name} ({status_text})")
    for req_name in required_mcp_servers:
        if req_name not in connected and req_name not in reported:
            failed.append(f"{req_name} (missing)")
    return failed


def claude_mcp_init_watcher(
    required_mcp_servers: Sequence[str],
) -> Callable[[bytes], Literal["continue", "done", "abort"]]:
    """Return a stdout-line watcher that aborts Claude on failed or missing MCP init."""
    required = tuple(dict.fromkeys(required_mcp_servers))
    saw_init = False

    def _watch(raw_line: bytes) -> Literal["continue", "done", "abort"]:
        nonlocal saw_init
        if b'"init"' not in raw_line and b'"result"' not in raw_line:
            return "continue"
        try:
            line = raw_line.decode("utf-8").strip(" \t\r\n")
        except UnicodeDecodeError:
            return "continue"
        if not line:
            return "continue"
        event = _json_object(line)
        if event is None:
            return "continue"
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            saw_init = True
            return (
                "abort" if _claude_failed_mcp_servers(event, required) else "continue"
            )
        if kind == "result":
            if (
                not saw_init
                and required
                and event.get("is_error") is False
                and event.get("subtype") == "success"
                and not event.get("errors")
            ):
                return "abort"
            return "done"
        return "continue"

    return _watch


def _parse_claude(
    text: str, *, required_mcp_servers: Sequence[str] = ()
) -> ParsedOutput:
    required = tuple(dict.fromkeys(required_mcp_servers))
    single = _json_object(text)
    if single is not None and single.get("type") not in ("system", "assistant", "user"):
        return _parse_claude_result(single, missing_init_mcp=required)
    init_sid: str | None = None
    bad_init_sid = False
    saw_init = False
    saw_bad_json = False
    failed_mcp: list[str] = []
    result_event: Mapping[str, Any] | None = None
    for raw_line in _split_ascii_lines(text):
        line = raw_line.strip(" \t")
        if not line:
            continue
        event = _json_object(line)
        if event is None:
            saw_bad_json = True
            continue
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            saw_init = True
            init_sid, bad_init_sid = _session_id_field(event, "session_id")
            failed_mcp = list(
                dict.fromkeys(
                    (*failed_mcp, *_claude_failed_mcp_servers(event, required))
                )
            )
        elif kind == "result":
            result_event = event
    if failed_mcp and (saw_bad_json or result_event is None):
        detail = f"claude MCP servers failed to connect: {', '.join(failed_mcp)}"
        return ParsedOutput(
            None,
            "setup_failed",
            detail,
            session_id=init_sid,
            invalid_session_id=bad_init_sid,
        )
    if (
        saw_bad_json
        and not saw_init
        and required
        and result_event is not None
        and result_event.get("is_error") is False
        and result_event.get("subtype") == "success"
        and not result_event.get("errors")
    ):
        return _parse_claude_result(
            result_event,
            init_sid=init_sid,
            bad_init_sid=bad_init_sid,
            missing_init_mcp=required,
        )
    if saw_bad_json or result_event is None:
        return ParsedOutput(
            None,
            "invalid_output",
            "claude: bad JSON",
            session_id=init_sid,
            invalid_session_id=bad_init_sid,
        )
    return _parse_claude_result(
        result_event,
        init_sid=init_sid,
        bad_init_sid=bad_init_sid,
        failed_mcp=failed_mcp,
        missing_init_mcp=() if saw_init else required,
    )


def _codex_error(event: Mapping[str, Any]) -> str:
    err = event.get("error")
    if isinstance(err, Mapping):
        err = err.get("message")
    return _text_field(err) or _text_field(event.get("message")) or "codex error"


def _parse_codex(text: str) -> ParsedOutput:
    sid: str | None = None
    bad_sid = False
    reply = ""
    failed: str | None = None
    pending: str | None = None
    turns: list[Mapping[str, Any]] = []
    for line in _split_ascii_lines(text):
        if not line.strip():
            continue
        event = _json_object(line)
        if event is None:
            detail = "codex: bad JSON event line"
            return ParsedOutput(
                None,
                "invalid_output",
                detail,
                session_id=sid,
                invalid_session_id=bad_sid,
            )
        kind = event.get("type")
        item = event.get("item")
        if kind == "thread.started":
            sid, bad_sid = _session_id_field(event, "thread_id")
        elif kind == "turn.failed":
            failed = _codex_error(event)
        elif kind == "error":
            pending = _codex_error(event)
        elif kind == "turn.completed":
            pending = None
            turns.append(_usage_map(event))
        elif (
            kind == "item.completed"
            and isinstance(item, Mapping)
            and item.get("type") == "agent_message"
            and isinstance(item.get("text"), str)
        ):
            reply = item["text"]
    # Codex counts cached tokens inside input_tokens.
    cached = [_count(u.get("cached_input_tokens")) for u in turns]
    fresh = [
        None if total is None or hit is None else max(0, total - hit)
        for total, hit in zip((_count(u.get("input_tokens")) for u in turns), cached)
    ]
    usage = TokenUsage(
        _sum(fresh),
        _sum(cached),
        _sum([_count(u.get("cache_write_input_tokens")) for u in turns]),
        _sum([_count(u.get("output_tokens")) for u in turns]),
    )
    if failed is not None or pending is not None:
        message = failed if failed is not None else pending
        return ParsedOutput(
            None, "cli_reported_error", message or "", usage, sid, bad_sid
        )
    if not turns:
        detail = "codex output has no turn.completed event"
        return ParsedOutput(None, "invalid_output", detail, usage, sid, bad_sid)
    return ParsedOutput(clean_text(reply), None, "", usage, sid, bad_sid)


def _parse_agy_result(
    data: Mapping[str, Any], usage: TokenUsage, sid: str | None, bad_sid: bool
) -> ParsedOutput:
    error = _text_field(data.get("error"))
    finished = _text_field(data.get("finished_reason"))
    status = data.get("status")
    if finished.lower() == "print_timeout":
        detail = error or "agy finished early: print_timeout"
        return ParsedOutput(None, "timed_out", detail, usage, sid, bad_sid)
    if error or finished or status != "SUCCESS":
        detail = error or (finished and f"agy finished early: {finished}")
        detail = detail or f"agy status {_text_field(status) or 'missing'}"
        return ParsedOutput(None, "cli_reported_error", detail, usage, sid, bad_sid)
    response = data.get("response")
    if not isinstance(response, str):
        detail = "agy output has no response text"
        return ParsedOutput(None, "invalid_output", detail, usage, sid, bad_sid)
    denied = data.get("denied_actions")
    if not response.strip() and isinstance(denied, list) and denied:
        detail = f"agy denied action with empty response: {_text_field(denied)}"
        return ParsedOutput(None, "cli_reported_error", detail, usage, sid, bad_sid)
    return ParsedOutput(clean_text(response), None, "", usage, sid, bad_sid)


def _agy_stream_usage(
    steps: Sequence[Mapping[str, Any]],
    last_response: Mapping[str, Any] | None,
) -> TokenUsage:
    # Sum all DONE step usages (including checkpoints) instead of cumulative result.usage.
    if not steps:
        return TokenUsage()
    ctx_step = last_response if last_response is not None else steps[-1]
    ctx_cache = ctx_step.get("cache_read_tokens", 0)
    context = _sum([_count(ctx_step.get("input_tokens")), _count(ctx_cache)])
    has_cache = any("cache_read_tokens" in u for u in steps)
    cache_reads = (
        _sum([_count(u.get("cache_read_tokens", 0)) for u in steps])
        if has_cache
        else None
    )
    return TokenUsage(
        input_tokens=_sum([_count(u.get("input_tokens")) for u in steps]),
        cache_read_tokens=cache_reads,
        output_tokens=_sum([_count(u.get("output_tokens")) for u in steps]),
        context_tokens=context,
    )


def _parse_agy_stream(text: str) -> ParsedOutput:
    init_sid: str | None = None
    bad_init_sid = False
    done_steps: dict[tuple[str, int], Mapping[str, Any]] = {}
    last_response: Mapping[str, Any] | None = None
    seq = 0
    result: Mapping[str, Any] | None = None
    error_event = ""
    for raw_line in _split_ascii_lines(text):
        line = raw_line.strip(" \t")
        if not line:
            continue
        event = _json_object(line)
        if event is None:
            return ParsedOutput(
                None,
                "invalid_output",
                "agy: bad JSON event line",
                session_id=init_sid,
                invalid_session_id=bad_init_sid,
            )
        kind = event.get("event")
        if kind == "init":
            init_sid, bad_init_sid = _session_id_field(event, "conversation_id")
        elif kind == "step_update":
            step = event.get("step_update")
            if isinstance(step, Mapping):
                if init_sid is None and not bad_init_sid:
                    init_sid, bad_init_sid = _session_id_field(step, "conversation_id")
                if step.get("state") == "DONE" and isinstance(
                    step.get("usage"), Mapping
                ):
                    idx = step.get("step_index")
                    if isinstance(idx, int) and not isinstance(idx, bool):
                        key = ("idx", idx)
                    else:
                        key = ("seq", seq)
                        seq += 1
                    done_steps[key] = step["usage"]
                    if step.get("step_type") == "agent_response":
                        last_response = step["usage"]
        elif kind == "result" and isinstance(event.get("result"), Mapping):
            result = event["result"]
        elif kind == "error":
            error_event = (
                _text_field(event.get("error"))
                or _text_field(event.get("message"))
                or "agy reported error"
            )
    usage = _agy_stream_usage(list(done_steps.values()), last_response)
    if result is None:
        if error_event:
            return ParsedOutput(
                None, "cli_reported_error", error_event, usage, init_sid, bad_init_sid
            )
        detail = "agy output has no result event"
        return ParsedOutput(
            None, "invalid_output", detail, usage, init_sid, bad_init_sid
        )
    if result.get("conversation_id") not in (None, ""):
        sid, bad_sid = _session_id_field(result, "conversation_id")
    else:
        sid, bad_sid = init_sid, bad_init_sid
    return _parse_agy_result(result, usage, sid, bad_sid)


def _parse_agy(text: str) -> ParsedOutput:
    single = _json_object(text)
    if single is not None and "event" not in single:
        sid, bad_sid = _session_id_field(single, "conversation_id")
        raw = _usage_map(single)
        # agy input_tokens already excludes cache_read_tokens (cache_read_tokens can exceed
        # input_tokens, and total_tokens equals input_tokens + output_tokens).
        usage = TokenUsage(
            input_tokens=_count(raw.get("input_tokens")),
            cache_read_tokens=_count(raw.get("cache_read_tokens")),
            output_tokens=_count(raw.get("output_tokens")),
        )
        return _parse_agy_result(single, usage, sid, bad_sid)
    return _parse_agy_stream(text)


_PARSERS = {"claude": _parse_claude, "codex": _parse_codex, "agy": _parse_agy}


def parse_output(
    runner: str,
    stdout: bytes,
    *,
    required_mcp_servers: Sequence[str] = (),
) -> ParsedOutput:
    try:
        text = stdout.decode("utf-8")
    except UnicodeDecodeError:
        if runner == "claude":
            recovered = _parse_claude(
                stdout.decode("utf-8", "replace"),
                required_mcp_servers=required_mcp_servers,
            )
            if recovered.error_kind == "setup_failed":
                return recovered
        return ParsedOutput(
            error_kind="invalid_output", error_message=f"{runner}: invalid UTF-8 output"
        )
    if runner == "claude":
        return _parse_claude(text, required_mcp_servers=required_mcp_servers)
    return _PARSERS[runner](text)
