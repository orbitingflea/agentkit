from __future__ import annotations

import json
from typing import Any

import pytest

from agentkit.agent import TokenUsage
from agentkit.agent._parse import parse_output, sanitize_session_id

CLAUDE_USAGE = {
    "input_tokens": 2,
    "cache_read_input_tokens": 100,
    "cache_creation_input_tokens": 30,
    "output_tokens": 4,
    "iterations": [
        {"input_tokens": 1, "cache_read_input_tokens": 0},
        {
            "input_tokens": 1,
            "cache_read_input_tokens": 60,
            "cache_creation_input_tokens": 10,
        },
    ],
}


def _claude(**fields: Any) -> bytes:
    data = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": "hi",
        "session_id": "s-1",
        "num_turns": 2,
        "usage": CLAUDE_USAGE,
    }
    data.update(fields)
    return json.dumps(data).encode()


def test_claude_success_usage_and_context() -> None:
    parsed = parse_output("claude", _claude())
    assert parsed.reply == "hi" and parsed.error_kind is None
    assert parsed.session_id == "s-1"
    assert parsed.usage == TokenUsage(2, 100, 30, 4, 71)


def test_claude_context_from_single_turn_or_unknown() -> None:
    usage = {k: v for k, v in CLAUDE_USAGE.items() if k != "iterations"}
    single = parse_output("claude", _claude(usage=usage, num_turns=1))
    assert single.usage.context_tokens == 132
    multi = parse_output("claude", _claude(usage=usage))
    assert multi.usage.context_tokens is None


def test_claude_empty_reply_is_ok() -> None:
    parsed = parse_output("claude", _claude(result=""))
    assert parsed.reply == "" and parsed.error_kind is None


@pytest.mark.parametrize(
    ("fields", "kind", "message"),
    [
        ({"is_error": True, "result": "Not logged in"}, "cli_reported_error", "Not"),
        ({"is_error": "false"}, "cli_reported_error", "hi"),
        ({"subtype": "error_max_turns", "result": None}, "cli_reported_error", "max"),
        ({"errors": ["boom"], "result": None}, "cli_reported_error", "boom"),
        ({"result": None}, "invalid_output", "no result"),
    ],
)
def test_claude_failures(fields: dict[str, Any], kind: str, message: str) -> None:
    parsed = parse_output("claude", _claude(**fields))
    assert parsed.reply is None and parsed.error_kind == kind
    assert message in parsed.error_message
    assert parsed.usage.output_tokens == 4


@pytest.mark.parametrize("runner", ["claude", "agy"])
@pytest.mark.parametrize("stdout", [b"", b"not json", b"[1]", b"\xff"])
def test_json_runners_reject_bad_output(runner: str, stdout: bytes) -> None:
    assert parse_output(runner, stdout).error_kind == "invalid_output"


def test_claude_stream_json_connected_and_failed_mcp_servers() -> None:
    ok_stream = "\n".join(
        json.dumps(ev)
        for ev in (
            {
                "type": "system",
                "subtype": "init",
                "session_id": "s-stream",
                "mcp_servers": [{"name": "review", "status": "connected"}],
            },
            {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "result": "verified",
                "session_id": "s-stream",
                "num_turns": 2,
                "usage": CLAUDE_USAGE,
            },
        )
    ).encode()
    ok = parse_output("claude", ok_stream)
    assert ok.reply == "verified" and ok.error_kind is None
    assert ok.session_id == "s-stream"
    assert ok.usage == TokenUsage(2, 100, 30, 4, 71)

    failed_stream = "\n".join(
        json.dumps(ev)
        for ev in (
            {
                "type": "system",
                "subtype": "init",
                "session_id": "s-fail",
                "mcp_servers": [
                    {"name": "review", "status": "failed"},
                    {"name": "aux", "status": "connected"},
                ],
            },
            {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "result": "cannot read file",
                "session_id": "s-fail",
                "num_turns": 1,
                "usage": CLAUDE_USAGE,
            },
        )
    ).encode()
    failed = parse_output("claude", failed_stream)
    assert failed.reply is None
    assert failed.error_kind == "setup_failed"
    assert "review (failed)" in failed.error_message
    assert failed.session_id == "s-fail"

    cli_err_stream = "\n".join(
        json.dumps(ev)
        for ev in (
            {
                "type": "system",
                "subtype": "init",
                "session_id": "s-err",
                "mcp_servers": [{"name": "review", "status": "failed"}],
            },
            {
                "type": "result",
                "subtype": "error_max_turns",
                "is_error": True,
                "result": "Reached max turns",
                "session_id": "s-err",
            },
        )
    ).encode()
    cli_err = parse_output("claude", cli_err_stream)
    assert cli_err.error_kind == "setup_failed"
    assert "review (failed)" in cli_err.error_message

    init_only_failed = json.dumps(
        {
            "type": "system",
            "subtype": "init",
            "session_id": "s-init-only",
            "mcp_servers": [{"name": "review", "status": "failed"}],
        }
    ).encode()
    init_only = parse_output("claude", init_only_failed)
    assert init_only.error_kind == "setup_failed"
    assert "review (failed)" in init_only.error_message


def test_claude_required_mcp_servers_rejects_omitted_server_and_missing_init() -> None:
    def stream(*events: dict[str, Any]) -> bytes:
        return "\n".join(json.dumps(ev) for ev in events).encode()

    ok_res = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": "no tools",
        "session_id": "s-1",
    }
    omitted = parse_output(
        "claude",
        stream(
            {
                "type": "system",
                "subtype": "init",
                "session_id": "s-omit",
                "mcp_servers": [{"name": "aux", "status": "connected"}],
            },
            ok_res,
        ),
        required_mcp_servers=("review", "aux"),
    )
    assert omitted.reply is None and omitted.error_kind == "setup_failed"
    assert "review (missing)" in omitted.error_message

    missing_single = parse_output("claude", _claude(), required_mcp_servers=("review",))
    assert missing_single.error_kind == "setup_failed"
    assert "review" in missing_single.error_message

    missing_stream = parse_output(
        "claude",
        stream({"type": "assistant", "message": {"role": "assistant"}}, ok_res),
        required_mcp_servers=("review",),
    )
    assert missing_stream.error_kind == "setup_failed"
    assert "review" in missing_stream.error_message

    parsed_err = parse_output(
        "claude",
        _claude(is_error=True, result="Not logged in"),
        required_mcp_servers=("review",),
    )
    assert parsed_err.error_kind == "cli_reported_error"
    assert "Not logged in" in parsed_err.error_message

    truncated = (
        json.dumps(
            {
                "type": "system",
                "subtype": "init",
                "session_id": "s-trunc",
                "mcp_servers": [{"name": "review", "status": "failed"}],
            }
        )
        + '\n{"type":"assistant","partial'
    ).encode()
    parsed_trunc = parse_output("claude", truncated, required_mcp_servers=("review",))
    assert parsed_trunc.error_kind == "setup_failed"
    assert "review (failed)" in parsed_trunc.error_message

    noise_before_init = (
        "warning: noise\n"
        + json.dumps(
            {
                "type": "system",
                "subtype": "init",
                "session_id": "s-noise",
                "mcp_servers": [{"name": "review", "status": "failed"}],
            }
        )
    ).encode()
    parsed_noise = parse_output(
        "claude", noise_before_init, required_mcp_servers=("review",)
    )
    assert parsed_noise.error_kind == "setup_failed"
    assert "review (failed)" in parsed_noise.error_message


def test_claude_mcp_init_watcher_handles_unicode_escaped_json_fields() -> None:
    from agentkit.agent._parse import claude_mcp_init_watcher

    watch_ok = claude_mcp_init_watcher(("review",))
    escaped_ok_init = (
        b'{"type":"system","subtype":"\\u0069nit","mcp_servers":'
        b'[{"name":"review","status":"connected"}]}\n'
    )
    escaped_result = (
        b'{"type":"\\u0072esult","subtype":"success","is_error":false,"result":"ok"}\n'
    )
    assert watch_ok(escaped_ok_init) == "continue"
    assert watch_ok(escaped_result) == "done"

    watch_fail = claude_mcp_init_watcher(("review",))
    escaped_fail_init = (
        b'{"type":"system","subtype":"\\u0069nit","mcp_servers":'
        b'[{"name":"review","status":"failed"}]}\n'
    )
    assert watch_fail(escaped_fail_init) == "abort"

    watch_missing = claude_mcp_init_watcher(("review",))
    assert watch_missing(escaped_result) == "abort"


def test_classify_error_marks_mcp_init_failures_as_setup_failed() -> None:
    from agentkit.agent._builtin import classify_error

    assert (
        classify_error(
            "Error: thread/start: required MCP servers failed to initialize: review: Access is denied"
        )
        == "setup_failed"
    )
    assert (
        classify_error("claude MCP servers failed to connect: review (failed)")
        == "setup_failed"
    )


def _codex(*events: dict[str, Any], sep: str = "\n") -> bytes:
    return sep.join(json.dumps(e) for e in events).encode()


START = {"type": "thread.started", "thread_id": "t-1"}
MESSAGE = {"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}}
DONE = {
    "type": "turn.completed",
    "usage": {
        "input_tokens": 100,
        "cached_input_tokens": 40,
        "cache_write_input_tokens": 5,
        "output_tokens": 7,
    },
}


@pytest.mark.parametrize("sep", ["\n", "\r\n", "\r"])
def test_codex_success_sums_turns(sep: str) -> None:
    parsed = parse_output("codex", _codex(START, MESSAGE, DONE, DONE, sep=sep))
    assert parsed.reply == "ok" and parsed.session_id == "t-1"
    assert parsed.usage == TokenUsage(120, 80, 10, 14, None)


def test_codex_keeps_unicode_separators_inside_strings() -> None:
    text = {"type": "item.completed", "item": {"type": "agent_message", "text": "a b"}}
    raw = json.dumps(text, ensure_ascii=False)
    stdout = raw.encode() + b"\n" + json.dumps(DONE).encode()
    assert parse_output("codex", stdout).reply == "a b"


def test_codex_transient_error_cleared_and_empty_reply_ok() -> None:
    error = {"type": "error", "message": "Reconnecting... 1/5"}
    parsed = parse_output("codex", _codex(START, error, DONE))
    assert parsed.reply == "" and parsed.error_kind is None


def test_codex_cached_above_input_and_missing_counts() -> None:
    odd = {
        "type": "turn.completed",
        "usage": {"input_tokens": 5, "cached_input_tokens": 9},
    }
    usage = parse_output("codex", _codex(odd)).usage
    assert usage.input_tokens == 0 and usage.cache_read_tokens == 9
    assert usage.cache_write_tokens is None and usage.output_tokens is None


@pytest.mark.parametrize(
    ("events", "kind", "message"),
    [
        (
            [START, {"type": "turn.failed", "error": {"message": "quota hit"}}],
            "cli_reported_error",
            "quota hit",
        ),
        (
            [START, DONE, {"type": "error", "message": "late"}],
            "cli_reported_error",
            "late",
        ),
        ([START, MESSAGE], "invalid_output", "turn.completed"),
    ],
)
def test_codex_failures(events: list[dict[str, Any]], kind: str, message: str) -> None:
    parsed = parse_output("codex", _codex(*events))
    assert parsed.error_kind == kind and message in parsed.error_message
    assert parsed.session_id == "t-1"


@pytest.mark.parametrize("stdout", [b"", b"{bad\n", b'"text"\n'])
def test_codex_rejects_bad_output(stdout: bytes) -> None:
    assert parse_output("codex", stdout).error_kind == "invalid_output"


def _agy(**fields: Any) -> bytes:
    data = {
        "conversation_id": "c-1",
        "status": "SUCCESS",
        "response": "hi\n",
        "usage": {"input_tokens": 50, "output_tokens": 9, "cache_read_tokens": 3},
    }
    data.update(fields)
    return json.dumps(data).encode()


def test_agy_success() -> None:
    parsed = parse_output("agy", _agy())
    assert parsed.reply == "hi\n" and parsed.session_id == "c-1"
    assert parsed.usage == TokenUsage(50, 3, None, 9, None)
    assert parse_output("agy", _agy(response="")).reply == ""
    cached = _agy(
        usage={
            "input_tokens": 278,
            "output_tokens": 50,
            "cache_read_tokens": 30214,
            "total_tokens": 328,
        }
    )
    assert parse_output("agy", cached).usage == TokenUsage(278, 30214, None, 50, None)


@pytest.mark.parametrize(
    ("fields", "kind", "message"),
    [
        ({"finished_reason": "print_timeout"}, "timed_out", "print_timeout"),
        ({"error": "auth failed"}, "cli_reported_error", "auth failed"),
        ({"error": {"code": 7}}, "cli_reported_error", "code"),
        ({"finished_reason": "max_tokens"}, "cli_reported_error", "max_tokens"),
        ({"status": "ERROR"}, "cli_reported_error", "ERROR"),
        ({"status": None}, "cli_reported_error", "missing"),
        ({"response": None}, "invalid_output", "no response"),
    ],
)
def test_agy_failures(fields: dict[str, Any], kind: str, message: str) -> None:
    parsed = parse_output("agy", _agy(**fields))
    assert parsed.reply is None and parsed.error_kind == kind
    assert message in parsed.error_message


def test_lone_surrogates_are_replaced() -> None:
    parsed = parse_output(
        "claude", b'{"subtype":"success","is_error":false,"result":"a\\ud800"}'
    )
    assert parsed.reply == "a?"
    parsed.reply.encode("utf-8")
    bad_utf8 = b'{"subtype":"success","is_error":false,"result":"hi\xff"}'
    assert parse_output("claude", bad_utf8).error_kind == "invalid_output"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("abc-1", "abc-1"),
        ("sess.1", "sess.1"),
        ("a b", None),
        ("", None),
        (5, None),
        ("x" * 257, None),
        ("é", None),
        ("-flag", None),
        (".", None),
        (".hidden", None),
        ("a..b", None),
        ("a/b", None),
        ("a\\b", None),
    ],
)
def test_sanitize_session_id(raw: object, expected: str | None) -> None:
    assert sanitize_session_id(raw) == expected


def _agy_stream(*events: dict[str, Any], sep: str = "\n") -> bytes:
    return sep.join(json.dumps(e, ensure_ascii=False) for e in events).encode()


def test_agy_stream_json_sums_done_steps_and_context_tokens() -> None:
    # Cumulative result.usage (from earlier turns) must never replace per-turn steps.
    events = [
        {"event": "init", "conversation_id": "conv-1", "init": {"model": "m"}},
        {
            "event": "step_update",
            "step_update": {
                "step_index": 3,
                "state": "ACTIVE",
                "step_type": "agent_response",
                "text_delta": "hel",
                "usage": {"input_tokens": 999, "output_tokens": 999},
            },
        },
        {
            "event": "step_update",
            "step_update": {
                "step_index": 3,
                "state": "DONE",
                "step_type": "agent_response",
                "text_delta": "lo",
                "usage": {
                    "input_tokens": 100,
                    "cache_read_tokens": 2000,
                    "output_tokens": 12,
                },
            },
        },
        {
            "event": "step_update",
            "step_update": {
                "step_index": 4,
                "state": "DONE",
                "step_type": "checkpoint",
                "usage": {"input_tokens": 116, "output_tokens": 7},
            },
        },
        {
            "event": "step_update",
            "step_update": {
                "step_index": 5,
                "state": "DONE",
                "step_type": "agent_response",
                "usage": {
                    "input_tokens": 50,
                    "cache_read_tokens": 2112,
                    "output_tokens": 8,
                },
            },
        },
        {
            "event": "result",
            "result": {
                "conversation_id": "conv-1",
                "status": "SUCCESS",
                "response": "hello\u2028world",
                "usage": {
                    "input_tokens": 99999,
                    "cache_read_tokens": 88888,
                    "output_tokens": 77777,
                },
            },
        },
    ]
    parsed = parse_output("agy", _agy_stream(*events, sep="\r\n"))
    assert parsed.reply == "hello\u2028world" and parsed.error_kind is None
    assert parsed.session_id == "conv-1" and not parsed.invalid_session_id
    # Checkpoint usage is included in turn totals, while context_tokens tracks last agent_response.
    assert parsed.usage == TokenUsage(266, 4112, None, 27, 2162)


def test_agy_stream_json_dedups_step_index_and_handles_missing_cache() -> None:
    step = {
        "event": "step_update",
        "step_update": {
            "step_index": 2,
            "state": "DONE",
            "step_type": "agent_response",
            "usage": {"input_tokens": 40, "output_tokens": 5},
        },
    }
    res = {
        "event": "result",
        "result": {"status": "SUCCESS", "response": "ok"},
    }
    parsed = parse_output(
        "agy", _agy_stream({"event": "init", "conversation_id": "c-2"}, step, step, res)
    )
    assert parsed.reply == "ok" and parsed.session_id == "c-2"
    assert parsed.usage == TokenUsage(40, None, None, 5, 40)


def test_agy_stream_json_zero_steps_ignores_cumulative_result_usage() -> None:
    events = [
        {
            "event": "result",
            "result": {
                "conversation_id": "conv-1",
                "status": "ERROR",
                "response": "",
                "error": 'conversation "conv-1" not found',
                "usage": {"input_tokens": 5000, "output_tokens": 50},
                "finished_reason": "error",
            },
        }
    ]
    parsed = parse_output("agy", _agy_stream(*events))
    assert parsed.error_kind == "cli_reported_error"
    assert parsed.usage == TokenUsage()
    assert parsed.session_id == "conv-1"


def test_agy_stream_json_failures_and_print_timeout() -> None:
    step = {
        "event": "step_update",
        "step_update": {
            "step_index": 2,
            "state": "DONE",
            "step_type": "agent_response",
            "usage": {"input_tokens": 10, "cache_read_tokens": 5, "output_tokens": 2},
        },
    }
    timeout_res = {
        "event": "result",
        "result": {
            "conversation_id": "c-to",
            "status": "ERROR",
            "response": "",
            "error": "",
            "finished_reason": "print_timeout",
        },
    }
    parsed = parse_output("agy", _agy_stream(step, timeout_res))
    assert parsed.error_kind == "timed_out" and parsed.session_id == "c-to"
    assert parsed.usage == TokenUsage(10, 5, None, 2, 15)

    err_only = parse_output(
        "agy",
        _agy_stream(
            {"event": "init", "conversation_id": "c-e"},
            {"event": "error", "message": "boom"},
        ),
    )
    assert err_only.error_kind == "cli_reported_error" and err_only.session_id == "c-e"

    no_res = parse_output(
        "agy", _agy_stream({"event": "init", "conversation_id": "c-n"})
    )
    assert no_res.error_kind == "invalid_output" and "result" in no_res.error_message

    bad_sid = parse_output(
        "agy",
        _agy_stream(
            {
                "event": "result",
                "result": {
                    "conversation_id": "../evil",
                    "status": "SUCCESS",
                    "response": "ok",
                },
            }
        ),
    )
    assert bad_sid.session_id is None and bad_sid.invalid_session_id

    # Empty string conversation_id in result must not clobber a valid init conversation_id.
    empty_res_sid = parse_output(
        "agy",
        _agy_stream(
            {"event": "init", "conversation_id": "c-keep"},
            {
                "event": "result",
                "result": {
                    "conversation_id": "",
                    "status": "ERROR",
                    "error": "transient",
                },
            },
        ),
    )
    assert empty_res_sid.session_id == "c-keep" and not empty_res_sid.invalid_session_id
