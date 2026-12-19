from __future__ import annotations

import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest

from agentkit.task import helper_plugin


class _LegacyCursor(NamedTuple):
    path: Path
    total_lines: int
    size_bytes: int
    last_seen_line: int


class _Cursor(NamedTuple):
    path: Path
    total_lines: int
    size_bytes: int
    last_seen_line: int
    committed_line: int = 0
    delta: Any = ""


class _Ctx(NamedTuple):
    events: tuple[Mapping[str, Any], ...]
    cursor: _Cursor | _LegacyCursor | None
    options: Mapping[str, Any]


def _event(**overrides: Any) -> dict[str, Any]:
    return {
        "event": "Stop",
        "agent": "claude",
        "launch": "t3-thread",
        "session_id": "s-agentkit-task",
        "cwd": "/work",
        "t3_thread_id": "th-at",
        **overrides,
    }


def test_plugin_contract_and_zero_agentkit_helper_import() -> None:
    assert "agentkit-helper" not in sys.modules
    plugin = helper_plugin.PLUGIN
    assert plugin.preamble is helper_plugin.preamble
    assert plugin.prompt is helper_plugin.prompt
    assert plugin.handle is helper_plugin.handle
    assert plugin.mcp_tools == (
        "agentkit-task/list_tasks",
        "agentkit-task/show_task",
        "agentkit-task/update_task_state",
    )


def test_preamble_language_default_and_override() -> None:
    default_ctx = _Ctx((_event(),), None, {})
    default_text = helper_plugin.PLUGIN.preamble(default_ctx)
    assert "in the user's language" in default_text
    assert "include_done: true" in default_text
    assert "Read" not in default_text
    assert "start_line" not in default_text
    assert "limit <= 25" not in default_text
    assert "recent_activity" in default_text
    assert "last_assistant_message" in default_text
    assert "clear_status: true" in default_text
    assert "expected_revision" in default_text
    assert "expected_updated_at" not in default_text
    assert "thread_key" in default_text
    assert "t3_thread_id" in default_text
    assert "stale status" in default_text
    assert '{"nudge": null}' in default_text
    assert '{"nudge": "missing_card"}' in default_text
    assert '{"nudge": "stale_card"}' in default_text

    blank_ctx = _Ctx((_event(),), None, {"language": "   "})
    assert helper_plugin.PLUGIN.preamble(blank_ctx) == default_text

    zh_ctx = _Ctx((_event(),), None, {"language": "Simplified Chinese"})
    zh_text = helper_plugin.PLUGIN.preamble(zh_ctx)
    assert "in Simplified Chinese" in zh_text
    assert "the user's language" not in zh_text
    assert "expected_revision" in zh_text


def test_preamble_query_order_multi_card_and_status_boundary_rules() -> None:
    text = helper_plugin.PLUGIN.preamble(_Ctx((_event(),), None, {}))
    lower = text.lower()
    assert "include_done: false" in text
    assert "never call unfiltered list_tasks with include_done: true" in lower
    assert "without body" in lower
    assert "every open card" in lower
    assert "not only the newest card" in lower
    assert "superseded" in lower and "newer card" in lower
    assert 'never state: "in_progress"' in lower
    assert text.index("thread_key") < text.index("include_done: false")


def test_prompt_skips_delta_fallback_and_clipping(tmp_path: Path) -> None:
    tx = tmp_path / "s.jsonl"
    tx.write_text("{}\n" * 30, encoding="utf-8")
    plugin = helper_plugin.PLUGIN

    # Skips: no events, stop_hook_active, or both delta and last_assistant_message empty.
    assert plugin.prompt(_Ctx((), _Cursor(tx, 30, 90, 0, 30, "User: hi"), {})) is None
    assert (
        plugin.prompt(
            _Ctx(
                (_event(stop_hook_active=True, last_assistant_message="Done"),),
                _Cursor(tx, 30, 90, 0, 30, "User: hi"),
                {},
            )
        )
        is None
    )
    assert plugin.prompt(_Ctx((_event(),), None, {})) is None
    assert plugin.prompt(_Ctx((_event(),), _LegacyCursor(tx, 30, 90, 0), {})) is None
    assert plugin.prompt(_Ctx((_event(),), _Cursor(tx, 0, 0, 0, 0, ""), {})) is None
    assert (
        plugin.prompt(
            _Ctx(
                (_event(last_assistant_message="   \n\t "),),
                _Cursor(tx, 30, 90, 0, 30, " \n "),
                {},
            )
        )
        is None
    )
    assert plugin.prompt(_Ctx((_event(),), _Cursor(tx, 30, 90, 0, 30, 123), {})) is None

    # Cursor None or total_lines == 0 still emits when last_assistant_message is present.
    for cursor in (
        None,
        _LegacyCursor(tx, 0, 0, 0),
        _Cursor(tx, 0, 0, 0, 0, ""),
        _Cursor(tx, 0, 0, 0, 0, ["not", "a", "str"]),
    ):
        text = plugin.prompt(
            _Ctx((_event(last_assistant_message="Finished task."),), cursor, {})
        )
        assert text is not None
        assert "recent_activity:\n(none)\n" in text
        assert "last_assistant_message:\nFinished task.\n" in text
        for dropped in (
            "transcript_path=",
            "total_lines=",
            "size_bytes=",
            "last_seen_line=",
            "start_line=",
        ):
            assert dropped not in text

    # Delta present with empty or long whitespace-only last_assistant_message.
    for blank_msg in ("", " " * 900):
        delta_only = plugin.prompt(
            _Ctx(
                (_event(t3_thread_id=None, last_assistant_message=blank_msg),),
                _Cursor(tx, 0, 0, 0, 0, "  User: build {x}\nAssistant: running  \n"),
                {},
            )
        )
        assert delta_only is not None
        assert "thread_key=\n" in delta_only
        assert "t3_thread_id=\n" in delta_only
        assert "recent_activity:\nUser: build {x}\nAssistant: running\n" in delta_only
        assert delta_only.endswith("last_assistant_message:\n\n")

    # Exact 800-char last_assistant_message stays unclipped.
    exact_800 = "H" * 400 + "T" * 400
    exact_prompt = plugin.prompt(
        _Ctx(
            (_event(last_assistant_message=exact_800),),
            _Cursor(tx, 10, 30, 0, 10, "User: check"),
            {},
        )
    )
    assert exact_prompt is not None
    exact_msg = exact_prompt.split("last_assistant_message:\n", 1)[1].removesuffix("\n")
    assert exact_msg == exact_800
    assert len(exact_msg) == 800

    # Over-800-char message keeps first 395 + "\n...\n" + last 400 (total 800).
    long_msg = "{" + "H" * 394 + "M" * 50 + "T" * 399 + "}"
    clipped_prompt = plugin.prompt(
        _Ctx(
            (_event(last_assistant_message=long_msg),),
            _Cursor(tx, 10, 30, 0, 10, "User: check"),
            {},
        )
    )
    assert clipped_prompt is not None
    clipped_msg = clipped_prompt.split("last_assistant_message:\n", 1)[1].removesuffix(
        "\n"
    )
    assert clipped_msg == "{" + "H" * 394 + "\n...\n" + "T" * 399 + "}"
    assert len(clipped_msg) == 800
    assert "M" not in clipped_msg


def test_prompt_thread_key_cmd_resolution_and_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tx = tmp_path / "s.jsonl"
    tx.write_text("{}\n" * 5, encoding="utf-8")
    cursor = _Cursor(tx, 5, 15, 0, 5, "User: hi")
    plugin = helper_plugin.PLUGIN

    ok_cmd = [
        sys.executable,
        "-c",
        "import sys; print('chat:' + sys.argv[1])",
        "{thread_id}",
    ]
    text = plugin.prompt(_Ctx((_event(),), cursor, {"thread_key_cmd": ok_cmd}))
    assert text is not None
    assert "thread_key=chat:th-at\n" in text
    assert "t3_thread_id=th-at\n" in text

    # Empty t3_thread_id skips placeholder lookup without spawning a process.
    no_tid = plugin.prompt(
        _Ctx((_event(t3_thread_id=""),), cursor, {"thread_key_cmd": ok_cmd})
    )
    assert no_tid is not None
    assert "thread_key=\n" in no_tid

    # Non-zero exit, multi-line stdout, empty stdout, invalid config, missing binary.
    for bad_opts in (
        {"thread_key_cmd": [sys.executable, "-c", "import sys; sys.exit(1)"]},
        {"thread_key_cmd": [sys.executable, "-c", "print('a\\nb')"]},
        {"thread_key_cmd": [sys.executable, "-c", "print('   ')"]},
        {"thread_key_cmd": "/nonexistent/binary"},
        {"thread_key_cmd": []},
        {"thread_key_cmd": [""]},
        {"thread_key_cmd": [123]},
        {"thread_key_cmd": ["/nonexistent/agentkit-task-missing-cmd"]},
    ):
        out = plugin.prompt(_Ctx((_event(),), cursor, bad_opts))
        assert out is not None
        assert "thread_key=\n" in out
        assert "t3_thread_id=th-at\n" in out

    # Non-UTF-8 stdout is decoded safely with replacement instead of raising.
    bad_utf8_cmd = [
        sys.executable,
        "-c",
        "import sys; sys.stdout.buffer.write(b'ok\\xff\\n')",
    ]
    out_utf8 = plugin.prompt(
        _Ctx((_event(),), cursor, {"thread_key_cmd": bad_utf8_cmd})
    )
    assert out_utf8 is not None
    assert "thread_key=ok\ufffd\n" in out_utf8

    # Subprocess timeout is swallowed cleanly.
    def _timeout(*_args: Any, **_kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=["stub"], timeout=2.0)

    monkeypatch.setattr(subprocess, "run", _timeout)
    out_to = plugin.prompt(_Ctx((_event(),), cursor, {"thread_key_cmd": ok_cmd}))
    assert out_to is not None
    assert "thread_key=\n" in out_to


def test_handle_strict_json_and_numeric_timing_validation(tmp_path: Path) -> None:
    tx = tmp_path / "s.jsonl"
    plugin = helper_plugin.PLUGIN
    default_ctx = _Ctx((_event(),), _Cursor(tx, 30, 90, 0), {})

    for ignored_reply in (
        None,
        123,
        '{"nudge": null}',
        '{"nudge": ""}',
        '{"nudge": 42}',
        '{"nudge": "invented"}',
        '["missing_card"]',
        'Checked "nudge": "missing_card" earlier.\n{"nudge": null}',
        'Done.\n```json\n{"nudge": "stale_card"}\n```',
        '{"outer": {"nudge": "missing_card"}, "nudge": null}',
    ):
        assert plugin.handle(default_ctx, SimpleNamespace(reply=ignored_reply)) == ()

    missing_posts = plugin.handle(
        default_ctx, SimpleNamespace(reply='  {"nudge": "missing_card"} \n')
    )
    assert len(missing_posts) == 1
    assert missing_posts[0].key == "missing_card"
    assert missing_posts[0].cooldown_s == 1800.0
    assert missing_posts[0].wake_after_s is None
    assert "task card" in missing_posts[0].text.lower()

    custom_ctx = _Ctx(
        (_event(),),
        _Cursor(tx, 30, 90, 0),
        {
            "nudge_cooldown_s": 900,
            "wake_after_s": 604800,
            "nudges": {"missing_card": "Custom missing card nudge."},
        },
    )
    overridden = plugin.handle(
        custom_ctx, SimpleNamespace(reply='{"nudge": "missing_card"}')
    )
    assert len(overridden) == 1
    assert overridden[0].text == "Custom missing card nudge."
    assert overridden[0].cooldown_s == 900.0
    assert overridden[0].wake_after_s == 604800.0

    # Invalid numeric timings fall back safely to defaults (1800.0 and None).
    for bad_val in (
        True,
        False,
        "900",
        -1.0,
        float("nan"),
        float("inf"),
        10**400,
    ):
        bad_ctx = _Ctx(
            (_event(),),
            _Cursor(tx, 30, 90, 0),
            {"nudge_cooldown_s": bad_val, "wake_after_s": bad_val},
        )
        (post,) = plugin.handle(
            bad_ctx, SimpleNamespace(reply='{"nudge": "stale_card"}')
        )
        assert post.cooldown_s == 1800.0
        assert post.wake_after_s is None

    over_wake_ctx = _Ctx(
        (_event(),),
        _Cursor(tx, 30, 90, 0),
        {"wake_after_s": 604800.1},
    )
    (post_over,) = plugin.handle(
        over_wake_ctx, SimpleNamespace(reply='{"nudge": "stale_card"}')
    )
    assert post_over.wake_after_s is None

    disabled_ctx = _Ctx(
        (_event(),),
        _Cursor(tx, 30, 90, 0),
        {"nudges": {"missing_card": ""}},
    )
    assert (
        plugin.handle(disabled_ctx, SimpleNamespace(reply='{"nudge": "missing_card"}'))
        == ()
    )
    valid_ctx = _Ctx((_event(),), _Cursor(tx, 30, 90, 0), {})
    assert (
        plugin.handle(
            valid_ctx,
            SimpleNamespace(reply='{"nudge": "missing_card", "extra": NaN}'),
        )
        == ()
    )
    deep_reply = "[" * 3000 + '{"nudge": "missing_card"}' + "]" * 2999
    assert plugin.handle(valid_ctx, SimpleNamespace(reply=deep_reply)) == ()

    unicode_sep_cmd = [
        sys.executable,
        "-c",
        "import sys; sys.stdout.write('key1\\u2028key2\\n')",
    ]
    sep_ctx = _Ctx(
        (_event(t3_thread_id="t3-sep"),),
        _Cursor(tx, 30, 90, 0, 30, "User: hi"),
        {"thread_key_cmd": unicode_sep_cmd},
    )
    sep_prompt = plugin.prompt(sep_ctx)
    assert sep_prompt is not None and "key1" not in sep_prompt

    nbsp_cmd = [
        sys.executable,
        "-c",
        "import sys; sys.stdout.write('\\u00a0thread-nbsp\\u00a0\\n')",
    ]
    nbsp_ctx = _Ctx(
        (_event(t3_thread_id="t3-nbsp"),),
        _Cursor(tx, 30, 90, 0, 30, "User: hi"),
        {"thread_key_cmd": nbsp_cmd},
    )
    nbsp_prompt = plugin.prompt(nbsp_ctx)
    assert nbsp_prompt is not None and "thread_key=thread-nbsp\n" in nbsp_prompt

    only_nbsp_cmd = [
        sys.executable,
        "-c",
        "import sys; sys.stdout.write('\\u00a0\\n')",
    ]
    only_nbsp_ctx = _Ctx(
        (_event(t3_thread_id="t3-only-nbsp"),),
        _Cursor(tx, 30, 90, 0, 30, "User: hi"),
        {"thread_key_cmd": only_nbsp_cmd},
    )
    only_nbsp_prompt = plugin.prompt(only_nbsp_ctx)
    assert only_nbsp_prompt is not None and "thread_key=\n" in only_nbsp_prompt

    outer_nl_cmd = [
        sys.executable,
        "-c",
        "import sys; sys.stdout.write('\\n  bridge-key  \\n')",
    ]
    outer_nl_ctx = _Ctx(
        (_event(t3_thread_id="t3-outer-nl"),),
        _Cursor(tx, 30, 90, 0, 30, "User: hi"),
        {"thread_key_cmd": outer_nl_cmd},
    )
    outer_nl_prompt = plugin.prompt(outer_nl_ctx)
    assert outer_nl_prompt is not None and "thread_key=bridge-key\n" in outer_nl_prompt
