"""Regression tests for secret scrubbing edge cases (#299, #364)."""

from __future__ import annotations

import json

from agentkit.memory._runners import _scrub_secret_text


def test_299_364_secret_scrub_unquoted_quoted_and_escaped_boundaries() -> None:
    """Unquoted, quoted, and JSON-escaped secrets with special chars and escaped quotes are masked."""
    pw = r"ab\cd}ef]gh123456"
    unquoted = _scrub_secret_text(f"password={pw} ok=1")
    assert pw not in unquoted
    assert r"\cd}ef]" not in unquoted
    assert "ok=1" in unquoted

    pw_quoted = r"ab\\cd}ef]gh123456"
    json_quoted = _scrub_secret_text(f'{{"password": "{pw_quoted}", "next": "keep"}}')
    assert json_quoted == '{"[REDACTED_SECRET], "next": "keep"}'

    escaped_json = _scrub_secret_text(
        r"{\"api_key\": \"xy\\zz}ww]987654\", \"ok\": true}"
    )
    assert escaped_json == r"{\"[REDACTED_SECRET], \"ok\": true}"
    assert _scrub_secret_text("[token=secret1234567890]") == "[[REDACTED_SECRET]]"

    # #364: escaped quotes inside quoted and JSON-escaped-quoted values are masked cleanly.
    escaped_in_quoted = _scrub_secret_text(
        r'{"api_key": "abc\"def12345678", "ok": true}'
    )
    assert "abc" not in escaped_in_quoted and "def12345678" not in escaped_in_quoted
    assert '"ok": true' in escaped_in_quoted

    trailing_bs_quoted = _scrub_secret_text(r'{"api_key": "secret12345678\\", "ok": 1}')
    assert "secret12345678" not in trailing_bs_quoted
    assert '"ok": 1' in trailing_bs_quoted

    outer_escaped_inner_quote = json.dumps(r'{"api_key":"abc\"def12345678","ok":1}')
    scrubbed_outer = _scrub_secret_text(outer_escaped_inner_quote)
    assert "abc" not in scrubbed_outer and "def12345678" not in scrubbed_outer
    assert r"\"ok\":1" in scrubbed_outer

    outer_escaped_trailing_bs = json.dumps(r'{"api_key":"secret12345678\\","ok":1}')
    scrubbed_bs = _scrub_secret_text(outer_escaped_trailing_bs)
    assert "secret12345678" not in scrubbed_bs
    assert r"\"ok\":1" in scrubbed_bs

    quoted_clean = _scrub_secret_text('password="my_secret_value_123" next')
    assert quoted_clean == "[REDACTED_SECRET] next"

    quoted_with_space = _scrub_secret_text('password: "longsecretvalue123 more"')
    assert "longsecretvalue123" not in quoted_with_space

    single_with_space = _scrub_secret_text("api_key='ab cdefghijklmnopqrs'")
    assert "cdefghijklmnopqrs" not in single_with_space

    unterminated = _scrub_secret_text('password="abcdefghijklmnopq')
    assert "abcdefghijklmnopq" not in unterminated

    url_creds = _scrub_secret_text("https://user:supersecretpass@example.com/path")
    assert url_creds == "https://user:[REDACTED_SECRET]@example.com/path"

    short_ok = _scrub_secret_text("password=short ok=1")
    assert short_ok == "password=short ok=1"
    short_quoted_ok = _scrub_secret_text('password="short" other="keep_this_value_123"')
    assert short_quoted_ok == 'password="short" other="keep_this_value_123"'
