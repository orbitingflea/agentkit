"""Unit tests for allow_read_files() and sanitize_prompt()."""

from __future__ import annotations

from agentkit.helper import _agent, _config


def test_allow_read_files_and_sanitize_prompt() -> None:
    assert _config.allow_read_files({"workspace": "empty"}) is False
    assert _config.allow_read_files({"workspace": "empty", "read_files": True}) is False
    assert _config.allow_read_files({"workspace": "transcript"}) is True
    assert (
        _config.allow_read_files({"workspace": "transcript", "read_files": True})
        is True
    )
    assert (
        _config.allow_read_files({"workspace": "transcript", "read_files": False})
        is False
    )
    for bad in ("true", 1, 0, None, []):
        assert (
            _config.allow_read_files({"workspace": "transcript", "read_files": bad})
            is False
        )

    assert (
        _agent.sanitize_prompt("ok \x00 \ud800 \udfff café")
        == "ok \ufffd \ufffd \ufffd café"
    )
    assert _agent.sanitize_prompt("plain text\nline 2") == "plain text\nline 2"
