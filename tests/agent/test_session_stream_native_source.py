from __future__ import annotations

from pathlib import Path

import pytest

from agentkit._source_hash import format_file_source_locator, header_hash8_bytes
from agentkit.agent import FileSessionTarget
from agentkit.memory import DEFAULT_TRANSCRIPT_ROOTS, resolve_source
from agentkit.memory._config import default_transcript_roots

UID = "aaaa1111-1111-4111-8111-111111111111"
UID_SUB = "bbbb2222-2222-4222-8222-222222222222"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _locator(raw: str, line: int, *, session_id: str | None) -> str:
    data = raw.encode("utf-8")
    return format_file_source_locator(
        header_hash8_bytes(data),
        line,
        line,
        raw.splitlines()[line - 1],
        session_id=session_id,
    )


def test_default_transcript_roots_cover_cli_and_container_providers() -> None:
    expected = {
        "~/.claude/projects",
        "~/.codex/sessions",
        "~/.gemini/antigravity-cli/brain/*/.system_generated/logs/transcript_full.jsonl",
        "~/.agent-containers/*/claude/projects",
        "~/.agent-containers/*/codex/sessions",
        "~/.agent-containers/*/gemini/antigravity-cli/brain/*/.system_generated/logs/transcript_full.jsonl",
    }
    assert expected <= set(DEFAULT_TRANSCRIPT_ROOTS)


@pytest.mark.parametrize("bracket_tag", ["plain", "x[0]"])
def test_default_roots_resolve_containers_and_antigravity_without_chunk_collisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bracket_tag: str
) -> None:
    home = tmp_path / f"home-{bracket_tag}"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))

    claude_main = _write(
        home
        / ".agent-containers"
        / "c-claude"
        / "claude"
        / "projects"
        / "proj-a"
        / f"{UID}.jsonl",
        '{"type":"user","message":{"role":"user","content":"claude-hdr"}}\n'
        '{"type":"assistant","message":{"role":"assistant","content":"claude-rule"}}\n',
    )
    claude_sub = _write(
        home
        / ".agent-containers"
        / "c-claude"
        / "claude"
        / "projects"
        / "proj-a"
        / UID
        / "subagents"
        / "agent-s1.jsonl",
        '{"type":"user","message":{"role":"user","content":"sub-hdr"}}\n'
        '{"type":"assistant","message":{"role":"assistant","content":"sub-rule"}}\n',
    )
    codex_file = _write(
        home
        / ".agent-containers"
        / "c-codex"
        / "codex"
        / "sessions"
        / "2026"
        / "12"
        / "20"
        / f"rollout-2026-12-20-{UID_SUB}.jsonl",
        '{"type":"response_item","payload":{"type":"message","role":"user","content":"codex-hdr"}}\n'
        '{"type":"response_item","payload":{"type":"message","role":"assistant","content":"codex-rule"}}\n',
    )

    agy_header = '{"type":"USER_INPUT","content":"' + ("A" * 4096) + '"}\n'
    agy_full_text = agy_header + '{"type":"PLANNER_RESPONSE","content":"full-rule"}\n'
    agy_logs = (
        home
        / ".agent-containers"
        / "c-agy"
        / "gemini"
        / "antigravity-cli"
        / "brain"
        / UID
        / ".system_generated"
        / "logs"
    )
    agy_full = _write(agy_logs / "transcript_full.jsonl", agy_full_text)
    _write(
        agy_logs / "chunks" / "transcript_full" / "00000000.jsonl",
        agy_header + '{"type":"PLANNER_RESPONSE","content":"chunk-diverged"}\n',
    )
    _write(
        agy_logs / "transcript.jsonl",
        agy_header + '{"type":"PLANNER_RESPONSE","content":"compact-diverged"}\n',
    )
    _write(
        home / ".agent-containers" / "c-claude" / "claude" / "debug" / "noise.jsonl",
        agy_header + '{"type":"PLANNER_RESPONSE","content":"debug-noise"}\n',
    )

    cli_agy_text = (
        '{"type":"USER_INPUT","content":"cli-hdr"}\n'
        '{"type":"PLANNER_RESPONSE","content":"cli-agy-rule"}\n'
    )
    cli_agy = _write(
        home
        / ".gemini"
        / "antigravity-cli"
        / "brain"
        / UID_SUB
        / ".system_generated"
        / "logs"
        / "transcript_full.jsonl",
        cli_agy_text,
    )

    roots = default_transcript_roots()
    for path, sid in (
        (claude_main, UID),
        (claude_sub, UID),
        (codex_file, UID_SUB),
        (agy_full, UID),
        (cli_agy, UID_SUB),
    ):
        batch = FileSessionTarget.from_input(path).read()
        assert batch is not None
        excerpt = batch.source_excerpt(2, 2)
        assert excerpt is not None
        loc = batch.source_locator(2, 2, excerpt, session_id=sid)
        res = resolve_source(loc, transcript_roots=roots)
        assert res.verified is True
        assert res.resolved_path == str(path)
        assert res.excerpt == excerpt

    file_loc = _locator(agy_full_text, 2, session_id=None)
    res_file = resolve_source(file_loc, transcript_roots=roots)
    assert res_file.verified is True
    assert res_file.resolved_path == str(agy_full)
