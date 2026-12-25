from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from fake_t3 import serve_t3

from agentkit._source_hash import (
    format_file_source_locator,
    header_hash8_bytes,
    parse_source_locator,
)
from agentkit.agent import (
    FileSessionTarget,
    iter_native_transcripts,
    resolve_session_source_excerpt,
)
from agentkit.agent._proc import ProcOutcome
from agentkit.agent._session_stream_file import iter_transcript_paths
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


def test_wildcard_rejects_intermediate_symlinks_while_explicit_symlink_root_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = _write(
        tmp_path / "outside" / "claude" / "projects" / "p" / f"{UID}.jsonl",
        '{"role":"user","content":"outside-hdr"}\n'
        '{"role":"assistant","content":"outside-secret"}\n',
    )
    containers = tmp_path / ".agent-containers"
    containers.mkdir()
    (containers / "evil-link").symlink_to(tmp_path / "outside")
    monkeypatch.setenv("HOME", str(tmp_path))

    outside_loc = _locator(outside.read_text(encoding="utf-8"), 2, session_id=UID)
    res_blocked = resolve_source(
        outside_loc, transcript_roots=default_transcript_roots()
    )
    assert res_blocked.verified is False
    assert res_blocked.reason == "source_not_found"

    explicit_dir = tmp_path / "real-root"
    explicit_file = _write(
        explicit_dir / f"{UID_SUB}.jsonl",
        '{"role":"user","content":"sym-root-hdr"}\n'
        '{"role":"assistant","content":"sym-root-rule"}\n',
    )
    sym_root = tmp_path / "linked-root"
    sym_root.symlink_to(explicit_dir)

    explicit_loc = _locator(
        explicit_file.read_text(encoding="utf-8"), 2, session_id=UID_SUB
    )
    res_explicit = resolve_source(explicit_loc, transcript_roots=(sym_root,))
    assert res_explicit.verified is True
    assert res_explicit.excerpt == '{"role":"assistant","content":"sym-root-rule"}'

    orig_stat = os.stat

    def _deny_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if str(path) == str(tmp_path / "denied-root"):
            raise PermissionError("denied")
        return orig_stat(path, *args, **kwargs)

    monkeypatch.setattr("agentkit.agent._session_stream_file.os.stat", _deny_stat)
    res_with_denied = resolve_source(
        explicit_loc, transcript_roots=(tmp_path / "denied-root", sym_root)
    )
    assert res_with_denied.verified is True


def test_wildcard_root_follows_a_link_that_it_names(tmp_path: Path) -> None:
    text = '{"role":"user","content":"hdr"}\n{"role":"assistant","content":"rule"}\n'
    transcript = _write(tmp_path / "disk" / UID / "transcript_full.jsonl", text)
    (tmp_path / "brain").symlink_to(tmp_path / "disk")
    root = tmp_path / "brain" / "*" / transcript.name
    assert list(iter_transcript_paths([root])) == [
        tmp_path / "brain" / UID / transcript.name
    ]


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_scan_continues_past_a_folder_without_access(tmp_path: Path) -> None:
    locked = _write(tmp_path / "a-locked" / "x.jsonl", "{}\n").parent
    found = _write(tmp_path / "b" / "x.jsonl", "{}\n")
    locked.chmod(0o400)
    try:
        assert found in list(iter_transcript_paths([tmp_path]))
        assert list(iter_transcript_paths([tmp_path / "*" / "x.jsonl"])) == [found]
        assert list(iter_transcript_paths([locked / "*"])) == []
    finally:
        locked.chmod(0o700)


def test_only_a_file_in_its_project_folder_is_a_claude_session(tmp_path: Path) -> None:
    projects = tmp_path / ".claude" / "projects"
    main = _write(projects / "p" / f"{UID}.jsonl", "{}\n")
    for folder in ("tool-results", "subagents"):
        _write(projects / "p" / UID / folder / f"{UID_SUB}.jsonl", "{}\n")
    _write(projects / f"{UID_SUB}.jsonl", "{}\n")
    assert list(iter_native_transcripts([projects])) == [("claude", UID, main)]


def test_a_linked_projects_folder_can_have_another_name(tmp_path: Path) -> None:
    history = tmp_path / "disk" / "claude" / "history"
    main = _write(history / "p" / f"{UID}.jsonl", "{}\n")
    nested = history / "p" / UID / "tool-results" / f"{UID_SUB}.jsonl"
    _write(nested, "{}\n")
    assert list(iter_native_transcripts([main])) == [("claude", UID, main)]
    assert list(iter_native_transcripts([nested])) == []


def test_linked_claude_projects_under_unrelated_projects_or_uuid_volume(
    tmp_path: Path,
) -> None:
    under_projects = tmp_path / "data" / "projects" / "claude" / "history"
    main_under_projects = _write(under_projects / "p" / f"{UID}.jsonl", "{}\n")
    nested_under_projects = _write(
        under_projects / "p" / UID / "subagents" / f"{UID_SUB}.jsonl", "{}\n"
    )
    assert list(iter_native_transcripts([main_under_projects])) == [
        ("claude", UID, main_under_projects)
    ]
    assert list(iter_native_transcripts([nested_under_projects])) == []

    vol_uuid = "cccc3333-3333-4333-8333-333333333333"
    under_uuid = tmp_path / "media" / "user" / vol_uuid / "claude" / "history"
    main_under_uuid = _write(under_uuid / "p" / f"{UID}.jsonl", "{}\n")
    nested_under_uuid = _write(
        under_uuid / "p" / UID / "tool-results" / f"{UID_SUB}.jsonl", "{}\n"
    )
    assert list(iter_native_transcripts([main_under_uuid])) == [
        ("claude", UID, main_under_uuid)
    ]
    assert list(iter_native_transcripts([nested_under_uuid])) == []

    nested_projects = tmp_path / "claude" / vol_uuid / "projects"
    main_nested_projects = _write(nested_projects / "p" / f"{UID}.jsonl", "{}\n")
    stray_nested_projects = _write(nested_projects / f"{UID_SUB}.jsonl", "{}\n")
    deep_nested_projects = _write(
        nested_projects / "p" / "notes" / f"{UID_SUB}.jsonl", "{}\n"
    )
    assert list(iter_native_transcripts([nested_projects])) == [
        ("claude", UID, main_nested_projects)
    ]
    assert (
        list(iter_native_transcripts([stray_nested_projects, deep_nested_projects]))
        == []
    )


def test_range_over_an_unfinished_item_with_more_pages_is_unfinalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = {
        "thread": {"threadId": "thr-long"},
        "items": [
            {
                "position": position,
                "itemId": f"i-{position}",
                "kind": "assistant",
                "text": f"Part {position}.",
                "status": "completed",
                "finalized": position == 0,
            }
            for position in range(2)
        ],
        "hasMore": True,
    }
    serve_t3(
        monkeypatch,
        lambda _cmd: ProcOutcome(0, json.dumps(page).encode(), b"", False, False),
    )
    resolved = resolve_session_source_excerpt(
        parse_source_locator("t3:thr-long#pos:0-5#sha:000000000000")
    )
    assert resolved.found is False
    assert resolved.reason == "source_unfinalized"
