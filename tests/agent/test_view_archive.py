"""Tests for external transcript archive fallback in read_session_view and agentkit view."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

import agentkit.agent
from agentkit.agent import _view
from agentkit.agent._cli import main
from agentkit.agent._proc import ProcOutcome
from agentkit.agent._view_archive_config import (
    ARCHIVE_DIR_ENV,
    ARCHIVE_INDEX_ENV,
    resolve_archive_config,
)

UID_AGY = "1391afe8-5f08-4e11-88a0-c664cd843f09"
UID_CLAUDE = "01b6a754-1501-4d8c-8882-15d200b47d2f"
UID_CODEX = "01a233c8-d6aa-7f12-80ac-58dace33097a"


def _jsonl(rows: list[Any]) -> bytes:
    return ("\n".join(json.dumps(row) for row in rows) + "\n").encode("utf-8")


def _agy(prompt: str, reply: str) -> bytes:
    return _jsonl(
        [
            {"step_index": 0, "type": "USER_INPUT", "content": prompt},
            {"step_index": 1, "type": "PLANNER_RESPONSE", "content": reply},
        ]
    )


def _claude(prompt: str, reply: str) -> bytes:
    return _jsonl(
        [
            {"type": "user", "message": {"role": "user", "content": prompt}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": reply}],
                },
            },
        ]
    )


def _codex(prompt: str, reply: str) -> bytes:
    return _jsonl(
        [
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": prompt}],
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": reply}],
                },
            },
        ]
    )


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _row(
    rk: str,
    prov: str,
    uid: str,
    rel: str,
    *,
    state: str = "unlinked",
    mtime: str = "2026-12-01T00:00:00Z",
) -> str:
    return f"{rk}\t{prov}\t{uid}\tworker\t{state}\t{rel}\t10\t{mtime}"


def _write_config(home: Path, payload: object) -> Path:
    cfg = home / ".agentkit" / "config.json"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(json.dumps(payload), encoding="utf-8")
    return cfg


def _outcome(rc: int, stdout: str = "", stderr: str = "") -> ProcOutcome:
    return ProcOutcome(
        returncode=rc,
        stdout=stdout.encode("utf-8"),
        stderr=stderr.encode("utf-8"),
        timed_out=False,
        memory_exceeded=False,
    )


def test_archive_config_defaults_unset_and_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    empty = resolve_archive_config()
    assert (
        empty.archive_dir is None and empty.archive_index is None and not empty.enabled
    )

    _write_config(
        tmp_path,
        {"transcriptArchive": {"dir": "~/arc-root", "index": "~/state/idx.tsv"}},
    )
    from_cfg = resolve_archive_config()
    assert from_cfg.archive_dir == tmp_path / "arc-root"
    assert from_cfg.archive_index == tmp_path / "state" / "idx.tsv"

    monkeypatch.setenv(ARCHIVE_DIR_ENV, str(tmp_path / "env-arc"))
    from_env_dir = resolve_archive_config()
    assert from_env_dir.archive_dir == tmp_path / "env-arc"
    assert from_env_dir.archive_index is None

    monkeypatch.setenv(ARCHIVE_INDEX_ENV, str(tmp_path / "env-idx.tsv"))
    from_env_both = resolve_archive_config()
    assert from_env_both.archive_dir == tmp_path / "env-arc"
    assert from_env_both.archive_index == tmp_path / "env-idx.tsv"

    from_explicit = resolve_archive_config(
        archive_dir=tmp_path / "flag-arc", archive_index=tmp_path / "flag-idx.tsv"
    )
    assert from_explicit.archive_dir == tmp_path / "flag-arc"
    assert from_explicit.archive_index == tmp_path / "flag-idx.tsv"

    monkeypatch.delenv(ARCHIVE_DIR_ENV)
    monkeypatch.delenv(ARCHIVE_INDEX_ENV)
    idx_only = resolve_archive_config(archive_index=tmp_path / "other.tsv")
    assert idx_only.archive_dir == tmp_path / "arc-root"
    assert idx_only.archive_index == tmp_path / "other.tsv"

    with pytest.raises(agentkit.agent.ConfigError, match="archive_dir"):
        agentkit.agent.read_session_view(path=tmp_path / "x.jsonl", archive_dir="   ")
    with pytest.raises(agentkit.agent.ConfigError, match="archive_index"):
        agentkit.agent.read_session_view(
            path=tmp_path / "x.jsonl", archive_index="a\0b"
        )

    _write_config(tmp_path, {"transcriptArchive": "not-an-object"})
    assert not resolve_archive_config().enabled


def test_index_fallback_for_all_three_providers_and_layouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "mount"
    index_file = tmp_path / "index.tsv"

    agy_dir = root / "transcripts" / "antigravity" / "2026-11-29" / UID_AGY
    _write(
        agy_dir / "transcript.jsonl",
        _jsonl([{"step_index": 0, "type": "USER_INPUT", "truncated_fields": ["x"]}]),
    )
    _write(agy_dir / "transcript_full.jsonl", _agy("Agy prompt", "Agy reply"))

    claude_dir = root / "transcripts" / "claude" / "2026-11-29" / UID_CLAUDE
    _write(claude_dir / f"{UID_CLAUDE}.jsonl", _claude("Claude main", "Claude reply"))
    _write(
        claude_dir / UID_CLAUDE / "subagents" / "agent-sub1.jsonl",
        _claude("Claude sub", "Sub reply"),
    )

    codex_name = f"rollout-2026-12-01T22-45-30-{UID_CODEX}.jsonl"
    _write(
        root / "transcripts" / "codex" / "2026-12-01" / UID_CODEX / codex_name,
        _codex("Codex prompt", "Codex reply"),
    )

    rk_agy = f"remote-store:transcripts/antigravity/2026-11-29/{UID_AGY}"
    rk_claude = f"remote-store:transcripts/claude/2026-11-29/{UID_CLAUDE}"
    rk_codex = f"remote-store:transcripts/codex/2026-12-01/{UID_CODEX}"
    index_file.write_text(
        "\n".join(
            [
                _row(rk_agy, "antigravity", UID_AGY, "transcript.jsonl"),
                _row(rk_agy, "antigravity", UID_AGY, "transcript_full.jsonl"),
                _row(rk_agy, "antigravity", UID_AGY, f"{UID_AGY}.db.tar.zst"),
                _row(rk_claude, "claude", UID_CLAUDE, f"{UID_CLAUDE}.jsonl"),
                _row(
                    rk_claude,
                    "claude",
                    UID_CLAUDE,
                    f"{UID_CLAUDE}/subagents/agent-sub1.jsonl",
                ),
                _row(rk_codex, "codex", UID_CODEX, codex_name),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    missing_agy = (
        tmp_path
        / ".gemini"
        / "antigravity-cli"
        / "brain"
        / UID_AGY
        / ".system_generated"
        / "logs"
        / "transcript_full.jsonl"
    )
    with pytest.raises(
        agentkit.agent.SessionViewError, match="could not open transcript"
    ):
        agentkit.agent.read_session_view(path=missing_agy)

    for configured_dir in (root, root / "transcripts"):
        v_agy = agentkit.agent.read_session_view(
            path=missing_agy,
            view="messages",
            archive_dir=configured_dir,
            archive_index=index_file,
        )
        assert v_agy.source == "archive" and v_agy.provider == "agy"
        assert [e.text for e in v_agy.events] == ["Agy prompt", "Agy reply"]

    # Nested container path with outer UUID resolves inner session UUID.
    container_agy = (
        tmp_path
        / ".containers"
        / "99999999-9999-4999-8999-999999999999"
        / "gemini"
        / "brain"
        / UID_AGY
        / ".system_generated"
        / "logs"
        / "transcript_full.jsonl"
    )
    v_nested = agentkit.agent.read_session_view(
        path=container_agy,
        view="messages",
        archive_dir=root,
        archive_index=index_file,
    )
    assert v_nested.source == "archive"
    assert [e.text for e in v_nested.events] == ["Agy prompt", "Agy reply"]

    # Compact Antigravity transcript.jsonl is still rejected.
    with pytest.raises(agentkit.agent.SessionViewError, match="transcript_full.jsonl"):
        agentkit.agent.read_session_view(
            path=missing_agy.with_name("transcript.jsonl"),
            archive_dir=root,
            archive_index=index_file,
        )

    missing_claude = tmp_path / ".claude" / "projects" / "p" / f"{UID_CLAUDE}.jsonl"
    v_claude = agentkit.agent.read_session_view(
        path=missing_claude,
        view="messages",
        archive_dir=root,
        archive_index=index_file,
    )
    assert v_claude.source == "archive" and v_claude.provider == "claude"
    assert [e.text for e in v_claude.events] == ["Claude main", "Claude reply"]

    missing_sub = (
        tmp_path
        / ".claude"
        / "projects"
        / "p"
        / UID_CLAUDE
        / "subagents"
        / "agent-sub1.jsonl"
    )
    v_sub = agentkit.agent.read_session_view(
        path=missing_sub,
        view="messages",
        archive_dir=root,
        archive_index=index_file,
    )
    assert v_sub.source == "archive"
    assert [e.text for e in v_sub.events] == ["Claude sub", "Sub reply"]

    with pytest.raises(
        agentkit.agent.SessionViewError, match="no readable full JSONL transcript"
    ):
        agentkit.agent.read_session_view(
            path=missing_sub.with_name("agent-missing.jsonl"),
            archive_dir=root,
            archive_index=index_file,
        )

    missing_codex = tmp_path / ".codex" / "sessions" / "2026" / "12" / codex_name
    v_codex = agentkit.agent.read_session_view(
        path=missing_codex,
        view="messages",
        start_line=2,
        end_line=2,
        archive_dir=root,
        archive_index=index_file,
    )
    assert v_codex.source == "archive" and v_codex.provider == "codex"
    assert [e.text for e in v_codex.events] == ["Codex reply"]

    # Local file always takes precedence over archive when present.
    _write(missing_claude, _claude("Fresh local", "Local reply"))
    v_local = agentkit.agent.read_session_view(
        path=missing_claude,
        view="messages",
        archive_dir=root,
        archive_index=index_file,
    )
    assert v_local.source == "local"
    assert [e.text for e in v_local.events] == ["Fresh local", "Local reply"]


def test_version_ranking_single_jsonl_traversal_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    arc = tmp_path / "arc"
    index_file = tmp_path / "index.tsv"

    for suffix, label in (("", "v1"), ("__v2", "v2"), ("__v10", "v10")):
        _write(
            arc
            / "claude"
            / "2026-12-01"
            / f"{UID_CLAUDE}{suffix}"
            / f"{UID_CLAUDE}.jsonl",
            _claude(label, f"r-{label}"),
        )
    _write(
        arc / "antigravity" / "2026-12-02" / f"{UID_AGY}.jsonl",
        _agy("Unified agy", "Unified reply"),
    )

    outside = _write(tmp_path / "outside.jsonl", _claude("SECRET", "LEAKED"))
    evil_uid = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    sym_dir = arc / "claude" / "2026-12-02" / evil_uid
    sym_dir.mkdir(parents=True)
    (sym_dir / "link.jsonl").symlink_to(outside)

    ambig_uid = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    _write(
        arc / "claude" / "2026-12-02" / ambig_uid / f"{ambig_uid}.jsonl",
        _claude("C", "CR"),
    )
    _write(
        arc / "codex" / "2026-12-02" / ambig_uid / f"{ambig_uid}.jsonl",
        _codex("X", "XR"),
    )

    index_file.write_text(
        "\n".join(
            [
                "remote_key\tprovider\tuid\towner\tstate\trel\tsize\tmtime",
                _row(
                    f"store:claude/2026-12-01/{UID_CLAUDE}",
                    "claude",
                    UID_CLAUDE,
                    f"{UID_CLAUDE}.jsonl",
                ),
                _row(
                    f"store:claude/2026-12-01/{UID_CLAUDE}__v2",
                    "claude",
                    UID_CLAUDE,
                    f"{UID_CLAUDE}.jsonl",
                ),
                _row(
                    f"store:claude/2026-12-01/{UID_CLAUDE}__v10",
                    "claude",
                    UID_CLAUDE,
                    f"{UID_CLAUDE}.jsonl",
                ),
                _row(
                    f"store:claude/2026-12-09/{UID_CLAUDE}__v99",
                    "claude",
                    UID_CLAUDE,
                    f"{UID_CLAUDE}.jsonl",
                    state="staged",
                    mtime="2026-12-09T00:00:00Z",
                ),
                _row(
                    f"store:antigravity/2026-12-02/{UID_AGY}.jsonl",
                    "antigravity",
                    UID_AGY,
                    "",
                    mtime="2026-12-02T00:00:00Z",
                ),
                _row(
                    f"store:claude/2026-12-02/{evil_uid}",
                    "claude",
                    evil_uid,
                    "../../../../outside.jsonl",
                ),
                _row(
                    f"store:claude/2026-12-02/{evil_uid}",
                    "claude",
                    evil_uid,
                    "link.jsonl",
                ),
                _row(
                    f"store:claude/2026-12-02/{ambig_uid}",
                    "claude",
                    ambig_uid,
                    f"{ambig_uid}.jsonl",
                ),
                _row(
                    f"store:codex/2026-12-02/{ambig_uid}",
                    "codex",
                    ambig_uid,
                    f"{ambig_uid}.jsonl",
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    v10 = agentkit.agent.read_session_view(
        path=tmp_path / f"{UID_CLAUDE}.jsonl",
        view="messages",
        archive_dir=arc,
        archive_index=index_file,
    )
    assert [e.text for e in v10.events] == ["v10", "r-v10"]

    v_single = agentkit.agent.read_session_view(
        path=tmp_path
        / "brain"
        / UID_AGY
        / ".system_generated"
        / "logs"
        / "transcript_full.jsonl",
        view="messages",
        archive_dir=arc,
        archive_index=index_file,
    )
    assert v_single.source == "archive"
    assert [e.text for e in v_single.events] == ["Unified agy", "Unified reply"]

    with pytest.raises(agentkit.agent.SessionViewError, match="was not found under"):
        agentkit.agent.read_session_view(
            path=tmp_path / f"{evil_uid}.jsonl",
            archive_dir=arc,
            archive_index=index_file,
        )
    with pytest.raises(
        agentkit.agent.SessionViewError, match="matched multiple providers"
    ):
        agentkit.agent.read_session_view(
            path=tmp_path / f"{ambig_uid}.jsonl",
            archive_dir=arc,
            archive_index=index_file,
        )
    with pytest.raises(agentkit.agent.SessionViewError, match="no archive directory"):
        agentkit.agent.read_session_view(
            path=tmp_path / f"{UID_CLAUDE}.jsonl", archive_index=index_file
        )
    with pytest.raises(
        agentkit.agent.SessionViewError, match="could not read archive index"
    ):
        agentkit.agent.read_session_view(
            path=tmp_path / f"{UID_CLAUDE}.jsonl",
            archive_dir=arc,
            archive_index=tmp_path / "missing.tsv",
        )


def test_directory_only_fallback_without_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    arc = tmp_path / "archive"
    _write(
        arc
        / "transcripts"
        / "antigravity"
        / "2026-11-29"
        / UID_AGY
        / "transcript_full.jsonl",
        _agy("Older", "Older reply"),
    )
    _write(
        arc
        / "transcripts"
        / "antigravity"
        / "2026-12-05"
        / UID_AGY
        / "transcript_full.jsonl",
        _agy("Newer", "Newer reply"),
    )
    _write(arc / f"{UID_CLAUDE}.jsonl", _claude("Flat claude", "Flat reply"))

    v_date = agentkit.agent.read_session_view(
        path=tmp_path / f"{UID_AGY}.jsonl", view="messages", archive_dir=arc
    )
    assert v_date.source == "archive" and v_date.provider == "agy"
    assert [e.text for e in v_date.events] == ["Newer", "Newer reply"]

    v_flat = agentkit.agent.read_session_view(
        path=tmp_path / f"{UID_CLAUDE}.jsonl", view="messages", archive_dir=arc
    )
    assert v_flat.source == "archive"
    assert [e.text for e in v_flat.events] == ["Flat claude", "Flat reply"]


def test_thread_id_and_cli_fallback_via_config_env_and_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    arc = tmp_path / "store-root"
    index_file = tmp_path / "index.tsv"
    _write(
        arc
        / "transcripts"
        / "antigravity"
        / "2026-12-03"
        / UID_AGY
        / "transcript_full.jsonl",
        _agy("Archived thread ask", "Archived thread answer"),
    )
    index_file.write_text(
        _row(
            f"remote:transcripts/antigravity/2026-12-03/{UID_AGY}",
            "antigravity",
            UID_AGY,
            "transcript_full.jsonl",
            mtime="2026-12-03T12:00:00Z",
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        _view,
        "run_process",
        lambda _cmd, **_kw: _outcome(
            1, "", f"Thread {UID_AGY} is no longer available."
        ),
    )

    _write_config(
        tmp_path, {"transcriptArchive": {"dir": str(arc), "index": str(index_file)}}
    )
    assert main(["view", UID_AGY, "--view", "messages", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["source"] == "archive" and payload["provider"] == "agy"
    assert [e["text"] for e in payload["events"]] == [
        "Archived thread ask",
        "Archived thread answer",
    ]

    with pytest.raises(agentkit.agent.SessionViewError, match="t3 exited 1"):
        agentkit.agent.read_session_view(thread_id=UID_AGY, environment_id="env-remote")

    monkeypatch.setattr(
        _view, "run_process", lambda _cmd, **_kw: _outcome(0, "not-json")
    )
    with pytest.raises(agentkit.agent.SessionViewError, match="invalid JSON"):
        agentkit.agent.read_session_view(thread_id=UID_AGY)

    os.unlink(tmp_path / ".agentkit" / "config.json")
    monkeypatch.setattr(
        _view, "run_process", lambda _cmd, **_kw: _outcome(1, "", "not found")
    )
    assert (
        main(
            [
                "view",
                UID_AGY,
                "--view",
                "messages",
                "--archive-dir",
                str(arc),
                "--archive-index",
                str(index_file),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "User: Archived thread ask" in out
    assert "Assistant: Archived thread answer" in out
