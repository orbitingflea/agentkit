"""Regression tests for transcript archive fallback edge cases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fake_t3 import serve_t3

import agentkit.agent
from agentkit.agent._proc import ProcOutcome
from agentkit.agent._view_archive_config import (
    extract_path_query,
    resolve_archive_config,
)

UID = "55555555-5555-4555-8555-555555555555"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _agy_full(prompt: str, reply: str) -> str:
    return (
        "\n".join(
            [
                json.dumps({"step_index": 0, "type": "USER_INPUT", "content": prompt}),
                json.dumps(
                    {"step_index": 1, "type": "PLANNER_RESPONSE", "content": reply}
                ),
            ]
        )
        + "\n"
    )


def _claude(prompt: str, reply: str) -> str:
    return (
        "\n".join(
            [
                json.dumps(
                    {"type": "user", "message": {"role": "user", "content": prompt}}
                ),
                json.dumps(
                    {
                        "type": "assistant",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": reply}],
                        },
                    }
                ),
            ]
        )
        + "\n"
    )


def test_direct_dir_prefers_transcript_full_over_compact_without_provider_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    arc = tmp_path / "arc"
    _write(
        arc / UID / "transcript.jsonl",
        json.dumps({"step_index": 0, "type": "USER_INPUT", "truncated_fields": ["c"]})
        + "\n",
    )
    _write(arc / UID / "transcript_full.jsonl", _agy_full("Full hello", "Full reply"))

    def fake_run(*_args: Any, **_kwargs: Any) -> ProcOutcome:
        return ProcOutcome(
            returncode=1,
            stdout=b"",
            stderr=b"thread not found",
            timed_out=False,
            memory_exceeded=False,
        )

    serve_t3(monkeypatch, fake_run)
    view = agentkit.agent.read_session_view(
        thread_id=UID, view="messages", archive_dir=arc
    )
    assert view.source == "archive"
    assert [e.text for e in view.events] == ["Full hello", "Full reply"]


def test_archive_fallback_error_preserves_original_error_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    missing_arc = tmp_path / "unmounted-drive"

    def fake_run(*_args: Any, **_kwargs: Any) -> ProcOutcome:
        return ProcOutcome(
            returncode=1,
            stdout=b"",
            stderr=b"auth token rejected",
            timed_out=False,
            memory_exceeded=False,
        )

    serve_t3(monkeypatch, fake_run)
    with pytest.raises(agentkit.agent.SessionViewError) as exc_info:
        agentkit.agent.read_session_view(thread_id=UID, archive_dir=missing_arc)
    msg = str(exc_info.value)
    assert "auth token rejected" in msg
    assert "archive directory not found" in msg

    missing_local = tmp_path / ".claude" / "projects" / "p" / f"{UID}.jsonl"
    with pytest.raises(agentkit.agent.SessionViewError) as local_exc:
        agentkit.agent.read_session_view(path=missing_local, archive_dir=missing_arc)
    local_msg = str(local_exc.value)
    assert "could not open transcript" in local_msg
    assert "archive directory not found" in local_msg


def test_explicit_archive_dir_does_not_inherit_ambient_env_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AGENTKIT_TRANSCRIPT_ARCHIVE_DIR", str(tmp_path / "env-dir"))
    monkeypatch.setenv(
        "AGENTKIT_TRANSCRIPT_ARCHIVE_INDEX", str(tmp_path / "env-index.tsv")
    )
    cfg = resolve_archive_config(archive_dir=tmp_path / "explicit")
    assert cfg.archive_dir == tmp_path / "explicit"
    assert cfg.archive_index is None


def test_dir_lookup_picks_highest_version_and_ndjson(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    arc = tmp_path / "arc"
    _write(
        arc / "claude" / "2026-12-01" / UID / f"{UID}.jsonl",
        _claude("old v1", "r1"),
    )
    _write(
        arc / "claude" / "2026-12-01" / f"{UID}__v2" / f"{UID}.jsonl",
        _claude("newer v2", "r2"),
    )
    missing = tmp_path / ".claude" / "projects" / "p" / f"{UID}.jsonl"
    view = agentkit.agent.read_session_view(
        path=missing, view="messages", archive_dir=arc
    )
    assert [e.text for e in view.events] == ["newer v2", "r2"]

    uid2 = "66666666-6666-4666-8666-666666666666"
    _write(arc / f"{uid2}.ndjson", _claude("ndjson q", "ndjson a"))
    v2 = agentkit.agent.read_session_view(
        path=tmp_path / f"{uid2}.ndjson", view="messages", archive_dir=arc
    )
    assert [e.text for e in v2.events] == ["ndjson q", "ndjson a"]


def test_subagent_missing_does_not_match_parent_single_file_and_abs_index_miss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    arc = tmp_path / "arc"
    _write(arc / "claude" / "2026-12-01" / f"{UID}.jsonl", _claude("parent", "reply"))
    idx = _write(
        tmp_path / "index.tsv",
        f"remote_key\tprovider\tuid\towner\tstate\trel\tsize\tmtime\n"
        f"r:claude/2026-12-01/{UID}.jsonl\tclaude\t{UID}\thuman\tverified\t\t10\t2026-12-01T00:00:00Z\n",
    )
    missing_sub = (
        tmp_path / ".claude" / "projects" / "p" / UID / "subagents" / "agent-1.jsonl"
    )
    with pytest.raises(agentkit.agent.SessionViewError, match="was not found under"):
        agentkit.agent.read_session_view(
            path=missing_sub, archive_dir=arc, archive_index=idx
        )

    abs_idx = _write(
        tmp_path / "abs.tsv",
        f"remote_key\tprovider\tuid\towner\tstate\trel\tsize\tmtime\n"
        f"{tmp_path / 'gone' / UID}\tclaude\t{UID}\thuman\tverified\t{UID}.jsonl\t10\t2026-12-01T00:00:00Z\n",
    )
    with pytest.raises(agentkit.agent.SessionViewError, match="at its indexed path"):
        agentkit.agent.read_session_view(
            path=tmp_path / ".claude" / "projects" / "p" / f"{UID}.jsonl",
            archive_index=abs_idx,
        )


def test_provider_markers_precede_generic_ancestors_and_non_agy_transcript_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _, prov_claude, _ = extract_path_query(
        Path(f"/work/codex/.claude/projects/p/{UID}.jsonl")
    )
    assert prov_claude == "claude"
    _, prov_agy, _ = extract_path_query(
        Path(
            f"/work/codex/.gemini/antigravity-cli/brain/{UID}/.system_generated/logs/transcript_full.jsonl"
        )
    )
    assert prov_agy == "antigravity"

    arc = tmp_path / "arc"
    arc.mkdir()
    missing_non_agy = tmp_path / "claude-export" / "transcript.jsonl"
    with pytest.raises(
        agentkit.agent.SessionViewError, match="could not open transcript"
    ):
        agentkit.agent.read_session_view(path=missing_non_agy, archive_dir=arc)


def _indexed(key: str, rel: str = "", day: int = 2) -> str:
    return f"r:{key}\tclaude\t{UID}\towner\tverified\t{rel}\t10\t2026-12-{day:02}T00:00:00Z\n"


@pytest.mark.parametrize("day", [1, 2])
@pytest.mark.parametrize("suffix", ["jsonl", "ndjson"])
def test_only_matching_child_competes_for_latest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, day: int, suffix: str
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "archive"
    parent = f"claude/day/{UID}.{suffix}"
    child = f"{UID}/subagents/agent-1234.jsonl"
    sibling = f"claude/{UID}/subagents/agent-5678.jsonl"
    _write(root / parent, _claude("parent", "reply"))
    _write(root / sibling, _claude("sibling", "reply"))
    _write(root / "older" / child, _claude("child", "reply"))
    path = tmp_path / ".claude" / child
    index = tmp_path / "index"
    nested = f"claude/{UID}/subagents/team/subagents/agent-1234.jsonl"
    _write(root / nested, _claude("nested", "reply"))
    for other in (parent, sibling, nested):
        index.write_text(_indexed(other) + _indexed("older", child, day))
        view = agentkit.agent.read_session_view(
            path=path, archive_dir=root, archive_index=index
        )
        assert [e.text for e in view.events] == ["child", "reply"]


@pytest.mark.parametrize("folder", ["", "team/", "codex/"])
def test_child_key_and_directory_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "archive"
    rel = f"subagents/{folder}agent-1234.jsonl"
    path = tmp_path / ".claude" / UID / rel
    key = f"claude/{UID}"
    _write(root / key / rel, _claude("child", "reply"))
    index = tmp_path / "index"
    for row in (_indexed(key), _indexed(f"{key}/{rel}"), _indexed(key, rel)):
        index.write_text(row)
        view = agentkit.agent.read_session_view(
            path=path, archive_dir=root, archive_index=index
        )
        assert [e.text for e in view.events] == ["child", "reply"]
    index.write_text(_indexed(key, rel, 1) + _indexed(f"missing/{UID}/{rel}"))
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(
            path=path, archive_dir=root, archive_index=index
        )


def test_single_session_file_under_subagents_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "archive"
    name = f"{UID}.jsonl"
    key = f"subagents/day/{name}"
    _write(root / "older" / name, _claude("older", "reply"))
    _write(root / key, _claude("newer", "reply"))
    index = tmp_path / "index"
    for row in (_indexed("subagents/day", name), _indexed(key)):
        index.write_text(_indexed("older", name, 1) + row)
        view = agentkit.agent.read_session_view(
            path=tmp_path / name, archive_dir=root, archive_index=index
        )
        assert [e.text for e in view.events] == ["newer", "reply"]


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("prefix", ["subagents", "archive", "volume/archive"])
def test_missing_prefixed_key_cannot_read_unprefixed_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, indexed: bool, prefix: str
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "archive"
    name = f"{UID}.jsonl"
    key = f"claude/day/{UID}"
    _write(root / key / name, _claude("older", "reply"))
    rows = _indexed(key, name, 1) if indexed else ""
    index = _write(tmp_path / "index", rows + _indexed(f"{prefix}/{key}", name))
    current = _write(root / prefix / key / name, _claude("newer", "reply"))
    view = agentkit.agent.read_session_view(
        path=tmp_path / name, archive_dir=root, archive_index=index
    )
    assert [e.text for e in view.events] == ["newer", "reply"]
    current.unlink()
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(
            path=tmp_path / name, archive_dir=root, archive_index=index
        )


def test_non_ascii_version_suffix_is_skipped(tmp_path: Path) -> None:
    root = tmp_path / "archive"
    day = root / "claude" / "2026-12-01"
    _write(day / f"{UID}__v²" / f"{UID}.jsonl", _claude("bad", "version"))
    _write(day / UID / f"{UID}.jsonl", _claude("good", "reply"))
    view = agentkit.agent.read_session_view(
        path=tmp_path / f"{UID}.jsonl", archive_dir=root
    )
    assert [e.text for e in view.events] == ["good", "reply"]


@pytest.mark.parametrize("mount", ["volume", "reader"])
def test_volume_key_at_mounted_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mount: str
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / mount / "transcripts"
    name = f"{UID}.jsonl"
    member = f"claude/day/{UID}"
    key = f"volume/transcripts/{member}"
    _write(root / member / name, _claude("latest", "reply"))
    index = _write(tmp_path / "index", _indexed(key, name))
    view = agentkit.agent.read_session_view(
        path=tmp_path / name, archive_dir=root, archive_index=index
    )
    assert [e.text for e in view.events] == ["latest", "reply"]


@pytest.mark.parametrize("prefix", ["", "other/transcripts/"])
@pytest.mark.parametrize("file_key", [False, True])
def test_volume_key_cannot_claim_another_indexed_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str, file_key: bool
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "reader" / "transcripts"
    name = f"{UID}.jsonl"
    member = f"claude/day/{UID}"
    key = f"volume/transcripts/{member}"
    _write(root / member / name, _claude("older", "reply"))
    old = _indexed(prefix + member, name, 1)
    if file_key:
        old = _indexed(f"{prefix}{member}/{name}", day=1)
    index = _write(tmp_path / "index", old + _indexed(key, name))
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(
            path=tmp_path / name, archive_dir=root, archive_index=index
        )
