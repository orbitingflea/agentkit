"""Tests for native session source discovery, Antigravity brain roots, and archive fallback."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import test_view_archive_packs as packs

from agentkit._source_hash import (
    file_header_hash8,
    format_file_source_locator,
    parse_source_locator,
    read_regular_file_bytes,
    slice_bytes_lines,
)
from agentkit.agent import FileSessionTarget, resolve_session_source_excerpt
from agentkit.agent._session_stream_file import find_transcript_candidates

UID_AGY = "1391afe8-5f08-4e11-88a0-c664cd843f09"
UID_CLAUDE = "01b6a754-1501-4d8c-8882-15d200b47d2f"


def _agy_lines(prompt: str, reply: str) -> str:
    return (
        json.dumps({"step_index": 0, "type": "USER_INPUT", "content": prompt})
        + "\n"
        + json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "content": reply})
        + "\n"
    )


def _claude_lines(prompt: str, reply: str) -> str:
    return (
        json.dumps({"type": "user", "message": {"role": "user", "content": prompt}})
        + "\n"
        + json.dumps(
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": reply}],
                },
            }
        )
        + "\n"
    )


def test_read_regular_file_bytes_and_slice_bytes_lines(tmp_path: Path) -> None:
    target = tmp_path / "sample.jsonl"
    target.write_text("line1\nline2\nline3\n", encoding="utf-8")
    raw = read_regular_file_bytes(target)
    assert raw == b"line1\nline2\nline3\n"
    assert slice_bytes_lines(raw, 2, 3) == "line2\nline3"
    assert slice_bytes_lines(raw, None, None) == "line1\nline2\nline3\n"
    assert slice_bytes_lines(raw, 0, 1) is None
    assert slice_bytes_lines(raw, 2, 1) is None
    assert slice_bytes_lines(raw, 1, 4) is None

    link = tmp_path / "link.jsonl"
    link.symlink_to(target)
    assert read_regular_file_bytes(link) is None
    assert read_regular_file_bytes(tmp_path) is None
    assert read_regular_file_bytes(tmp_path / "missing.jsonl") is None


def test_glob_transcript_roots_match_explicit_files_and_container_dirs(
    tmp_path: Path,
) -> None:
    brain = tmp_path / "custom-brain"
    sess_dir = brain / UID_AGY
    logs_dir = sess_dir / ".system_generated" / "logs"
    logs_dir.mkdir(parents=True)
    full_file = logs_dir / "transcript_full.jsonl"
    full_file.write_text(_agy_lines("hello", "world"), encoding="utf-8")
    compact_file = logs_dir / "transcript.jsonl"
    compact_file.write_text(full_file.read_text(encoding="utf-8"), encoding="utf-8")

    chunk_file = logs_dir / "chunks" / "transcript_full.jsonl"
    chunk_file.parent.mkdir(parents=True)
    chunk_file.write_text(full_file.read_text(encoding="utf-8"), encoding="utf-8")

    escaped = tmp_path / "outside.jsonl"
    escaped.write_text(full_file.read_text(encoding="utf-8"), encoding="utf-8")
    sym_sess = brain / "22222222-2222-4222-8222-222222222222"
    (sym_sess / ".system_generated" / "logs").mkdir(parents=True)
    (sym_sess / ".system_generated" / "logs" / "transcript_full.jsonl").symlink_to(
        escaped
    )

    outside_dir = tmp_path / "outside-tree"
    (outside_dir / "logs").mkdir(parents=True)
    (outside_dir / "logs" / "transcript_full.jsonl").write_text(
        full_file.read_text(encoding="utf-8"), encoding="utf-8"
    )
    sym_dir_sess = brain / "33333333-3333-4333-8333-333333333333"
    sym_dir_sess.mkdir(parents=True)
    (sym_dir_sess / ".system_generated").symlink_to(outside_dir)

    h8 = file_header_hash8(full_file)
    agy_glob = brain / "*" / ".system_generated" / "logs" / "transcript_full.jsonl"
    found = find_transcript_candidates((agy_glob,), file_hash8=h8)
    assert found == [full_file]

    outside_container = tmp_path / "outside-container"
    (outside_container / "claude" / "projects" / "p").mkdir(parents=True)
    (outside_container / "claude" / "projects" / "p" / "leak.jsonl").write_text(
        _claude_lines("ask", "ans"), encoding="utf-8"
    )
    (tmp_path / ".agent-containers").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".agent-containers" / "c-sym").symlink_to(outside_container)

    claude_glob = tmp_path / ".agent-containers" / "*" / "claude" / "projects"
    claude_nested = (
        tmp_path
        / ".agent-containers"
        / "c1"
        / "claude"
        / "projects"
        / "proj-a"
        / f"{UID_CLAUDE}.jsonl"
    )
    claude_nested.parent.mkdir(parents=True)
    claude_nested.write_text(_claude_lines("ask", "ans"), encoding="utf-8")
    assert find_transcript_candidates(
        (claude_glob,), file_hash8=file_header_hash8(claude_nested)
    ) == [claude_nested]


def test_native_session_source_falls_back_to_direct_and_pack1_archives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    direct_arc = tmp_path / "direct-arc"
    agy_text = _agy_lines("archived prompt", "archived answer")
    agy_file = (
        direct_arc / "antigravity" / "2026-12-01" / UID_AGY / "transcript_full.jsonl"
    )
    agy_file.parent.mkdir(parents=True)
    agy_file.write_text(agy_text, encoding="utf-8")

    batch = FileSessionTarget.from_input(agy_file).read()
    assert batch is not None
    line2 = batch.source_excerpt(2, 2)
    assert line2 is not None
    loc_direct = batch.source_locator(2, 2, line2, session_id=UID_AGY)

    res_direct = resolve_session_source_excerpt(
        parse_source_locator(loc_direct),
        transcript_roots=(tmp_path / "empty-live",),
        archive_dir=direct_arc,
    )
    assert res_direct.found is True
    assert res_direct.excerpt == line2
    assert res_direct.resolved_path == f"archive:{agy_file}"

    wrong_hash_loc = format_file_source_locator(
        "deadbeef", 2, 2, line2, session_id=UID_AGY
    )
    res_mismatch = resolve_session_source_excerpt(
        parse_source_locator(wrong_hash_loc),
        transcript_roots=(),
        archive_dir=direct_arc,
    )
    assert res_mismatch.found is False
    assert res_mismatch.reason == "source_not_found"

    file_only_loc = batch.source_locator(2, 2, line2)
    res_file_only = resolve_session_source_excerpt(
        parse_source_locator(file_only_loc),
        transcript_roots=(),
        archive_dir=direct_arc,
    )
    assert res_file_only.found is False
    assert res_file_only.reason == "source_not_found"

    res_oob = resolve_session_source_excerpt(
        parse_source_locator(
            format_file_source_locator(batch.source_id, 5, 5, line2, session_id=UID_AGY)
        ),
        transcript_roots=(),
        archive_dir=direct_arc,
    )
    assert res_oob.found is False
    assert res_oob.reason == "line_range_out_of_bounds"

    pack_home = tmp_path / "pack-home"
    (pack_home / "packs").mkdir(parents=True)
    (pack_home / ".agentkit").mkdir(parents=True)
    (pack_home / ".agentkit" / "config.json").write_text(
        json.dumps(
            {
                "transcriptArchive": {
                    "dir": "~/direct",
                    "index": "~/index",
                    "packDir": "~/packs",
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(pack_home))
    claude_text = _claude_lines("packed ask", "packed reply")
    origin = pack_home / ".claude" / "projects" / "p" / f"{UID_CLAUDE}.jsonl"
    packs.packed(
        pack_home,
        origin,
        provider="claude",
        uid=UID_CLAUDE,
        data=claude_text,
    )
    tmp_ref_file = tmp_path / "ref.jsonl"
    tmp_ref_file.write_text(claude_text, encoding="utf-8")
    claude_batch = FileSessionTarget.from_input(tmp_ref_file).read()
    assert claude_batch is not None
    claude_line2 = claude_batch.source_excerpt(2, 2)
    assert claude_line2 is not None
    loc_pack = claude_batch.source_locator(2, 2, claude_line2, session_id=UID_CLAUDE)

    res_pack = resolve_session_source_excerpt(
        parse_source_locator(loc_pack),
        transcript_roots=(),
    )
    assert res_pack.found is True
    assert res_pack.excerpt == claude_line2
    assert res_pack.resolved_path == f"archive:{origin}"

    live_root = tmp_path / "live-claude"
    live_file = live_root / f"{UID_CLAUDE}.jsonl"
    live_root.mkdir()
    live_file.write_text(claude_text, encoding="utf-8")
    res_live = resolve_session_source_excerpt(
        parse_source_locator(loc_pack),
        transcript_roots=(live_root,),
    )
    assert res_live.found is True
    assert res_live.resolved_path == str(live_file)

    res_broken = resolve_session_source_excerpt(
        parse_source_locator(loc_pack),
        transcript_roots=(),
        archive_index=tmp_path / "missing-index.tsv",
    )
    assert res_broken.found is False
    assert res_broken.reason == "source_not_found"


@pytest.mark.parametrize("variant", ["antigravity", "antigravity-cli"])
def test_unrelated_live_session_with_same_header_hash_does_not_block_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    home = tmp_path / variant
    (home / "packs").mkdir(parents=True)
    (home / ".agentkit").mkdir(parents=True)
    (home / ".agentkit" / "config.json").write_text(
        json.dumps(
            {
                "transcriptArchive": {
                    "dir": "~/direct",
                    "index": "~/index",
                    "packDir": "~/packs",
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(home))

    uid_a = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    uid_b = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    text_a = _agy_lines("same opening prompt", "reply for session A")
    text_b = _agy_lines("same opening prompt", "reply for session B")

    brain = home / ".gemini" / variant / "brain"
    file_a = brain / uid_a / ".system_generated" / "logs" / "transcript_full.jsonl"
    file_b = brain / uid_b / ".system_generated" / "logs" / "transcript_full.jsonl"
    file_a.parent.mkdir(parents=True)
    file_b.parent.mkdir(parents=True)
    file_a.write_text(text_a, encoding="utf-8")
    file_b.write_text(text_b, encoding="utf-8")

    batch_a = FileSessionTarget.from_input(file_a).read()
    assert batch_a is not None
    excerpt_a = batch_a.source_excerpt(2, 2)
    assert excerpt_a is not None
    loc_a = batch_a.source_locator(2, 2, excerpt_a, session_id=uid_a)
    agy_glob = brain / "*" / ".system_generated" / "logs" / "transcript_full.jsonl"

    both_live = resolve_session_source_excerpt(
        parse_source_locator(loc_a),
        transcript_roots=(agy_glob,),
    )
    assert both_live.found is True
    assert both_live.excerpt == excerpt_a
    assert both_live.resolved_path == str(file_a)

    packs.packed(home, file_a, provider="antigravity", uid=uid_a, data=text_a)
    file_a.unlink()

    archived_with_live_b = resolve_session_source_excerpt(
        parse_source_locator(loc_a),
        transcript_roots=(agy_glob,),
    )
    assert archived_with_live_b.found is True
    assert archived_with_live_b.excerpt == excerpt_a
    assert archived_with_live_b.resolved_path == f"archive:{file_a}"
