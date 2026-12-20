from __future__ import annotations

import json
from pathlib import Path

import pytest
import test_view_archive_packs as packs

from agentkit._source_hash import (
    format_file_source_locator,
    header_hash8_bytes,
    parse_source_locator,
    slice_bytes_lines,
)
from agentkit.agent import resolve_session_source_excerpt

_UID = packs.NATIVE
_LINES = (
    '{"type":"user","message":{"role":"user","content":"line one"}}\n'
    '{"type":"assistant","message":{"role":"assistant","content":"line two"}}\r\n'
    '{"type":"assistant","message":{"role":"assistant","content":"line three"}}\n'
)


def test_slice_bytes_lines_preserves_splitlines_semantics() -> None:
    raw = b"first\nsecond\r\nthird\n"
    assert slice_bytes_lines(raw, None, None) == "first\nsecond\r\nthird\n"
    assert slice_bytes_lines(raw, 1, 1) == "first"
    assert slice_bytes_lines(raw, 2, 3) == "second\nthird"
    assert slice_bytes_lines(raw, 0, 1) is None
    assert slice_bytes_lines(raw, 2, 1) is None
    assert slice_bytes_lines(raw, 1, 4) is None


def test_session_source_archive_fallback_direct_pack1_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    raw = _LINES.encode("utf-8")
    h8 = header_hash8_bytes(raw)
    excerpt = '{"type":"assistant","message":{"role":"assistant","content":"line two"}}'
    session_ref = parse_source_locator(
        format_file_source_locator(h8, 2, 2, excerpt, session_id=_UID)
    )
    file_ref = parse_source_locator(format_file_source_locator(h8, 2, 2, excerpt))

    archive_dir = tmp_path / "archive"
    archived_file = archive_dir / "claude" / "2026-12-01" / _UID / f"{_UID}.jsonl"
    archived_file.parent.mkdir(parents=True)
    archived_file.write_bytes(raw)

    direct_ok = resolve_session_source_excerpt(session_ref, archive_dir=archive_dir)
    assert direct_ok.found is True
    assert direct_ok.excerpt == excerpt
    assert direct_ok.resolved_path == f"archive:{archived_file}"

    file_only = resolve_session_source_excerpt(file_ref, archive_dir=archive_dir)
    assert file_only.found is False and file_only.reason == "source_not_found"

    wrong_hash_ref = parse_source_locator(
        format_file_source_locator("00000000", 2, 2, excerpt, session_id=_UID)
    )
    mismatch = resolve_session_source_excerpt(wrong_hash_ref, archive_dir=archive_dir)
    assert mismatch.found is False and mismatch.reason == "source_not_found"

    oob_ref = parse_source_locator(
        format_file_source_locator(h8, 9, 9, excerpt, session_id=_UID)
    )
    oob = resolve_session_source_excerpt(oob_ref, archive_dir=archive_dir)
    assert oob.found is False and oob.reason == "line_range_out_of_bounds"

    disabled = resolve_session_source_excerpt(session_ref)
    assert disabled.found is False and disabled.reason == "source_not_found"

    broken = resolve_session_source_excerpt(
        session_ref,
        archive_dir=archive_dir,
        archive_index=tmp_path / "missing-index.tsv",
    )
    assert broken.found is False and broken.reason == "source_not_found"

    live_root = tmp_path / "live"
    live_root.mkdir()
    live_file = live_root / f"{_UID}.jsonl"
    live_file.write_bytes(raw.splitlines(keepends=True)[0])
    live_oob = resolve_session_source_excerpt(
        session_ref, transcript_roots=(live_root,), archive_dir=archive_dir
    )
    assert live_oob.found is False and live_oob.reason == "line_range_out_of_bounds"

    (tmp_path / "packs").mkdir()
    (tmp_path / ".agentkit").mkdir()
    (tmp_path / ".agentkit" / "config.json").write_text(
        json.dumps(
            {
                "transcriptArchive": {
                    "index": "~/index",
                    "packDir": "~/packs",
                }
            }
        ),
        encoding="utf-8",
    )
    origin = tmp_path / ".claude" / "projects" / "demo" / f"{_UID}.jsonl"
    packs.packed(tmp_path, origin, data=_LINES, provider="claude", uid=_UID)

    pack_ok = resolve_session_source_excerpt(session_ref)
    assert pack_ok.found is True
    assert pack_ok.excerpt == excerpt
    assert pack_ok.resolved_path == f"archive:{origin}"


def test_antigravity_compact_and_chunk_copies_do_not_cause_ambiguity(
    tmp_path: Path,
) -> None:
    brain = tmp_path / ".gemini" / "antigravity-cli" / "brain"
    logs = brain / _UID / ".system_generated" / "logs"
    chunks = logs / "chunks" / "transcript"
    chunks.mkdir(parents=True)
    header = '{"type":"USER_INPUT","step_index":0,"content":"same header"}\n'
    full_line2 = '{"type":"PLANNER_RESPONSE","step_index":1,"content":"full reply"}'
    compact_line2 = '{"type":"PLANNER_RESPONSE","step_index":1,"content":"compact"}'
    full_path = logs / "transcript_full.jsonl"
    full_path.write_text(header + full_line2 + "\n", encoding="utf-8")
    (logs / "transcript.jsonl").write_text(
        header + compact_line2 + "\n", encoding="utf-8"
    )
    (chunks / "00000000.jsonl").write_text(
        header + compact_line2 + "\n", encoding="utf-8"
    )

    h8 = header_hash8_bytes(header.encode("utf-8"))
    ref = parse_source_locator(
        format_file_source_locator(h8, 2, 2, full_line2, session_id=_UID)
    )
    res = resolve_session_source_excerpt(ref, transcript_roots=(brain,))
    assert res.found is True
    assert res.excerpt == full_line2
    assert res.resolved_path == str(full_path)


def test_codex_transcript_under_brain_or_antigravity_root_still_resolves(
    tmp_path: Path,
) -> None:
    line1 = '{"type":"response_item","payload":{"role":"user","content":"hdr"}}\n'
    line2 = '{"type":"response_item","payload":{"role":"assistant","content":"ok"}}'
    h8 = header_hash8_bytes(line1.encode("utf-8"))
    ref = parse_source_locator(
        format_file_source_locator(h8, 2, 2, line2, session_id=_UID)
    )
    for dirname in ("brain", "antigravity", "antigravity-cli"):
        root = tmp_path / dirname
        root.mkdir()
        tr = root / f"rollout-2026-12-01T00-00-00-{_UID}.jsonl"
        tr.write_text(line1 + line2 + "\n", encoding="utf-8")
        res = resolve_session_source_excerpt(ref, transcript_roots=(root,))
        assert res.found is True, dirname
        assert res.excerpt == line2
        assert res.resolved_path == str(tr)


def test_unrelated_live_session_with_same_header_falls_back_to_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    other_uid = "88888888-8888-4888-8888-888888888888"
    header = '{"type":"USER_INPUT","step_index":0,"content":"shared header"}\n'
    wanted_line2 = '{"type":"PLANNER_RESPONSE","step_index":1,"content":"wanted"}'
    other_line2 = '{"type":"PLANNER_RESPONSE","step_index":1,"content":"other"}'

    h8 = header_hash8_bytes(header.encode("utf-8"))
    ref = parse_source_locator(
        format_file_source_locator(h8, 2, 2, wanted_line2, session_id=_UID)
    )

    archive_dir = tmp_path / "archive"
    archived_file = (
        archive_dir
        / "antigravity"
        / "2026-12-01"
        / _UID
        / ".system_generated"
        / "logs"
        / "transcript_full.jsonl"
    )
    archived_file.parent.mkdir(parents=True)
    archived_file.write_text(header + wanted_line2 + "\n", encoding="utf-8")

    brain = tmp_path / ".gemini" / "antigravity-cli" / "brain"
    other_file = (
        brain / other_uid / ".system_generated" / "logs" / "transcript_full.jsonl"
    )
    other_file.parent.mkdir(parents=True)

    other_file.write_text(header + other_line2 + "\n", encoding="utf-8")
    res_diff = resolve_session_source_excerpt(
        ref, transcript_roots=(brain,), archive_dir=archive_dir
    )
    assert res_diff.found is True
    assert res_diff.excerpt == wanted_line2
    assert res_diff.resolved_path == f"archive:{archived_file}"

    other_file.write_text(header + wanted_line2 + "\n", encoding="utf-8")
    res_same = resolve_session_source_excerpt(
        ref, transcript_roots=(brain,), archive_dir=archive_dir
    )
    assert res_same.found is True
    assert res_same.excerpt == wanted_line2
    assert res_same.resolved_path == f"archive:{archived_file}"
