from __future__ import annotations

import json
from pathlib import Path

import pytest
import test_view_archive_packs as packs

from agentkit._source_hash import (
    format_file_source_locator,
    header_hash8_bytes,
    parse_source_locator,
)
from agentkit.agent import FileSessionTarget, resolve_session_source_excerpt


def test_resolve_native_session_containers_agy_lf_slicing_and_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("AGENTKIT_TRANSCRIPT_ARCHIVE_DIR", raising=False)
    monkeypatch.delenv("AGENTKIT_TRANSCRIPT_ARCHIVE_INDEX", raising=False)
    containers = tmp_path / ".agent-containers"
    claude_sid = "11111111-1111-4111-8111-111111111111"
    codex_sid = "22222222-2222-4222-8222-222222222222"
    agy_sid = "33333333-3333-4333-8333-333333333333"
    home_agy_sid = "44444444-4444-4444-8444-444444444444"

    claude_tr = (
        containers / "c-claude" / "claude" / "projects" / "p" / f"{claude_sid}.jsonl"
    )
    claude_tr.parent.mkdir(parents=True)
    claude_tr.write_text(
        '{"type":"user","message":{"role":"user","content":"claude hi"}}\n'
        '{"type":"assistant","message":{"role":"assistant","content":"claude ok"}}\n',
        encoding="utf-8",
    )

    codex_tr = (
        containers
        / "c-codex"
        / "codex"
        / "sessions"
        / "2026"
        / "12"
        / "19"
        / f"rollout-2026-12-19T12-00-00-{codex_sid}.jsonl"
    )
    codex_tr.parent.mkdir(parents=True)
    codex_tr.write_text(
        '{"type":"response_item","payload":{"type":"message","role":"user","content":"codex hi"}}\n'
        '{"type":"response_item","payload":{"type":"message","role":"assistant","content":"codex ok"}}\n',
        encoding="utf-8",
    )

    agy_logs = (
        containers
        / "c-agy"
        / "gemini"
        / "antigravity-cli"
        / "brain"
        / agy_sid
        / ".system_generated"
        / "logs"
    )
    agy_logs.mkdir(parents=True)
    agy_tr = agy_logs / "transcript_full.jsonl"
    agy_line1 = '{"type":"USER_INPUT","content":"line1\\u0085and\u0085nel\u2028sep"}'
    agy_line2 = '{"type":"PLANNER_RESPONSE","response":"line2 after nel"}'
    agy_tr.write_text(f"{agy_line1}\n{agy_line2}\n", encoding="utf-8")
    agy_chunk = agy_logs / "chunks" / "transcript_full" / "00000000.jsonl"
    agy_chunk.parent.mkdir(parents=True)
    agy_chunk.write_text(f'{agy_line1}\n{{"different":true}}\n', encoding="utf-8")
    (agy_logs / "transcript.jsonl").write_text(
        f'{agy_line1}\n{{"compact":true}}\n', encoding="utf-8"
    )

    ignored_under = containers / "_templates" / "claude" / "projects" / "p" / "t.jsonl"
    ignored_under.parent.mkdir(parents=True)
    ignored_under.write_text('{"template":1}\n{"template":2}\n', encoding="utf-8")
    (containers / "symlinked-container").symlink_to(containers / "_templates")
    outside_proj = tmp_path / "outside-projects" / "p" / "escape.jsonl"
    outside_proj.parent.mkdir(parents=True)
    outside_proj.write_text('{"escape":1}\n{"escape":2}\n', encoding="utf-8")
    (containers / "c-symproj" / "claude").mkdir(parents=True)
    (containers / "c-symproj" / "claude" / "projects").symlink_to(
        tmp_path / "outside-projects"
    )

    home_agy_tr = (
        tmp_path
        / ".gemini"
        / "antigravity-cli"
        / "brain"
        / home_agy_sid
        / ".system_generated"
        / "logs"
        / "transcript_full.jsonl"
    )
    home_agy_tr.parent.mkdir(parents=True)
    home_agy_tr.write_text(
        '{"type":"USER_INPUT","content":"home agy 1"}\n'
        '{"type":"PLANNER_RESPONSE","response":"home agy 2"}\n',
        encoding="utf-8",
    )

    roots = (
        tmp_path
        / ".gemini"
        / "antigravity-cli"
        / "brain"
        / "*"
        / ".system_generated"
        / "logs"
        / "transcript_full.jsonl",
        containers / "[!_]*" / "claude" / "projects",
        containers / "[!_]*" / "codex" / "sessions",
        containers
        / "[!_]*"
        / "gemini"
        / "antigravity-cli"
        / "brain"
        / "*"
        / ".system_generated"
        / "logs"
        / "transcript_full.jsonl",
    )
    for sid, tr in (
        (claude_sid, claude_tr),
        (codex_sid, codex_tr),
        (agy_sid, agy_tr),
        (home_agy_sid, home_agy_tr),
    ):
        batch = FileSessionTarget.from_input(tr).read()
        assert batch is not None
        excerpt = batch.source_excerpt(2, 2)
        assert excerpt is not None
        loc = batch.source_locator(2, 2, excerpt, session_id=sid)
        res = resolve_session_source_excerpt(
            parse_source_locator(loc), transcript_roots=roots
        )
        assert res.found is True
        assert res.excerpt == excerpt
        assert res.resolved_path == str(tr)

    for skipped_sid, skipped_tr in (
        ("template", ignored_under),
        ("escape", outside_proj),
    ):
        skipped_batch = FileSessionTarget.from_input(skipped_tr).read()
        assert skipped_batch is not None
        skipped_ex = skipped_batch.source_excerpt(2, 2)
        assert skipped_ex is not None
        skipped_loc = skipped_batch.source_locator(
            2, 2, skipped_ex, session_id=skipped_sid
        )
        assert (
            resolve_session_source_excerpt(
                parse_source_locator(skipped_loc), transcript_roots=roots
            ).reason
            == "source_not_found"
        )

    direct_dir = tmp_path / "archive-direct"
    direct_sid = "55555555-5555-4555-8555-555555555555"
    direct_file = direct_dir / "claude" / "2026-12-10" / f"{direct_sid}.jsonl"
    direct_file.parent.mkdir(parents=True)
    direct_line1 = '{"type":"user","content":"direct\u0085nel\u2028header"}'
    direct_line2 = '{"type":"assistant","content":"direct archived line2"}'
    direct_data = f"{direct_line1}\n{direct_line2}\n"
    direct_file.write_text(direct_data, encoding="utf-8")
    direct_h8 = header_hash8_bytes(direct_data.encode("utf-8"))
    direct_loc = format_file_source_locator(
        direct_h8, 2, 2, direct_line2, session_id=direct_sid
    )
    direct_res = resolve_session_source_excerpt(
        parse_source_locator(direct_loc),
        transcript_roots=roots,
        archive_dir=direct_dir,
    )
    assert direct_res.found is True
    assert direct_res.excerpt == direct_line2
    assert direct_res.resolved_path == f"archive:session:{direct_sid}"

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
    packed_sid = "66666666-6666-4666-8666-666666666666"
    packed_data = (
        '{"type":"user","message":{"role":"user","content":"packed\u0085h"}}\n'
        '{"type":"assistant","message":{"role":"assistant","content":"packed ok"}}\n'
    )
    packed_origin = tmp_path / ".claude" / "projects" / "p" / f"{packed_sid}.jsonl"
    packs.packed(
        tmp_path,
        packed_origin,
        provider="claude",
        data=packed_data,
        uid=packed_sid,
    )
    packed_h8 = header_hash8_bytes(packed_data.encode("utf-8"))
    packed_line2 = packed_data.split("\n")[1]
    packed_loc = format_file_source_locator(
        packed_h8, 2, 2, packed_line2, session_id=packed_sid
    )
    packed_res = resolve_session_source_excerpt(
        parse_source_locator(packed_loc), transcript_roots=roots
    )
    assert packed_res.found is True
    assert packed_res.excerpt == packed_line2
    assert packed_res.resolved_path == f"archive:session:{packed_sid}"

    wrong_hash_loc = format_file_source_locator(
        "00000000", 2, 2, packed_line2, session_id=packed_sid
    )
    assert (
        resolve_session_source_excerpt(
            parse_source_locator(wrong_hash_loc), transcript_roots=roots
        ).reason
        == "source_not_found"
    )

    oob_loc = format_file_source_locator(
        packed_h8, 9, 9, packed_line2, session_id=packed_sid
    )
    assert (
        resolve_session_source_excerpt(
            parse_source_locator(oob_loc), transcript_roots=roots
        ).reason
        == "line_range_out_of_bounds"
    )

    file_only_loc = format_file_source_locator(packed_h8, 2, 2, packed_line2)
    assert (
        resolve_session_source_excerpt(
            parse_source_locator(file_only_loc), transcript_roots=roots
        ).reason
        == "source_not_found"
    )

    assert (
        resolve_session_source_excerpt(
            parse_source_locator(packed_loc),
            transcript_roots=roots,
            archive_index=tmp_path / "missing-index.tsv",
        ).reason
        == "source_error"
    )
