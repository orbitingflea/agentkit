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
from agentkit.agent import resolve_session_source_excerpt
from agentkit.memory import resolve_source

UID = "aaaa1111-1111-4111-8111-111111111111"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _locator(raw: str, line: int, *, session_id: str | None) -> str:
    return format_file_source_locator(
        header_hash8_bytes(raw.encode("utf-8")),
        line,
        line,
        raw.splitlines()[line - 1],
        session_id=session_id,
    )


def _setup_pack_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("T3CODE_BASE_DIR", str(tmp_path))
    (tmp_path / "packs").mkdir()
    _write(
        tmp_path / ".agentkit" / "config.json",
        json.dumps(
            {
                "transcriptArchive": {
                    "dir": "~/direct",
                    "index": "~/index",
                    "packDir": "~/packs",
                }
            }
        ),
    )


@pytest.mark.parametrize(
    "provider,name,data",
    [
        (
            "claude",
            packs.NAME,
            (
                '{"type":"user","message":{"role":"user","content":"c-hdr"}}\n'
                '{"type":"assistant","message":{"role":"assistant","content":"c-rule"}}\n'
            ),
        ),
        (
            "codex",
            f"rollout-2026-12-01-{packs.NATIVE}.jsonl",
            (
                '{"type":"response_item","payload":{"type":"message","role":"user","content":"x-hdr"}}\n'
                '{"type":"response_item","payload":{"type":"message","role":"assistant","content":"x-rule"}}\n'
            ),
        ),
        (
            "antigravity",
            "transcript_full.jsonl",
            (
                '{"type":"USER_INPUT","step_index":0,"content":"a-hdr"}\n'
                '{"type":"PLANNER_RESPONSE","step_index":1,"content":"a-rule"}\n'
            ),
        ),
    ],
)
def test_packed_archive_fallback_resolves_native_session_across_providers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    name: str,
    data: str,
) -> None:
    _setup_pack_home(tmp_path, monkeypatch)
    origin = tmp_path / provider / packs.NATIVE / name
    packs.packed(tmp_path, origin, provider=provider, data=data)

    res = resolve_source(
        _locator(data, 2, session_id=packs.NATIVE), transcript_roots=()
    )
    assert res.verified is True
    assert res.resolved_path == f"archive:{origin}"
    assert res.excerpt == data.splitlines()[1]

    res_file_only = resolve_source(
        _locator(data, 2, session_id=None), transcript_roots=()
    )
    assert res_file_only.verified is False
    assert res_file_only.reason == "source_not_found"


def test_archive_dir_fallback_live_precedence_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    arc = tmp_path / "archive"
    live_root = tmp_path / "live"
    pad = '{"hdr":"' + ("X" * 4096) + '"}\n'
    arc_text = pad + '{"line":"arc-line2"}\n{"line":"arc-line3"}\n'

    _write(arc / "claude" / "2026-12-05" / UID / f"{UID}.jsonl", arc_text)
    res_arc = resolve_session_source_excerpt(
        parse_source_locator(_locator(arc_text, 2, session_id=UID)),
        archive_dir=arc,
    )
    assert res_arc.found is True
    assert res_arc.excerpt == '{"line":"arc-line2"}'
    assert res_arc.resolved_path is not None and res_arc.resolved_path.startswith(
        "archive:"
    )

    res_oob = resolve_session_source_excerpt(
        parse_source_locator(
            format_file_source_locator(
                header_hash8_bytes(arc_text.encode("utf-8")),
                10,
                10,
                "missing",
                session_id=UID,
            )
        ),
        archive_dir=arc,
    )
    assert res_oob.found is False and res_oob.reason == "line_range_out_of_bounds"

    _write(live_root / f"{UID}.jsonl", pad + '{"line":"live-only"}\n')
    res_live_oob = resolve_session_source_excerpt(
        parse_source_locator(_locator(arc_text, 3, session_id=UID)),
        transcript_roots=(live_root,),
        archive_dir=arc,
    )
    assert res_live_oob.found is False
    assert res_live_oob.reason == "line_range_out_of_bounds"

    res_broken = resolve_session_source_excerpt(
        parse_source_locator(_locator(arc_text, 2, session_id=UID)),
        archive_dir=tmp_path / "missing-arc",
    )
    assert res_broken.found is False and res_broken.reason == "source_not_found"
