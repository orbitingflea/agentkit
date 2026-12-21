from __future__ import annotations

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

UID_CLAUDE = "aaaa1111-1111-4111-8111-111111111111"
UID_CODEX = "bbbb2222-2222-4222-8222-222222222222"
UID_AGY = "cccc3333-3333-4333-8333-333333333333"

archive = packs.archive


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


@pytest.mark.parametrize(
    ("provider", "uid", "rel", "text"),
    [
        ("claude", UID_CLAUDE, f"{UID_CLAUDE}.jsonl", packs.CLAUDE),
        ("codex", UID_CODEX, f"rollout-2026-12-01-{UID_CODEX}.jsonl", packs.CODEX),
        ("antigravity", UID_AGY, "transcript_full.jsonl", packs.AGY),
    ],
)
def test_native_session_falls_back_to_pack1_archive_across_providers(
    tmp_path: Path,
    provider: str,
    uid: str,
    rel: str,
    text: str,
) -> None:
    origin = tmp_path / "gone" / provider / uid / rel
    packs.packed(tmp_path, origin, provider=provider, uid=uid, rel=rel, data=text)

    loc = _locator(text, 2, session_id=uid)
    res = resolve_source(loc, transcript_roots=(tmp_path / "live",))
    assert res.verified is True
    assert res.excerpt == text.splitlines()[1]
    assert res.resolved_path == f"archive:{origin}"

    file_only = _locator(text, 2, session_id=None)
    res_file = resolve_source(file_only, transcript_roots=(tmp_path / "live",))
    assert res_file.verified is False
    assert res_file.reason == "source_not_found"


def test_live_precedence_archive_dir_and_error_reasons(tmp_path: Path) -> None:
    arc = tmp_path / "arc"
    archived_path = _write(
        arc / "claude" / "2026-12-01" / UID_CLAUDE / f"{UID_CLAUDE}.jsonl",
        packs.CLAUDE,
    )

    loc = _locator(packs.CLAUDE, 2, session_id=UID_CLAUDE)
    from_dir = resolve_session_source_excerpt(
        parse_source_locator(loc),
        transcript_roots=(tmp_path / "live",),
        archive_dir=arc,
    )
    assert from_dir.found is True
    assert from_dir.excerpt == packs.CLAUDE.splitlines()[1]
    assert from_dir.resolved_path == f"archive:{archived_path}"

    oob = resolve_session_source_excerpt(
        parse_source_locator(
            f"session:{UID_CLAUDE}@{header_hash8_bytes(packs.CLAUDE.encode())}#L1-L5#sha:000000000000"
        ),
        transcript_roots=(tmp_path / "live",),
        archive_dir=arc,
    )
    assert oob.found is False
    assert oob.reason == "line_range_out_of_bounds"

    wrong_hash = resolve_session_source_excerpt(
        parse_source_locator(f"session:{UID_CLAUDE}@00000000#L1#sha:000000000000"),
        transcript_roots=(tmp_path / "live",),
        archive_dir=arc,
    )
    assert wrong_hash.found is False
    assert wrong_hash.reason == "source_not_found"

    missing_arc = resolve_session_source_excerpt(
        parse_source_locator(loc),
        transcript_roots=(tmp_path / "live",),
        archive_dir=tmp_path / "unmounted",
    )
    assert missing_arc.found is False
    assert missing_arc.reason == "source_not_found"

    live_path = _write(tmp_path / "live" / f"{UID_CLAUDE}.jsonl", packs.CLAUDE)
    live_wins = resolve_session_source_excerpt(
        parse_source_locator(loc),
        transcript_roots=(tmp_path / "live",),
        archive_dir=arc,
    )
    assert live_wins.found is True
    assert live_wins.resolved_path == str(live_path)
