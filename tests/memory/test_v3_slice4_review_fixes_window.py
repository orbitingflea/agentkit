"""Targeted regression tests for transcript decoding, windowing, overlap, and evidence (#262, #428)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentkit.memory import (
    CompactorConfig,
    ExtractorConfig,
    HostConfig,
    HostIdentity,
    HostPaths,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    WriteLintConfig,
    extract_session,
    init_v3_pool,
)
from agentkit.memory._bookmarks import (
    REVIEW_NEEDED_FILENAME,
    bookmark_path,
    load_bookmark,
    record_transcript_trigger,
    transcript_key,
)
from agentkit.memory._transcript_io import transcript_sources, transcript_view
from agentkit.memory._transcript_window import (
    build_next_window,
    estimate_tokens,
    unextracted_readable_tokens,
    verify_quote_in_window,
)


def _cfg(
    synced: Path, state: Path, *, step_tokens: int = 200, overlap_tokens: int = 300
) -> HostConfig:
    ext = SeatProfile(name="ext", runner="fake", model="m", effort="low")
    return HostConfig(
        host=HostIdentity(id="h1", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced), state_dir=state, sources=SourcesConfig()
        ),
        extractor=ExtractorConfig(
            profile=ext,
            chunk_step_tokens=step_tokens,
            chunk_overlap_tokens=overlap_tokens,
            idle_fallback_seconds=0.0,
        ),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(),
        custom_runners={},
    )


def _draft(quote: str, *, line_start: int, line_end: int) -> dict[str, Any]:
    return {
        "pool": "synced",
        "keywords": "rule, test",
        "summary": "Durable rule summary",
        "body": "Always apply the verified rule consistently across sessions.",
        "evidence": [{"line_start": line_start, "line_end": line_end, "quote": quote}],
    }


def test_262_428_codex_payload_metadata_fallback_and_zero_toctou_bytes_decode(
    tmp_path: Path,
) -> None:
    codex_tr = tmp_path / "codex.jsonl"
    codex_quote = "Codex payload rule: keep hooks deterministic."
    top_level_quote = "Top-level text preserved when payload is metadata-only."
    codex_tr.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "timestamp": "2026-12-13T10:00:00Z",
                        "type": "event_msg",
                        "payload": {"type": "token_count", "total": 999},
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-12-13T10:01:00Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": codex_quote}],
                        },
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-12-13T10:02:00Z",
                        "role": "user",
                        "text": top_level_quote,
                        "payload": {"meta": "ignored-metadata-only-dict"},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    src = next(transcript_sources(codex_tr))
    assert src is not None and src.raw_bytes

    # #428: Deleting/overwriting live file after transcript_sources does NOT affect decode!
    codex_tr.write_text(
        '{"role":"user","text":"mutated after read"}\n', encoding="utf-8"
    )
    events, _ = transcript_view(src, 0)
    assert len(events) == 2
    assert any(codex_quote in e.text for e in events)
    assert any(top_level_quote in e.text for e in events)
    assert all("mutated after read" not in e.text for e in events)

    # Bookmark past end_line returns None cleanly.
    win_past = build_next_window(
        src,
        events,
        through_line=len(src.raw_lines) + 5,
        step_tokens=1000,
        overlap_tokens=0,
    )
    assert win_past is None


def test_i17_i21_i23_i30_i38_i41_window_cjk_overlap_and_evidence_guards(
    tmp_path: Path,
) -> None:
    tr = tmp_path / "cjk.jsonl"
    cjk_line = {
        "role": "user",
        "hidden_meta": "SECRET_METADATA_FIELD_NEVER_RENDERED",
        "text": "开头" + "中" * 400 + "结尾",
    }
    line2 = {"role": "assistant", "text": "Second line durable rule about timeouts..."}
    tr.write_text(
        json.dumps(cjk_line, ensure_ascii=False) + "\n" + json.dumps(line2) + "\n",
        encoding="utf-8",
    )
    src = next(transcript_sources(tr))
    assert src is not None
    events, _ = transcript_view(src, 0)

    # Oversized CJK line head+tail truncates rendered text (no hidden_meta) within budget.
    w1 = build_next_window(
        src,
        events,
        through_line=0,
        step_tokens=150,
        overlap_tokens=0,
    )
    assert w1 is not None and w1.has_more is True
    assert w1.new_end_line == 1
    assert "SECRET_METADATA_FIELD_NEVER_RENDERED" not in w1.new_text
    assert "[... truncated ...]" in w1.new_text
    assert estimate_tokens(w1.new_text) <= 160

    for quote in ("...", "truncated", "中 [...", "中" * 160):
        assert not verify_quote_in_window(w1, line_start=1, line_end=1, quote=quote)[0]
    for quote in ("开头", "结尾"):
        assert verify_quote_in_window(w1, line_start=1, line_end=1, quote=quote)[0]

    # I30: quote present only in hidden raw JSON metadata fails verify_quote_in_window!
    ok_meta, _, _ = verify_quote_in_window(
        w1, line_start=1, line_end=1, quote="SECRET_METADATA_FIELD_NEVER_RENDERED"
    )
    assert ok_meta is False

    # Whole-line unextracted_readable_tokens counts only events after through_line.
    assert unextracted_readable_tokens(events, through_line=0) == (
        estimate_tokens(events[0].text) + estimate_tokens(events[1].text)
    )
    assert unextracted_readable_tokens(events, through_line=1) == estimate_tokens(
        events[1].text
    )

    # I21: overlap caps preceding oversized event to overlap_tokens.
    w2 = build_next_window(
        src,
        events,
        through_line=1,
        step_tokens=200,
        overlap_tokens=50,
    )
    assert w2 is not None and w2.chunk_start_line == 1
    assert estimate_tokens(w2.overlap_text.removeprefix("[L1] ")) <= 50
    assert verify_quote_in_window(w2, line_start=2, line_end=2, quote="...")[0]

    # I23: draft grounded solely in read-only preceding overlap is rejected!
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    tr_ov = tmp_path / "ov.jsonl"
    old_quote = "Older window rule already extracted before."
    new_quote = "New window rule discovered just now."
    tr_ov.write_text(
        json.dumps({"role": "user", "text": old_quote + " " + "x " * 250})
        + "\n"
        + json.dumps({"role": "user", "text": new_quote + " " + "y " * 250})
        + "\n",
        encoding="utf-8",
    )
    calls = 0

    def ov_runner(_req: OrganizerRequest) -> OrganizerResult:
        nonlocal calls
        calls += 1
        if calls == 1:
            return OrganizerResult(reply="[]")
        return OrganizerResult(
            reply=json.dumps([_draft(old_quote, line_start=1, line_end=2)])
        )

    out = extract_session(
        synced,
        None,
        transcripts=[tr_ov],
        session="s-ov",
        config=_cfg(synced, state, step_tokens=200, overlap_tokens=300),
        state_dir=state,
        runner_override={"fake": ov_runner},
        auto_commit=False,
    )
    assert out.status == "noop" and out.review_needed_count == 1
    rn = json.loads(
        (state / REVIEW_NEEDED_FILENAME).read_text(encoding="utf-8").splitlines()[0]
    )
    assert "NEW CONTENT TO EXTRACT" in rn["error"]


def test_incomplete_trailing_line_skipped_and_later_transcript_read_under_lock(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    layout = StoreLayout(synced=synced)
    cfg = _cfg(synced, state, step_tokens=2000, overlap_tokens=0)

    tr_partial = tmp_path / "partial.jsonl"
    tr_partial.write_text(
        json.dumps({"role": "user", "text": "Complete line one."})
        + '\n{"role":"user","text":"unfinished',
        encoding="utf-8",
    )
    src = next(transcript_sources(tr_partial))
    assert src is not None
    assert len(src.raw_lines) == 1
    events, _ = transcript_view(src, 0)
    assert len(events) == 1

    prompts_partial: list[str] = []
    extract_session(
        synced,
        None,
        transcripts=[tr_partial],
        session="s-part",
        config=cfg,
        state_dir=state,
        runner_override={
            "fake": lambda req: (
                prompts_partial.append(req.prompt),
                OrganizerResult(reply="[]"),
            )[1]
        },
        auto_commit=False,
    )
    bm_part = load_bookmark(bookmark_path(state, transcript_key(layout, tr_partial)))
    assert bm_part is not None and bm_part.extracted_through_byte == len(src.raw_bytes)

    tr_partial.write_text(
        json.dumps({"role": "user", "text": "Complete line one."})
        + "\n"
        + json.dumps({"role": "user", "text": "Finished line two."})
        + "\n",
        encoding="utf-8",
    )
    extract_session(
        synced,
        None,
        transcripts=[tr_partial],
        session="s-part",
        config=cfg,
        state_dir=state,
        runner_override={
            "fake": lambda req: (
                prompts_partial.append(req.prompt),
                OrganizerResult(reply="[]"),
            )[1]
        },
        auto_commit=False,
    )
    assert any("Finished line two." in p for p in prompts_partial)

    tr1 = tmp_path / "first.jsonl"
    tr2 = tmp_path / "second.jsonl"
    tr1.write_text(
        json.dumps({"role": "user", "text": "First transcript line."}) + "\n",
        encoding="utf-8",
    )
    tr2.write_text(
        json.dumps({"role": "user", "text": "Second transcript initial."}) + "\n",
        encoding="utf-8",
    )
    k2 = record_transcript_trigger(
        state, layout, tr2, session="s-multi", stop_at=100.0, now=100.0
    )
    seen_multi: list[str] = []

    def _multi_runner(req: OrganizerRequest) -> OrganizerResult:
        seen_multi.append(req.prompt)
        if "First transcript line." in req.prompt:
            with tr2.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps({"role": "user", "text": "Appended late to second."})
                    + "\n"
                )
            record_transcript_trigger(
                state, layout, tr2, session="s-multi", stop_at=200.0, now=200.0
            )
        return OrganizerResult(reply="[]")

    extract_session(
        synced,
        None,
        transcripts=[tr1, tr2],
        session="s-multi",
        config=cfg,
        state_dir=state,
        runner_override={"fake": _multi_runner},
        auto_commit=False,
    )
    assert any("Appended late to second." in p for p in seen_multi)
    bm2 = load_bookmark(bookmark_path(state, k2))
    assert (
        bm2 is not None
        and bm2.extracted_through_byte == tr2.stat().st_size
        and bm2.stop_at is None
    )


def test_short_nonempty_evidence_quotes_accepted_while_empty_and_mismatched_rejected(
    tmp_path: Path,
) -> None:
    tr = tmp_path / "short_quotes.jsonl"
    tr.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "role": "user",
                        "text": "暂时启用旧缓存，后面再看效果。 " + ("填充 " * 120),
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "role": "user",
                        "text": "这个开关暂时保留，等确认后再删。 " + ("细节 " * 120),
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    src = next(transcript_sources(tr))
    assert src is not None
    events, _ = transcript_view(src, 0)
    win = build_next_window(
        src, events, through_line=0, step_tokens=1000, overlap_tokens=0
    )
    assert win is not None

    ok_short, raw_slice, err_short = verify_quote_in_window(
        win, line_start=1, line_end=1, quote="暂时"
    )
    assert ok_short is True and err_short == ""
    assert "暂时" in raw_slice

    ok_empty, _, err_empty = verify_quote_in_window(
        win, line_start=1, line_end=1, quote="   \n\t "
    )
    assert ok_empty is False and "cannot be empty" in err_empty

    ok_miss, _, err_miss = verify_quote_in_window(
        win, line_start=1, line_end=1, quote="永久"
    )
    assert ok_miss is False and "not found verbatim" in err_miss

    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    calls = 0

    def short_runner(req: OrganizerRequest) -> OrganizerResult:
        nonlocal calls
        calls += 1
        if calls == 1:
            return OrganizerResult(
                reply=json.dumps([_draft("暂时", line_start=1, line_end=1)])
            )
        if calls == 2:
            return OrganizerResult(
                reply=json.dumps(
                    [
                        _draft("暂时", line_start=2, line_end=2),
                        _draft("旧缓存", line_start=1, line_end=2),
                        _draft("   ", line_start=2, line_end=2),
                    ]
                )
            )
        assert "evidence quote cannot be empty" in req.prompt
        assert "NEW CONTENT TO EXTRACT" in req.prompt
        return OrganizerResult(reply="[]")

    out = extract_session(
        synced,
        None,
        transcripts=[tr],
        session="s-short",
        config=_cfg(synced, state, step_tokens=200, overlap_tokens=300),
        state_dir=state,
        runner_override={"fake": short_runner},
        auto_commit=False,
    )
    assert out.status == "applied"
    assert len(out.created_ids) == 2
    assert out.review_needed_count == 0
    assert calls == 3

    calls_fail = 0
    synced2, state2 = tmp_path / "synced2", tmp_path / "state2"
    init_v3_pool(synced2, Pool.SYNCED)

    def mismatch_runner(_req: OrganizerRequest) -> OrganizerResult:
        nonlocal calls_fail
        calls_fail += 1
        if calls_fail == 1:
            return OrganizerResult(reply="[]")
        return OrganizerResult(
            reply=json.dumps([_draft("旧缓存", line_start=1, line_end=2)])
        )

    out2 = extract_session(
        synced2,
        None,
        transcripts=[tr],
        session="s-short-ov",
        config=_cfg(synced2, state2, step_tokens=200, overlap_tokens=300),
        state_dir=state2,
        runner_override={"fake": mismatch_runner},
        auto_commit=False,
    )
    assert out2.status == "noop" and out2.review_needed_count == 1
    rn = json.loads(
        (state2 / REVIEW_NEEDED_FILENAME).read_text(encoding="utf-8").splitlines()[0]
    )
    assert "NEW CONTENT TO EXTRACT" in rn["error"]
