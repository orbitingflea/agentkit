"""Tests for pre-filtering work-token wake estimation and optional-agentkit compatibility."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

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
    drain_all,
    handle_agentkit_hook_payload,
    init_v3_pool,
)
from agentkit.memory._bookmarks import (
    bookmark_path,
    capture_batch,
    load_bookmark,
    record_transcript_trigger,
    transcript_key,
)
from agentkit.memory._drain import _drain_transcript
from agentkit.memory._transcript_io import (
    transcript_sources,
    transcript_view,
)
from agentkit.memory._transcript_window import unextracted_readable_tokens


def _cfg(
    synced: Path,
    state: Path,
    *,
    delta_tokens_threshold: int = 200,
    idle_fallback_seconds: float = 600.0,
) -> HostConfig:
    prof = SeatProfile(name="ext-prof", runner="fake", model="m", effort="low")
    return HostConfig(
        host=HostIdentity(id="h1", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced), state_dir=state, sources=SourcesConfig()
        ),
        extractor=ExtractorConfig(
            profile=prof,
            delta_tokens_threshold=delta_tokens_threshold,
            idle_fallback_seconds=idle_fallback_seconds,
            max_concurrency=0,
        ),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(),
        custom_runners={},
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _claude_rows(
    tool_output: str,
    *,
    assistant_reply: str = "Done.",
    include_meta: bool = False,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if include_meta:
        rows.append(
            {
                "type": "user",
                "isMeta": True,
                "message": {"role": "user", "content": "m" * 4_000},
            }
        )
    rows.extend(
        [
            {"type": "user", "message": {"role": "user", "content": "Check file."}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu-1",
                            "name": "Read",
                            "input": {"path": "/a.py"},
                        }
                    ],
                },
            },
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu-1",
                            "is_error": False,
                            "content": tool_output,
                        }
                    ],
                },
            },
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": assistant_reply}],
                },
            },
        ]
    )
    return rows


def test_wake_uses_prefiltered_work_while_keeping_trace_extraction_window(
    tmp_path: Path,
) -> None:
    pytest.importorskip("agentkit")
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    layout = StoreLayout(synced=synced)
    paths = HostPaths(layout=layout, state_dir=state)
    cfg = _cfg(synced, state, delta_tokens_threshold=200, idle_fallback_seconds=600.0)

    marker = "SUCCESSFUL_TOOL_OUTPUT_MARKER"
    tr = _write_jsonl(
        tmp_path / "claude.jsonl",
        _claude_rows(f"{marker} " + "x" * 2_000),
    )
    src = next(transcript_sources(tr))
    assert src is not None
    events, work_tokens = transcript_view(src, 0)
    trace_tokens = unextracted_readable_tokens(events, 0)
    assert trace_tokens < 50
    assert work_tokens >= 500

    handle_agentkit_hook_payload(
        {
            "event": "Stop",
            "agent": "claude",
            "launch": "t3-thread",
            "session_id": "s-claude",
            "stop_hook_active": False,
            "transcript_path": str(tr),
        },
        paths,
        spawn_on_stop=False,
    )
    key = transcript_key(layout, tr)
    bm = load_bookmark(bookmark_path(state, key))
    assert bm is not None and bm.stop_at is not None

    prompts: list[str] = []

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        prompts.append(req.prompt)
        return OrganizerResult(reply="[]")

    out = _drain_transcript(
        key,
        state_dir=state,
        config=cfg,
        runner_override={"fake": _runner},
        now_fn=lambda: (bm.stop_at or 0.0) + 1.0,
    )
    assert out.status == "noop" and out.windows_processed == 1
    assert len(prompts) == 1
    assert marker not in prompts[0]
    assert "[NEW CONTENT TO EXTRACT]" in prompts[0]
    assert "Check file." in prompts[0]

    bm_after = load_bookmark(bookmark_path(state, key))
    assert bm_after is not None and bm_after.extracted_through_byte == tr.stat().st_size
    with tr.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "type": "user",
                    "message": {"role": "user", "content": "Tiny follow-up."},
                }
            )
            + "\n"
        )
    record_transcript_trigger(
        state, layout, tr, session="s-claude", stop_at=2_000.0, now=2_000.0
    )
    out_small = _drain_transcript(
        key,
        state_dir=state,
        config=cfg,
        runner_override={"fake": lambda _r: pytest.fail("must wait for idle fallback")},
        now_fn=lambda: 2_010.0,
    )
    assert out_small.status == "noop"


def test_codex_and_agy_control_excluded_and_tool_outputs_trigger_wake(
    tmp_path: Path,
) -> None:
    pytest.importorskip("agentkit")
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    layout = StoreLayout(synced=synced)
    cfg = _cfg(synced, state, delta_tokens_threshold=200, idle_fallback_seconds=600.0)

    codex_small = _write_jsonl(
        tmp_path / "codex_small.jsonl",
        [
            {
                "type": "response_item",
                "timestamp": "2026-12-17T10:00:00Z",
                "payload": {
                    "type": "message",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "d" * 8_000}],
                },
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-17T10:00:01Z",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "# AGENTS.md instructions\n" + "a" * 8_000,
                        },
                        {"type": "input_text", "text": "Hi."},
                    ],
                },
            },
        ],
    )
    k_cx = record_transcript_trigger(
        state, layout, codex_small, session="s-cx", stop_at=1_000.0, now=1_000.0
    )
    out_defer = _drain_transcript(
        k_cx,
        state_dir=state,
        config=cfg,
        runner_override={"fake": lambda _r: pytest.fail("control must not wake early")},
        now_fn=lambda: 1_010.0,
    )
    assert out_defer.status == "noop"

    with codex_small.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "type": "response_item",
                    "timestamp": "2026-12-17T10:00:02Z",
                    "payload": {
                        "type": "function_call_output",
                        "call_id": "c1",
                        "output": "Exit code: 0\n" + "o" * 2_000,
                    },
                }
            )
            + "\n"
        )
    ran_cx: list[bool] = []
    out_cx = _drain_transcript(
        k_cx,
        state_dir=state,
        config=cfg,
        runner_override={
            "fake": lambda _r: (ran_cx.append(True), OrganizerResult(reply="[]"))[1]
        },
        now_fn=lambda: 1_010.0,
    )
    assert ran_cx == [True] and out_cx.windows_processed == 1

    agy_tr = _write_jsonl(
        tmp_path / "transcript_full.jsonl",
        [
            {
                "step_index": 0,
                "source": "SYSTEM_SDK",
                "type": "SYSTEM_MESSAGE",
                "status": "DONE",
                "content": "s" * 8_000,
            },
            {
                "step_index": 1,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "status": "DONE",
                "content": "Inspect logs.",
            },
            {
                "step_index": 2,
                "source": "MODEL",
                "type": "GENERIC",
                "status": "DONE",
                "content": "Command exited with code 0.\n" + "g" * 2_000,
            },
        ],
    )
    k_agy = record_transcript_trigger(
        state, layout, agy_tr, session="s-agy", stop_at=1_000.0, now=1_000.0
    )
    ran_agy: list[bool] = []
    out_agy = _drain_transcript(
        k_agy,
        state_dir=state,
        config=cfg,
        runner_override={
            "fake": lambda _r: (ran_agy.append(True), OrganizerResult(reply="[]"))[1]
        },
        now_fn=lambda: 1_010.0,
    )
    assert ran_agy == [True] and out_agy.windows_processed == 1


def test_no_unread_trace_events_clears_trigger_without_waking(tmp_path: Path) -> None:
    pytest.importorskip("agentkit")
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    layout = StoreLayout(synced=synced)

    tr = _write_jsonl(
        tmp_path / "post_bm.jsonl",
        [
            {"type": "user", "message": {"role": "user", "content": "Initial."}},
            {
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "is_error": False,
                            "content": "r" * 2_000,
                        }
                    ],
                },
            },
        ],
    )
    key = record_transcript_trigger(
        state, layout, tr, session="s-none", stop_at=100.0, now=100.0
    )
    bm_file = bookmark_path(state, key)
    bm = load_bookmark(bm_file)
    assert bm is not None
    batch = capture_batch(bm_file, bm)
    assert batch is not None
    batch.publish(1)

    summary = drain_all(state, spawn=False, now=200.0)
    assert summary["spawned"] == []
    bm_cleared = load_bookmark(bm_file)
    assert bm_cleared is not None and bm_cleared.stop_at is None


def test_older_agentkit_without_estimate_event_work_tokens_and_no_agentkit_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_agentkit = pytest.importorskip("agentkit")
    tr = _write_jsonl(tmp_path / "compat.jsonl", _claude_rows("z" * 2_000))
    src = next(transcript_sources(tr))
    assert src is not None

    older = types.SimpleNamespace(
        decode_transcript_bytes=real_agentkit.decode_transcript_bytes,
        filter_session_events=real_agentkit.filter_session_events,
    )
    monkeypatch.setitem(sys.modules, "agentkit", older)
    _, work_old = transcript_view(src, 0)
    assert work_old >= 500

    monkeypatch.setitem(sys.modules, "agentkit", None)
    events_none, work_none = transcript_view(src, 0)
    assert work_none >= 500
    assert any("Check file." in ev.text for ev in events_none)


def test_missing_agentkit_fallback_wakes_on_prefiltered_tool_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "agentkit", None)
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    layout = StoreLayout(synced=synced)
    cfg = _cfg(synced, state, delta_tokens_threshold=200, idle_fallback_seconds=600.0)

    tr = _write_jsonl(tmp_path / "no_agentkit.jsonl", _claude_rows("z" * 2_000))
    key = record_transcript_trigger(
        state, layout, tr, session="s-no-aa", stop_at=1_000.0, now=1_000.0
    )
    ran: list[bool] = []
    out = _drain_transcript(
        key,
        state_dir=state,
        config=cfg,
        runner_override={
            "fake": lambda _r: (ran.append(True), OrganizerResult(reply="[]"))[1]
        },
        now_fn=lambda: 1_005.0,
    )
    assert ran == [True] and out.windows_processed == 1


def test_successful_output_is_counted_once_across_drains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _cfg(synced, state)
    output = "x" * 2000 + "\u2028more content"
    rows = _claude_rows(output)[:3]
    path = _write_jsonl(tmp_path / "work.jsonl", rows)
    events = [
        types.SimpleNamespace(kind="user", text="Check file.", line=1),
        types.SimpleNamespace(kind="tool_call", text="Read file", line=2),
        types.SimpleNamespace(kind="tool_result", output=output, line=3),
    ]
    decoder = types.SimpleNamespace(
        decode_transcript_bytes=lambda data, path: events,
        filter_session_events=lambda data, view: [
            e for e in data if e.kind != "tool_result"
        ],
        estimate_event_work_tokens=lambda e: 500 if e.kind == "tool_result" else 1,
    )
    monkeypatch.setitem(sys.modules, "agentkit", decoder)
    key = record_transcript_trigger(
        state, cfg.paths.layout, path, session="test", stop_at=1000, now=1000
    )
    prompts: list[str] = []

    def run(req: OrganizerRequest) -> OrganizerResult:
        prompts.append(req.prompt)
        return OrganizerResult(reply="[]")

    result = _drain_transcript(
        key,
        state_dir=state,
        config=cfg,
        runner_override={"fake": run},
        now_fn=lambda: 1001,
    )
    assert result.windows_processed == 1
    assert (
        len(prompts) == 1
        and "Check file." in prompts[0]
        and "x" * 2000 not in prompts[0]
    )
    events.append(types.SimpleNamespace(kind="assistant", text="Done.", line=4))
    _write_jsonl(path, _claude_rows(output))
    source = next(transcript_sources(path))
    bm = load_bookmark(bookmark_path(state, key))
    assert source is not None and bm is not None
    line = source.raw_bytes.count(b"\n", 0, bm.extracted_through_byte)
    assert len(source.raw_lines) == 4 and line == 3
    _, work = transcript_view(source, line)
    assert work == 1


@pytest.mark.parametrize("line,text", [(1, "  "), (3, "out of range")])
def test_wake_requires_a_renderable_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: int, text: str
) -> None:
    source = next(transcript_sources(_write_jsonl(tmp_path / "t.jsonl", [{}, {}])))
    assert source is not None
    trace = types.SimpleNamespace(line=line, kind="user", text=text)
    output = types.SimpleNamespace(line=2, kind="tool_result", output="x" * 2000)
    decoder = types.SimpleNamespace(
        decode_transcript_bytes=lambda data, path: [trace, output],
        filter_session_events=lambda events, view: [trace],
        estimate_event_work_tokens=lambda event: 500,
    )
    monkeypatch.setitem(sys.modules, "agentkit", decoder)
    events, work = transcript_view(source, 0)
    assert not events and not work
