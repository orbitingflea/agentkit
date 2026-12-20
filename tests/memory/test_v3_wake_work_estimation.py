"""Tests for pre-filtering work-token wake estimation and decoder fallback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import FileSessionCursor, FileSessionTarget, SessionEvent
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
    record_target_trigger,
    target_key,
)
from agentkit.memory._drain import _drain_transcript
from agentkit.memory._transcript_window import estimate_tokens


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
    tgt = FileSessionTarget.from_input(tr)
    batch0 = tgt.read()
    assert batch0 is not None
    trace_tokens = sum(estimate_tokens(ev.text) for ev in batch0.events)
    assert trace_tokens < 50
    assert batch0.unread_work_tokens >= 500

    handle_agentkit_hook_payload(
        {
            "event": "Stop",
            "agent": "claude",
            "launch": "interactive-cli",
            "session_id": "s-claude",
            "stop_hook_active": False,
            "transcript_path": str(tr),
        },
        paths,
        spawn_on_stop=False,
    )
    key = target_key(layout, tgt)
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
    assert (
        bm_after is not None
        and isinstance(bm_after.cursor, FileSessionCursor)
        and bm_after.cursor.byte_offset == tr.stat().st_size
    )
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
    record_target_trigger(
        state, layout, tgt, session="s-claude", stop_at=2_000.0, now=2_000.0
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
    k_cx = record_target_trigger(
        state,
        layout,
        FileSessionTarget.from_input(codex_small),
        session="s-cx",
        stop_at=1_000.0,
        now=1_000.0,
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
    k_agy = record_target_trigger(
        state,
        layout,
        FileSessionTarget.from_input(agy_tr),
        session="s-agy",
        stop_at=1_000.0,
        now=1_000.0,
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
    key = record_target_trigger(
        state,
        layout,
        FileSessionTarget.from_input(tr),
        session="s-none",
        stop_at=100.0,
        now=100.0,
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


def test_successful_output_is_counted_once_across_drains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentkit.agent import _session_stream_file as stream_file

    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    cfg = _cfg(synced, state)
    output = "x" * 2000 + "\u2028more content"
    rows = _claude_rows(output)[:3]
    path = _write_jsonl(tmp_path / "work.jsonl", rows)
    events = [
        SessionEvent(kind="user", text="Check file.", line=1),
        SessionEvent(kind="tool_call", text="Read file", line=2),
        SessionEvent(kind="tool_result", text="", output=output, line=3),
    ]
    monkeypatch.setattr(
        stream_file, "decode_transcript_bytes", lambda _d, **_k: tuple(events)
    )
    monkeypatch.setattr(
        stream_file,
        "filter_session_events",
        lambda data, _v: tuple(e for e in data if e.kind != "tool_result"),
    )
    monkeypatch.setattr(
        stream_file,
        "estimate_event_work_tokens",
        lambda e: 500 if e.kind == "tool_result" else 1,
    )
    tgt = FileSessionTarget.from_input(path)
    key = record_target_trigger(
        state, cfg.paths.layout, tgt, session="test", stop_at=1000, now=1000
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
    events.append(SessionEvent(kind="assistant", text="Done.", line=4))
    _write_jsonl(path, _claude_rows(output))
    bm = load_bookmark(bookmark_path(state, key))
    assert bm is not None and isinstance(bm.cursor, FileSessionCursor)
    next_batch = tgt.read(cursor=bm.cursor)
    assert next_batch is not None and next_batch.through_seq == 3
    assert next_batch.unread_work_tokens == 1


@pytest.mark.parametrize("line,text", [(1, "  "), (3, "out of range")])
def test_wake_requires_a_renderable_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: int, text: str
) -> None:
    from agentkit.agent import _session_stream_file as stream_file

    path = _write_jsonl(tmp_path / "t.jsonl", [{}, {}])
    trace = SessionEvent(line=line, kind="user", text=text)
    output = SessionEvent(line=2, kind="tool_result", text="", output="x" * 2000)
    monkeypatch.setattr(
        stream_file, "decode_transcript_bytes", lambda _d, **_k: (trace, output)
    )
    monkeypatch.setattr(stream_file, "filter_session_events", lambda _e, _v: (trace,))
    monkeypatch.setattr(stream_file, "estimate_event_work_tokens", lambda _e: 500)
    batch = FileSessionTarget.from_input(path).read()
    assert batch is not None and not batch.events and not batch.unread_work_tokens
