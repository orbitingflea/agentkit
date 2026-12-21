"""Behavioral tests for `agentkit.memory.helper_plugin` on v3 pools."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

from agentkit.memory import (
    Pool,
    format_item,
    init_v3_pool,
    load_session_context,
    replay_session,
)
from agentkit.memory.helper_plugin import PLUGIN, handle, preamble, prompt, requests

S1 = "s-03k9ma10001"
S2 = "s-03k9ma10002"
S10 = "s-03k9ma1000a"
S999 = "s-03k9ma1zzzz"
L1 = "l-03k9ma10001"
L5 = "l-03k9ma10005"
SRC = "session:sess-1@a1b2c3d4#L1-L2#sha:0123456789ab"
TS = "2026-12-13T20:15:00Z"


class _Cursor(NamedTuple):
    path: Path
    total_lines: int
    size_bytes: int
    last_seen_line: int
    committed_line: int = 0
    delta: str = ""


class _Ctx(NamedTuple):
    events: tuple[dict[str, Any], ...]
    cursor: Any
    options: dict[str, Any]


def _write_item(
    pool_root: Path,
    item_id: str,
    *,
    keywords: str = "alpha, beta",
    summary: str = "Example summary",
    body: str = "Durable fact body.",
) -> Path:
    pool = Pool.SYNCED if item_id.startswith("s-") else Pool.LOCAL
    init_v3_pool(pool_root, pool)
    path = pool_root / "v3" / "items" / f"{item_id}.md"
    path.write_text(
        format_item(
            item_id, keywords, summary, [SRC], body, as_of="2026-12-13", recorded_at=TS
        ),
        encoding="utf-8",
    )
    return path


def _make_host_config(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state_dir = tmp_path / "state"
    cfg = tmp_path / "host.toml"
    cfg.write_text(
        f'[paths]\nsynced = "{synced}"\nlocal = "{local}"\nstate_dir = "{state_dir}"\n',
        encoding="utf-8",
    )
    return cfg, synced, local, state_dir


def _ok_record(
    reply: str,
    *,
    duration_ms: int = 1200,
    input_tokens: int = 50,
    cache_read_tokens: int = 9000,
    output_tokens: int = 40,
    context_tokens: int = 9050,
) -> SimpleNamespace:
    return SimpleNamespace(
        status="ok",
        reply=reply,
        error_kind=None,
        error_message="",
        duration_ms=duration_ms,
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=0,
            output_tokens=output_tokens,
            context_tokens=context_tokens,
        ),
    )


def _err_record(
    error_kind: str = "timed_out",
    error_message: str = "selector exceeded 60s",
    duration_ms: int = 60000,
) -> SimpleNamespace:
    return SimpleNamespace(
        status="error",
        reply=None,
        error_kind=error_kind,
        error_message=error_message,
        duration_ms=duration_ms,
        usage=SimpleNamespace(),
    )


def _read_selector_log(state_dir: Path) -> list[dict[str, Any]]:
    log_path = state_dir / "selector.jsonl"
    if not log_path.exists():
        return []
    return [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_plugin_contract_and_preamble_order(tmp_path: Path) -> None:
    assert PLUGIN.mcp_tools == ()
    assert PLUGIN.preamble is preamble
    assert PLUGIN.prompt is prompt
    assert PLUGIN.handle is handle
    assert PLUGIN.requests is requests

    cfg, synced, local, _ = _make_host_config(tmp_path)
    _write_item(synced, S10, keywords="ten", summary="Tenth synced")
    _write_item(synced, S2, keywords="two", summary="Second synced")
    _write_item(local, L5, keywords="five", summary="Fifth local")
    _write_item(local, L1, keywords="one", summary="First local")

    text = preamble(_Ctx(events=(), cursor=None, options={"host_config": str(cfg)}))
    item_lines = [line for line in text.splitlines() if line.startswith("- ")]
    assert item_lines == [
        f"- {S2}: two | Second synced",
        f"- {S10}: ten | Tenth synced",
        f"- {L1}: one | First local",
        f"- {L5}: five | Fifth local",
    ]


def test_handle_delivers_replays_and_logs_telemetry(tmp_path: Path) -> None:
    cfg, synced, local, state_dir = _make_host_config(tmp_path)
    _write_item(synced, S1, keywords="alpha", summary="Alpha rule")
    _write_item(local, L1, keywords="beta", summary="Beta fact")
    transcript = tmp_path / "sess.jsonl"
    transcript.write_text("{}\n", encoding="utf-8")

    ctx1 = _Ctx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": "sess-rot",
                "launch": "t3-thread",
                "cwd": str(tmp_path),
                "prompt": "Check rules",
                "transcript_path": str(transcript),
            },
        ),
        cursor=_Cursor(transcript, 2, 100, 0, delta="User: Check rules"),
        options={"host_config": str(cfg)},
    )
    posts1 = handle(ctx1, _ok_record(json.dumps({"ids": [S1, S999]})))
    assert len(posts1) == 1
    assert S1 in posts1[0].text
    assert S999 not in posts1[0].text
    posts1[0].on_delivered()
    assert load_session_context("sess-rot", state_dir=state_dir).injected == (S1,)

    posts2 = handle(ctx1, _ok_record(f'```json\n{{"ids": ["{S1}", "{L1}"]}}\n```'))
    assert len(posts2) == 1
    assert S1 not in posts2[0].text
    assert L1 in posts2[0].text
    posts2[0].on_delivered()
    assert load_session_context("sess-rot", state_dir=state_dir).injected == (S1, L1)

    replayed = replay_session(synced, local, session="sess-rot", state_dir=state_dir)
    assert {m.id for m in replayed.replayed_items} == {S1, L1}

    logs = _read_selector_log(state_dir)
    assert len(logs) == 2
    assert logs[0]["unknown_ids"] == [S999]
    assert logs[0]["newly_injected"] == [S1]
    assert logs[1]["newly_injected"] == [L1]


def test_error_and_empty_reply_fail_open_and_log_audit_row(tmp_path: Path) -> None:
    cfg, synced, _, state_dir = _make_host_config(tmp_path)
    _write_item(synced, S1)
    ctx = _Ctx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": "sess-err",
                "launch": "interactive-cli",
                "cwd": str(tmp_path),
                "prompt": "hello",
            },
        ),
        cursor=None,
        options={"host_config": str(cfg)},
    )
    assert handle(ctx, _err_record("timed_out", "60s timeout")) == ()
    assert handle(ctx, _ok_record("   ")) == ()
    assert load_session_context("sess-err", state_dir=state_dir).injected == ()
    logs = _read_selector_log(state_dir)
    assert [(r["status"], r["error_kind"]) for r in logs] == [
        ("error", "timed_out"),
        ("error", "empty_reply"),
    ]


def test_inbox_budget_overflow_keeps_unfitted_ids_uninjected(tmp_path: Path) -> None:
    cfg, synced, _, state_dir = _make_host_config(tmp_path)
    from agentkit.memory import encode_base32

    all_ids: list[str] = []
    for idx in range(1, 51):
        item_id = f"s-03k9ma1{encode_base32(idx, 4)}"
        all_ids.append(item_id)
        _write_item(
            synced,
            item_id,
            keywords=("kw-" + item_id + ", ") * 8 + "end",
            summary="Summary text " + ("y" * 120),
        )

    ctx = _Ctx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": "sess-cap",
                "launch": "t3-delegate",
                "cwd": str(tmp_path),
                "prompt": "Big task",
            },
        ),
        cursor=None,
        options={"host_config": str(cfg)},
    )
    posts1 = handle(ctx, _ok_record(json.dumps({"ids": all_ids})))
    assert len(posts1) == 1
    assert len(posts1[0].text) <= 8500
    posts1[0].on_delivered()

    injected_after_1 = load_session_context("sess-cap", state_dir=state_dir).injected
    assert 0 < len(injected_after_1) < len(all_ids)
    logs = _read_selector_log(state_dir)
    overflow_set = set(logs[0]["overflow_ids"])
    assert overflow_set.isdisjoint(injected_after_1)
    assert set(injected_after_1) | overflow_set == set(all_ids)


def test_selector_strips_raw_voice_placeholder_and_uses_transcribed_delta(
    tmp_path: Path,
) -> None:
    cfg, synced, _, _ = _make_host_config(tmp_path)
    _write_item(synced, S1, keywords="deploy, rule", summary="Deploy rule")
    transcript = tmp_path / "sess.jsonl"
    transcript.write_text("{}\n", encoding="utf-8")

    voice_only_ctx = _Ctx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": "sess-voice",
                "launch": "t3-thread",
                "cwd": str(tmp_path),
                "prompt": "[Voice](t3-context://v1/file/file_audio_1)",
            },
        ),
        cursor=_Cursor(transcript, 1, 50, 0, delta="User: Deploy after tests pass."),
        options={"host_config": str(cfg)},
    )
    rendered = prompt(voice_only_ctx)
    assert rendered is not None
    assert "t3-context://" not in rendered
    assert "[Voice]" not in rendered
    assert "Deploy after tests pass." in rendered

    placeholder_only_no_delta = _Ctx(
        events=voice_only_ctx.events,
        cursor=None,
        options={"host_config": str(cfg)},
    )
    assert prompt(placeholder_only_no_delta) is None
