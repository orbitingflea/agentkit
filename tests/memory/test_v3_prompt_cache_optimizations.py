"""Tests for selector Wave-0 prompt ordering and extractor prompt-caching control."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest

from agentkit import agent
from agentkit.agent import FileSessionTarget, LaunchConfig
from agentkit.memory import (
    ORGANIZER_ENV_VAR,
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
    encode_base32,
    extract_session,
    format_channel,
    format_item,
    init_v3_pool,
    load_selector_snapshot,
)
from agentkit.memory._builtin_runner import _BuiltinPassRunner
from agentkit.memory._compactor_context import RunAccumulator, load_pool_snapshot
from agentkit.memory._compactor_scheduler import CompactorState, CompactorUnit
from agentkit.memory._compactor_wake import Wake, WakeError
from agentkit.memory._selector_format import (
    _est_tokens,
    available_input_tokens,
    format_catalog_line,
    format_turn_context,
    paginate_root_requests,
)

SRC = "session:sess-pc@a1b2c3d4#L1-L2#sha:0123456789ab"
TS = "2026-12-20T12:00:00Z"


def _sid(n: int) -> str:
    return f"s-03k9ma1{encode_base32(n, 4)}"


def _write_item(
    pool_root: Path,
    item_id: str,
    *,
    keywords: str = "cache, selector",
    summary: str = "Shared buffer entry",
    body: str = "Keep shared prefixes ahead of per-turn dynamic context.",
) -> None:
    init_v3_pool(pool_root, Pool.SYNCED)
    raw = format_item(
        item_id, keywords, summary, [SRC], body, as_of="2026-12-20", recorded_at=TS
    )
    (pool_root / "v3" / "items" / f"{item_id}.md").write_text(raw, encoding="utf-8")


def _write_channel(pool_root: Path, slug: str, label: str, members: list[str]) -> None:
    init_v3_pool(pool_root, Pool.SYNCED)
    (pool_root / "v3" / "channels" / f"{slug}.md").write_text(
        format_channel(slug, label, "matched", "2026-12-20", members, pool=Pool.SYNCED),
        encoding="utf-8",
    )


def test_selector_root_places_l0_buffer_in_system_prompt_before_turn_context(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    s_buf, s_ch = _sid(1), _sid(2)
    _write_item(synced, s_buf, keywords="buffer, l0", summary="Buffered fact")
    _write_item(synced, s_ch, keywords="backend", summary="Backend fact")
    _write_channel(synced, "backend", "Backend services", [s_ch])

    snap = load_selector_snapshot(StoreLayout(synced=synced), state_dir=state)
    buf_items = [
        (
            s_buf,
            format_catalog_line(
                s_buf, "2026-12-20", "buffer, l0", "Buffered fact", is_buffer=True
            ),
        )
    ]
    ctx_a = format_turn_context("/repo/a", "repo-a", "First turn prompt", "delta A")
    ctx_b = format_turn_context("/repo/b", "repo-b", "Second turn prompt", "delta B")

    pages_a = paginate_root_requests(
        [snap.routing.channels["backend"]], buf_items, ctx_a
    )
    pages_b = paginate_root_requests(
        [snap.routing.channels["backend"]], buf_items, ctx_b
    )
    assert len(pages_a) == 1 and len(pages_b) == 1
    pa, pb = pages_a[0], pages_b[0]

    assert pa.system_prompt == pb.system_prompt
    assert "Matched channels:" in pa.system_prompt
    assert "- backend: Backend services" in pa.system_prompt
    assert "Newly buffered items (L0):" in pa.system_prompt
    assert s_buf in pa.system_prompt
    assert pa.system_prompt.index("Matched channels:") < pa.system_prompt.index(
        "Newly buffered items (L0):"
    )

    assert "Newly buffered items (L0):" not in pa.user_prompt
    assert s_buf not in pa.user_prompt
    assert "First turn prompt" in pa.user_prompt
    assert "Second turn prompt" in pb.user_prompt
    assert pa.item_ids == frozenset({s_buf})


def test_selector_root_buffer_only_and_multi_page_stay_in_system_prompt_and_budget() -> (
    None
):
    buf_items = [
        (
            _sid(i),
            format_catalog_line(
                _sid(i),
                "2026-12-20",
                f"topic-{i}, " + "k" * 40,
                f"Buffered item {i} " + "v" * 50,
                is_buffer=True,
            ),
        )
        for i in range(1, 12)
    ]
    turn_ctx = format_turn_context("/work/app", "app", "Check cache order", "recent")
    budget = available_input_tokens(500)
    pages = paginate_root_requests([], buf_items, turn_ctx, max_input_tokens=500)
    assert len(pages) >= 2
    seen_ids: set[str] = set()
    for page in pages:
        assert _est_tokens(page.system_prompt) + _est_tokens(page.user_prompt) <= budget
        assert "(none on this page)" in page.system_prompt
        assert "Newly buffered items (L0):" in page.system_prompt
        assert "Newly buffered items (L0):" not in page.user_prompt
        assert "Check cache order" in page.user_prompt
        seen_ids.update(page.item_ids)
    assert seen_ids == {iid for iid, _ in buf_items}


@pytest.mark.parametrize("runner_kind", ["claude", "codex", "agy"])
def test_extractor_builtin_runner_disables_prompt_caching_for_all_providers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner_kind: Literal["claude", "codex", "agy"],
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    tr = tmp_path / "ext.jsonl"
    tr.write_text(
        json.dumps({"role": "user", "ts": TS, "content": "Always verify cache flags."})
        + "\n",
        encoding="utf-8",
    )
    captured_configs: list[LaunchConfig] = []

    class FakeSession:
        def __init__(self, config: LaunchConfig, workspace: Any, **kwargs: Any) -> None:
            captured_configs.append(config)
            self.session_id: str | None = None

        def turn(self, prompt: str, *, tags: Any = None) -> Any:
            self.session_id = "sid-ext"
            rec = SimpleNamespace(
                ok=True,
                reply="[]",
                error_kind=None,
                error_message="",
                native_session_id=self.session_id,
            )
            return SimpleNamespace(record=rec, ledger_error=None)

    monkeypatch.setattr(agent, "Session", FakeSession)

    cfg = HostConfig(
        host=HostIdentity(id="h1", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced), state_dir=state, sources=SourcesConfig()
        ),
        extractor=ExtractorConfig(
            profile=SeatProfile("extractor", runner_kind, "m-ext", "medium"),
            idle_fallback_seconds=0.0,
        ),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(),
        custom_runners={},
    )
    out = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr)],
        session="sess-ext-pc",
        config=cfg,
        state_dir=state,
        auto_commit=False,
    )
    assert out.status == "noop"
    assert len(captured_configs) == 1
    assert captured_configs[0].runner == runner_kind
    assert captured_configs[0].prompt_caching is False
    assert dict(captured_configs[0].extra_env) == {ORGANIZER_ENV_VAR: "1"}


def test_extractor_custom_runner_receives_prompt_caching_false_and_compactor_keeps_true(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    tr = tmp_path / "custom.jsonl"
    tr.write_text(
        json.dumps({"role": "user", "ts": TS, "content": "Custom extractor turn."})
        + "\n",
        encoding="utf-8",
    )

    ext_requests: list[OrganizerRequest] = []

    def fake_ext(req: OrganizerRequest) -> OrganizerResult:
        ext_requests.append(req)
        return OrganizerResult(reply="[]")

    cfg = HostConfig(
        host=HostIdentity(id="h1", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced), state_dir=state, sources=SourcesConfig()
        ),
        extractor=ExtractorConfig(
            profile=SeatProfile("ext", "custom", "m-ext", "low"),
            idle_fallback_seconds=0.0,
        ),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(
            enabled=True,
            profile=SeatProfile("cmp", "claude", "claude-opus-5-5", "high"),
        ),
        custom_runners={},
    )
    out = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr)],
        session="sess-custom-pc",
        config=cfg,
        state_dir=state,
        runner_override={"custom": fake_ext},
        auto_commit=False,
    )
    assert out.status == "noop"
    assert len(ext_requests) == 1
    assert ext_requests[0].prompt_caching is False

    captured_builtin: list[LaunchConfig] = []

    def fake_run(prompt: str, *, config: LaunchConfig, **kwargs: Any) -> Any:
        captured_builtin.append(config)
        return SimpleNamespace(
            record=SimpleNamespace(
                ok=False,
                reply=None,
                error_kind="runner_error",
                error_message="stop",
            ),
            ledger_error=None,
        )

    monkeypatch.setattr(agent, "run", fake_run)
    snap = load_pool_snapshot(synced, Pool.SYNCED, synced_root=None, state_dir=state)
    assert cfg.compactor.profile is not None
    wake = Wake(
        unit=CompactorUnit("buffer", Pool.SYNCED, "test"),
        pool_root=synced,
        synced_root=None,
        state=CompactorState(),
        config=cfg,
        seat=cfg.compactor.profile,
        runner=_BuiltinPassRunner(),
        state_dir=state,
        now=1_700_000_000.0,
        acc=RunAccumulator(),
    )
    with pytest.raises(WakeError, match="stop"):
        wake.run_page(snap, "slice", "msg")
    assert len(captured_builtin) == 1
    assert captured_builtin[0].prompt_caching is True
