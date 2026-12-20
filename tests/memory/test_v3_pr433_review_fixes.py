"""Regression tests for PR #433 release review defects (I01, I05, I06, I08, I10, I12, I14, I15)."""

from __future__ import annotations

import datetime
import hashlib
import json
import subprocess
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

import pytest

from agentkit.agent import (
    FileSessionCursor,
    FileSessionTarget,
    SessionStreamBatch,
    SessionStreamEvent,
)
from agentkit.memory import (
    AgentKitMemoryError,
    CompactorConfig,
    ConflictRecord,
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
    append_item,
    compute_stats,
    encode_base32,
    format_channel,
    format_conflicts_json,
    format_item,
    init_v3_pool,
    load_routing,
    run_compactor,
    sync_synced_pool,
)
from agentkit.memory._compactor_exec import build_bounded_compactor_prompt
from agentkit.memory._overflow import commit_delivery, record_pending_delivery
from agentkit.memory._quota import load_profile_quota_not_before
from agentkit.memory._session_state import _append_jsonl
from agentkit.memory._stats_signals import compute_channel_signals
from agentkit.memory._sync_git_ops import read_git_v3_snapshot
from agentkit.memory._transcript_window import build_next_window, verify_quote_in_window
from agentkit.memory._write_lint import evaluate_soft_write_lint, log_write_lint_event
from agentkit.memory.helper_plugin import handle, requests
from tools.rebuild_v3 import ChannelTaxonomy, TaxonomyChannel
from tools.rebuild_v3.decompose import run_checkpointed_decomposition
from tools.rebuild_v3.report import generate_dry_run_report
from tools.rebuild_v3.v2_reader import load_all_v2_items


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _make_cfg(
    tmp_path: Path,
    *,
    synced: Path | None = None,
    local: Path | None = None,
    write_lint_model: bool = False,
) -> HostConfig:
    seat = SeatProfile(name="seat-a", runner="mock", model="m", effort="high")
    return HostConfig(
        host=HostIdentity(id="h1", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced, local=local),
            state_dir=tmp_path / "state",
            sources=SourcesConfig(),
        ),
        extractor=ExtractorConfig(profile=seat),
        write_lint=WriteLintConfig(
            enabled=True,
            model_enabled=write_lint_model,
            profile=seat if write_lint_model else None,
        ),
        compactor=CompactorConfig(enabled=True, profile=seat, min_gap_minutes=0),
        custom_runners=MappingProxyType({}),
    )


def test_i01_verified_excerpts_reach_model_verbatim_under_tight_budget() -> None:
    excerpt_a = "PARTNER_A_START " + ("alpha " * 300) + "PARTNER_A_END"
    excerpt_b = "PARTNER_B_START " + ("beta " * 300) + "PARTNER_B_END"
    verified = f"- s-00001a10001:\n{excerpt_a}\n- s-00001a10002:\n{excerpt_b}"
    prompt = build_bounded_compactor_prompt(
        pool=Pool.SYNCED,
        slice_text="Slice context " + ("word " * 400),
        verified_sources_text=verified,
        feedback_error="err " * 100,
        max_input_tokens=256,
    )
    assert excerpt_a in prompt
    assert excerpt_b in prompt


class _Ctx(NamedTuple):
    events: tuple[dict[str, Any], ...]
    cursor: Any
    options: dict[str, Any]
    final_round: bool = True


class _Rec(NamedTuple):
    status: str
    reply: str
    duration_ms: int = 5
    error_kind: str | None = None
    error_message: str = ""


class _BatchRes(NamedTuple):
    key: str
    record: _Rec


def test_i05_selector_logs_conflict_partner_and_deferred_deliveries(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED, checked_date="2026-12-15")
    s_a = f"s-03k9ma1{encode_base32(1, 4)}"
    s_b = f"s-03k9ma1{encode_base32(2, 4)}"
    s_def = f"s-03k9ma1{encode_base32(3, 4)}"
    revs: dict[str, str] = {}
    for sid, body in (
        (s_a, "Option A."),
        (s_b, "Option B."),
        (s_def, "Deferred item."),
    ):
        raw = format_item(
            sid,
            "k",
            f"Summary {sid}",
            ("repo:a.py#L1#sha:0123456789ab",),
            body,
            recorded_at="2026-12-15T00:00:00Z",
        )
        (synced / "v3" / "items" / f"{sid}.md").write_text(raw, encoding="utf-8")
        revs[sid] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel("global", "Global", "always", "2026-12-15", [s_a, s_b, s_def]),
        encoding="utf-8",
    )
    (synced / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [
                ConflictRecord(
                    id_a=s_a,
                    id_b=s_b,
                    rev_a=revs[s_a],
                    rev_b=revs[s_b],
                    noted_at="2026-12-15T00:00:00Z",
                )
            ]
        ),
        encoding="utf-8",
    )
    cfg_path = tmp_path / "host.toml"
    cfg_path.write_text(
        f'[host]\nid = "h"\ntag = "a1"\n[paths]\nsynced = "{synced}"\nstate_dir = "{state}"\n',
        encoding="utf-8",
    )
    sess_id = "sess-i05"
    record_pending_delivery(
        state,
        sess_id,
        "seed-tok",
        target_round=1,
        items=[],
        seen_conflicts={},
        deferred=[{"id": s_def, "grade": 3}],
    )
    commit_delivery(state, sess_id, "seed-tok")

    ctx = _Ctx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": sess_id,
                "cwd": str(tmp_path),
                "prompt": "Check rules",
            },
        ),
        cursor=None,
        options={"host_config": str(cfg_path)},
        final_round=True,
    )
    reqs = requests(ctx)
    assert [r.key for r in reqs] == ["global"]
    posts = handle(
        ctx,
        (_BatchRes("global", _Rec("ok", json.dumps({"picks": [[s_a, 3]]}))),),
    )
    assert len(posts) == 1
    posts[0].on_delivered()

    logs = [
        json.loads(ln)
        for ln in (state / "selector.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    logged_ids = {iid for row in logs for iid in row.get("newly_injected", [])}
    assert {s_a, s_b, s_def}.issubset(logged_ids)

    s_def2 = f"s-03k9ma1{encode_base32(4, 4)}"
    raw_def2 = format_item(
        s_def2,
        "k",
        f"Summary {s_def2}",
        ("repo:a.py#L1#sha:0123456789ab",),
        "Second deferred item.",
        recorded_at="2026-12-15T00:00:00Z",
    )
    (synced / "v3" / "items" / f"{s_def2}.md").write_text(raw_def2, encoding="utf-8")
    record_pending_delivery(
        state,
        sess_id,
        "seed-tok-2",
        target_round=3,
        items=[],
        seen_conflicts={},
        deferred=[{"id": s_def2, "grade": 3}],
    )
    commit_delivery(state, sess_id, "seed-tok-2")
    ctx2 = _Ctx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": sess_id,
                "cwd": str(tmp_path),
                "prompt": "Second turn without new selection",
            },
        ),
        cursor=None,
        options={"host_config": str(cfg_path)},
        final_round=True,
    )
    assert [r.key for r in requests(ctx2)] == ["root", "global"]
    posts2 = handle(
        ctx2,
        (
            _BatchRes("root", _Rec("ok", json.dumps({"channels": [], "picks": []}))),
            _BatchRes("global", _Rec("ok", json.dumps({"picks": []}))),
        ),
    )
    assert len(posts2) == 1
    posts2[0].on_delivered()

    logs2 = [
        json.loads(ln)
        for ln in (state / "selector.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    logged_ids2 = {iid for row in logs2 for iid in row.get("newly_injected", [])}
    assert s_def2 in logged_ids2

    read_ts = (
        datetime.datetime.now(datetime.UTC) + datetime.timedelta(seconds=5)
    ).isoformat()
    for iid in (s_b, s_def, s_def2):
        _append_jsonl(
            state,
            "telemetry.jsonl",
            {"ts": read_ts, "id": iid, "session": sess_id, "pool": "synced"},
        )
    routing = load_routing(synced, None, state_dir=state).pools[Pool.SYNCED]
    signals = compute_channel_signals(state, routing)
    assert signals["global"].miss_count_14d == 0


def _init_bare_and_clone(tmp_path: Path, *names: str) -> tuple[Path, list[Path]]:
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(bare)], check=True)
    clones: list[Path] = []
    for idx, name in enumerate(names):
        repo = tmp_path / name
        subprocess.run(["git", "clone", "-q", str(bare), str(repo)], check=True)
        _git(repo, "config", "user.name", name)
        _git(repo, "config", "user.email", f"{name}@test")
        if idx == 0:
            init_v3_pool(repo, Pool.SYNCED, checked_date="2026-12-15")
            _git(repo, "add", "-A")
            _git(repo, "commit", "-qm", "init")
            branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
            _git(repo, "push", "-q", "-u", "origin", branch)
        clones.append(repo)
    return bare, clones


def test_i06_push_timeout_returns_push_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, (repo,) = _init_bare_and_clone(tmp_path, "pool")
    state = tmp_path / "state"
    append_item(
        repo,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="k",
        summary="Local change",
        sources=("repo:a.py#L1#sha:0123456789ab",),
        body="Body.",
        auto_commit=True,
    )
    import agentkit.memory._git_commit as gc_mod

    orig_run_git = gc_mod._run_git

    def _timeout_push(
        r: str, args: list[str], env: dict[str, str]
    ) -> subprocess.CompletedProcess[str]:
        if args and args[0] == "push":
            raise subprocess.TimeoutExpired(cmd=["git", "push"], timeout=30.0)
        return orig_run_git(r, args, env)

    monkeypatch.setattr(gc_mod, "_run_git", _timeout_push)
    res = sync_synced_pool(repo, state_dir=state, auto_push=True)
    assert res.status == "push_failed"
    assert res.pushed is False
    assert "timed out" in res.error_message.lower()


def test_i08_dry_run_report_rejects_post_decompose_legacy_edit(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    v2_s = tmp_path / "v2-s"
    items_dir = v2_s / "items"
    items_dir.mkdir(parents=True)
    card_path = items_dir / "s-001.md"
    card_path.write_text(
        '---\nid: s-001\nkeywords: "k"\nsummary: "Orig"\nsources:\n  - "session:orig-s-001#1"\n---\n\nOriginal body.\n',
        encoding="utf-8",
    )
    tax = ChannelTaxonomy(
        version=1,
        generated_at="2026-12-15T00:00:00Z",
        channels=(TaxonomyChannel(slug="global", label="Global.", scan="always"),),
    )
    stage_s, work_dir = tmp_path / "stage-s", tmp_path / "work"
    orig_items = load_all_v2_items(v2_s, None, include_git_dates=False)

    def _runner(_req: OrganizerRequest) -> OrganizerResult:
        return OrganizerResult(
            reply=json.dumps(
                {
                    "dispositions": [
                        {
                            "legacy_id": "s-001",
                            "action": "migrated",
                            "atoms": [
                                {
                                    "keywords": "k",
                                    "summary": "Orig",
                                    "body": "Original body.",
                                    "channels": ["global"],
                                    "sources": ["session:orig-s-001#1"],
                                }
                            ],
                        }
                    ]
                }
            )
        )

    run_checkpointed_decomposition(
        items=orig_items,
        taxonomy=tax,
        staging_synced=stage_s,
        staging_local=None,
        work_dir=work_dir,
        config=cfg,
        runner_override={"mock": _runner},
        checked_date="2026-12-15",
    )
    rep_ok = generate_dry_run_report(
        legacy_items=orig_items,
        staging_synced=stage_s,
        staging_local=None,
        work_dir=work_dir,
    )
    assert rep_ok.ready_for_cutover is True

    card_path.write_text(
        '---\nid: s-001\nkeywords: "k"\nsummary: "Edited"\nsources:\n  - "session:orig-s-001#1"\n---\n\nUpdated body after decompose.\n',
        encoding="utf-8",
    )
    edited_items = load_all_v2_items(v2_s, None, include_git_dates=False)
    rep_stale = generate_dry_run_report(
        legacy_items=edited_items,
        staging_synced=stage_s,
        staging_local=None,
        work_dir=work_dir,
    )
    assert rep_stale.ready_for_cutover is False
    assert rep_stale.missing_dispositions == ("s-001",)
    assert "migrated" not in rep_stale.dispositions_summary
    assert rep_stale.samples[0].action == "missing"


def test_i10_window_groups_same_line_events_without_skipping_or_overwriting() -> None:
    raw_lines = (
        "line one short text",
        "line two first event and second event combined",
        "line three trailing text",
    )
    rows = (
        (1, "user: first line payload alpha beta", "2026-12-10", 20),
        (
            2,
            "assistant: first event on line two unique_alpha_token",
            "2026-12-11",
            67,
        ),
        (
            2,
            "tool_use: second event on line two unique_beta_token",
            "2026-12-12",
            67,
        ),
        (3, "user: third line closing", "2026-12-13", 92),
    )
    events = tuple(
        SessionStreamEvent(
            seq=seq,
            text=text,
            as_of=as_of,
            cursor_after=FileSessionCursor(byte_offset=offset),
        )
        for seq, text, as_of, offset in rows
    )
    stream = SessionStreamBatch(
        target=FileSessionTarget("/tmp/t.jsonl"),
        events=events,
        through_seq=0,
        unread_work_tokens=40,
        has_pending=False,
        end_cursor=FileSessionCursor(byte_offset=rows[-1][3]),
        quiet_stamp=(),
        source_id="12345678",
        source_lines=dict(enumerate(raw_lines, start=1)),
    )

    w1 = build_next_window(stream, through_line=0, step_tokens=24, overlap_tokens=0)
    assert w1 is not None
    assert w1.new_end_line == 1
    assert w1.has_more is True

    w2 = build_next_window(
        stream, through_line=w1.new_end_line, step_tokens=60, overlap_tokens=0
    )
    assert w2 is not None
    assert w2.new_start_line == 2
    ok_a, _, err_a = verify_quote_in_window(
        w2, line_start=2, line_end=2, quote="first event on line two unique_alpha_token"
    )
    ok_b, _, err_b = verify_quote_in_window(
        w2, line_start=2, line_end=2, quote="second event on line two unique_beta_token"
    )
    assert ok_a, err_a
    assert ok_b, err_b
    assert w2.line_dates[2] == "2026-12-12"


def test_i12_stats_filters_write_lint_by_pool(tmp_path: Path) -> None:
    synced, local = tmp_path / "synced", tmp_path / "local"
    init_v3_pool(synced, Pool.SYNCED, checked_date="2026-12-15")
    init_v3_pool(local, Pool.LOCAL, checked_date="2026-12-15")
    cfg = _make_cfg(tmp_path, synced=synced, local=local, write_lint_model=True)
    state = cfg.paths.state_dir

    log_write_lint_event(state, outcome="pass", pool=Pool.SYNCED, session="s1")
    log_write_lint_event(
        state,
        outcome="warn",
        pool=Pool.LOCAL,
        session="s1",
        rules=["multi_fact_bundle"],
    )
    log_write_lint_event(
        state,
        outcome="force",
        pool=Pool.LOCAL,
        session="s1",
        rules=["multi_fact_bundle"],
        force_reason="atomic",
    )
    evaluate_soft_write_lint(
        keywords="k",
        summary="s",
        body="b",
        config=cfg,
        state_dir=state,
        pool=Pool.LOCAL,
        runner_override={
            "mock": lambda _req: OrganizerResult(
                error_kind="timed_out", error_message="slow"
            )
        },
    )

    st_synced = compute_stats(synced, local, state_dir=state, pools=(Pool.SYNCED,))
    st_local = compute_stats(synced, local, state_dir=state, pools=(Pool.LOCAL,))
    assert st_synced["fidelity"]["write_lint"] == {
        "passed": 1,
        "warned": 0,
        "forced": 0,
        "by_rule": {},
        "errors_by_kind": {},
    }
    assert st_local["fidelity"]["write_lint"]["passed"] == 0
    assert st_local["fidelity"]["write_lint"]["warned"] == 1
    assert st_local["fidelity"]["write_lint"]["forced"] == 1
    assert st_local["fidelity"]["write_lint"]["errors_by_kind"] == {"timed_out": 1}


def test_i14_compactor_outage_retry_deadline_uses_failure_time(tmp_path: Path) -> None:
    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED, checked_date="2026-12-01")
    cfg = _make_cfg(tmp_path, synced=synced)
    append_item(
        synced,
        Pool.SYNCED,
        state_dir=cfg.paths.state_dir,
        host_tag="a1",
        keywords="k",
        summary="Item",
        sources=("repo:a.py#L1#sha:0123456789ab",),
        body="Body.",
        auto_commit=False,
    )
    clock = {"now": 1_700_000_000.0}

    def _slow_outage_runner(_req: OrganizerRequest) -> OrganizerResult:
        clock["now"] += 180.0
        return OrganizerResult(
            error_kind="quota_exhausted",
            error_message="429 rate limited",
            retry_after_s=60.0,
        )

    out = run_compactor(
        synced,
        None,
        pool=Pool.SYNCED,
        config=cfg,
        state_dir=cfg.paths.state_dir,
        mode="flush",
        runner_override={"mock": _slow_outage_runner},
        auto_commit=False,
        now_fn=lambda: clock["now"],
    )
    assert out.status == "runner_failed"
    assert cfg.compactor.profile is not None
    not_before = load_profile_quota_not_before(
        cfg.paths.state_dir,
        cfg.compactor.profile.name,
        now=1_700_000_200.0,
    )
    assert not_before is not None
    assert not_before >= 1_700_000_240.0


def test_i15_git_blob_read_failure_fails_loud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, (repo_a, repo_b) = _init_bare_and_clone(tmp_path, "a", "b")
    state_a, state_b = tmp_path / "sa", tmp_path / "sb"
    append_item(
        repo_a,
        Pool.SYNCED,
        state_dir=state_a,
        host_tag="a1",
        keywords="a",
        summary="Remote",
        sources=("repo:a.py#L1#sha:0123456789ab",),
        body="Remote body.",
        auto_commit=True,
    )
    _git(repo_a, "push", "-q")
    append_item(
        repo_b,
        Pool.SYNCED,
        state_dir=state_b,
        host_tag="b2",
        keywords="b",
        summary="Local",
        sources=("repo:b.py#L1#sha:abcdef012345",),
        body="Local body.",
        auto_commit=True,
    )

    import agentkit.memory._sync_git_ops as sgo_mod

    orig_sub_run = sgo_mod.subprocess.run

    def _fail_cat_file(*args: Any, **kwargs: Any) -> Any:
        cmd = args[0] if args else kwargs.get("args", ())
        if isinstance(cmd, list) and "cat-file" in cmd:
            return subprocess.CompletedProcess(
                cmd, returncode=128, stdout=b"", stderr=b"fatal: corrupt blob"
            )
        return orig_sub_run(*args, **kwargs)

    monkeypatch.setattr(sgo_mod.subprocess, "run", _fail_cat_file)
    with pytest.raises(AgentKitMemoryError, match="cat-file failed"):
        read_git_v3_snapshot(str(repo_b), "HEAD", "v3", {})

    head_before = _git(repo_b, "rev-parse", "HEAD")
    res = sync_synced_pool(repo_b, state_dir=state_b)
    assert res.status == "error"
    assert "cat-file failed" in res.error_message
    assert _git(repo_b, "rev-parse", "HEAD") == head_before
