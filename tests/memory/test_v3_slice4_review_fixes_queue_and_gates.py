"""Targeted regression tests for drain slots, partial commit, hooks, and redirect gates (#181)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from agentkit.agent import FileSessionTarget
from agentkit.memory import (
    CompactorConfig,
    ExtractorConfig,
    FileOp,
    GateError,
    HostConfig,
    HostIdentity,
    HostPaths,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    PublishRequest,
    RedirectEntry,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    WriteLintConfig,
    append_item,
    format_redirects,
    handle_agentkit_hook_payload,
    init_v3_pool,
    mint_repo_source,
    nudge_organizer,
    publish,
    show_source,
)
from agentkit.memory._bookmarks import bookmark_path, target_key
from agentkit.memory._drain import _drain_transcript, _run_lock_path
from agentkit.memory._locks import _probe_run_lock
from agentkit.memory._slots import acquire_slot_blocking


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    ).stdout


def _cfg(
    synced: Path,
    state: Path,
    *,
    step_tokens: int = 30_000,
    max_concurrency: int = 0,
    profile_name: str = "ext-prof",
) -> HostConfig:
    prof = SeatProfile(name=profile_name, runner="fake", model="m", effort="low")
    return HostConfig(
        host=HostIdentity(id="h1", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced), state_dir=state, sources=SourcesConfig()
        ),
        extractor=ExtractorConfig(
            profile=prof,
            chunk_step_tokens=step_tokens,
            chunk_overlap_tokens=0,
            idle_fallback_seconds=0.0,
            max_concurrency=max_concurrency,
        ),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(),
        custom_runners={},
    )


def _write_tr(path: Path, text: str) -> Path:
    path.write_text(
        json.dumps({"role": "user", "ts": "2026-12-13T10:00:00Z", "content": text})
        + "\n",
        encoding="utf-8",
    )
    return path


def test_181_slot_acquisition_oserror_returns_runner_failed_and_releases_run_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    tr = _write_tr(tmp_path / "t.jsonl", "Slot acquisition error test.")
    nudge_organizer(
        synced,
        session="s-slot",
        targets=[FileSessionTarget.from_input(tr)],
        state_dir=state,
        spawn=False,
        now=10.0,
    )
    key = target_key(StoreLayout(synced=synced), FileSessionTarget.from_input(tr))

    monkeypatch.setattr(
        "agentkit.memory._drain.acquire_slot_blocking",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("slot directory unusable")),
    )
    out = _drain_transcript(
        key,
        state_dir=state,
        config=_cfg(synced, state, max_concurrency=1),
        now_fn=lambda: 20.0,
    )
    assert out.status == "runner_failed"
    assert "concurrency slot error" in out.error_message
    assert _probe_run_lock(_run_lock_path(state, key))


def test_slot_released_on_extract_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    tr = _write_tr(tmp_path / "t.jsonl", "Slot release regression test.")
    nudge_organizer(
        synced,
        session="s-slot-rel",
        targets=[FileSessionTarget.from_input(tr)],
        state_dir=state,
        spawn=False,
        now=10.0,
    )
    key = target_key(StoreLayout(synced=synced), FileSessionTarget.from_input(tr))

    monkeypatch.setattr(
        "agentkit.memory._drain.extract_batches",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("extract crash")),
    )
    out = _drain_transcript(
        key,
        state_dir=state,
        config=_cfg(synced, state, max_concurrency=1),
        now_fn=lambda: 20.0,
    )
    assert out.status == "runner_failed"
    assert "extract crash" in out.error_message

    lease = acquire_slot_blocking(state / "slots", 1, poll_interval=0.01)
    assert lease.slot == 0
    lease.release()


def test_i28_partial_window_commit_on_failure(tmp_path: Path) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    synced.mkdir()
    _git(synced, "init", "-q")
    _git(synced, "config", "user.name", "Tester")
    _git(synced, "config", "user.email", "tester@example.com")
    init_v3_pool(synced, Pool.SYNCED)
    _git(synced, "add", "v3")
    _git(synced, "commit", "-qm", "init")

    q1 = "Window one fact persisted before window two fails."
    tr = tmp_path / "multi.jsonl"
    tr.write_text(
        json.dumps({"role": "user", "content": q1 + " " + "x " * 400})
        + "\n"
        + json.dumps({"role": "user", "content": "Window two fact " + "y " * 400})
        + "\n",
        encoding="utf-8",
    )
    nudge_organizer(
        synced,
        session="s-part",
        targets=[FileSessionTarget.from_input(tr)],
        state_dir=state,
        spawn=False,
        now=10.0,
    )
    key = target_key(StoreLayout(synced=synced), FileSessionTarget.from_input(tr))
    calls = 0

    def partial_fail(_req: OrganizerRequest) -> OrganizerResult:
        nonlocal calls
        calls += 1
        if calls == 1:
            return OrganizerResult(
                reply=json.dumps(
                    [
                        {
                            "pool": "synced",
                            "keywords": "window, partial",
                            "summary": "Window one fact persisted",
                            "body": "Window one fact committed even when window two fails.",
                            "evidence": [{"line_start": 1, "line_end": 1, "quote": q1}],
                        }
                    ]
                )
            )
        return OrganizerResult(
            error_kind="runner_error", error_message="window 2 failed"
        )

    out = _drain_transcript(
        key,
        state_dir=state,
        config=_cfg(synced, state, step_tokens=200),
        runner_override={"fake": partial_fail},
        now_fn=lambda: 20.0,
    )
    assert out.status == "runner_failed"
    assert len(out.changed_files) == 1
    assert _git(synced, "status", "--porcelain").strip() == ""


def test_i36_hostpaths_and_stop_records_bookmark(
    tmp_path: Path,
) -> None:
    roots = (tmp_path / "tr_root",)
    hp = HostPaths(
        layout=StoreLayout(),
        state_dir=tmp_path,
        nudge_on_stop=True,
        launches=("t3-thread",),
        sources=SourcesConfig(transcript_roots=roots),
    )
    assert hp.sources.transcript_roots == roots
    assert hp.launches == ("t3-thread",)

    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    tr = _write_tr(tmp_path / "hook.jsonl", "Hook stop records bookmark.")
    paths = HostPaths(layout=StoreLayout(synced=synced), state_dir=state)
    res = handle_agentkit_hook_payload(
        {
            "event": "Stop",
            "agent": "claude",
            "launch": "interactive-cli",
            "session_id": "s-i33",
            "stop_hook_active": False,
            "transcript_path": str(tr),
        },
        paths,
        spawn_on_stop=False,
    )
    assert res is None
    assert bookmark_path(
        state, target_key(StoreLayout(synced=synced), FileSessionTarget.from_input(tr))
    ).is_file()


def test_i05_i25_i34_redirect_gate_partial_split_and_malformed_row(
    tmp_path: Path,
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    code = tmp_path / "code"
    code.mkdir()
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)

    def _mk(name: str, text: str) -> str:
        (code / name).write_text(text + "\n", encoding="utf-8")
        return mint_repo_source(name, 1, 1, text)

    id_s1, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="s1",
        summary="S1.",
        sources=[_mk("1.txt", "Fact 1")],
        body="S1.",
        as_of="2026-12-13",
        auto_commit=False,
    )
    id_s2, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="s2",
        summary="S2.",
        sources=[_mk("2.txt", "Fact 2")],
        body="S2.",
        as_of="2026-12-13",
        auto_commit=False,
    )
    id_s3, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="s3",
        summary="S3.",
        sources=[_mk("3.txt", "Fact 3")],
        body="S3.",
        as_of="2026-12-13",
        auto_commit=False,
    )
    id_l1, _ = append_item(
        local,
        Pool.LOCAL,
        state_dir=state,
        host_tag="a1",
        keywords="l1",
        summary="L1.",
        sources=[_mk("l.txt", "Local")],
        body="L1.",
        as_of="2026-12-13",
        revises=[id_s1],
        synced_root=synced,
        auto_commit=False,
    )

    rlog = tmp_path / "receipts.jsonl"
    show_source(synced, local, id_l1, repo_root=code, receipt_log=rlog, state_dir=state)
    show_source(synced, local, id_s1, repo_root=code, receipt_log=rlog, state_dir=state)

    r_split = RedirectEntry(old_id=id_s1, new_ids=(id_s2, id_s3), date="2026-12-13")
    publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=state,
            ops=(
                FileOp(rel_path=f"v3/items/{id_s1}.md", content=None),
                FileOp(
                    rel_path="v3/redirects.tsv",
                    content=format_redirects([r_split]).encode("utf-8"),
                ),
            ),
            auto_commit=False,
        )
    )
    with pytest.raises(GateError, match=id_s2):
        publish(
            PublishRequest(
                pool=Pool.LOCAL,
                pool_root=local,
                state_dir=state,
                synced_root=synced,
                receipt_log=rlog,
                ops=(FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),),
                auto_commit=False,
            )
        )

    (synced / "v3" / "items" / f"{id_s3}.md").unlink()
    rlog2 = tmp_path / "receipts2.jsonl"
    show_source(
        synced, local, id_l1, repo_root=code, receipt_log=rlog2, state_dir=state
    )
    snap_res = show_source(
        synced, local, id_s1, repo_root=code, receipt_log=rlog2, state_dir=state
    )
    assert snap_res and snap_res[0].verified
    res_ok = publish(
        PublishRequest(
            pool=Pool.LOCAL,
            pool_root=local,
            state_dir=state,
            synced_root=synced,
            receipt_log=rlog2,
            ops=(FileOp(rel_path="v3/conflicts.json", content=b"[]\n"),),
            auto_commit=False,
        )
    )
    assert res_ok.status == "applied"

    valid_row = format_redirects(
        [RedirectEntry(old_id=id_s1, new_ids=(id_s2,), date="2026-12-13")]
    )
    (synced / "v3" / "redirects.tsv").write_text(
        valid_row + "bad corrupt garbage row\n", encoding="utf-8"
    )
    with pytest.raises(GateError, match="append-only"):
        publish(
            PublishRequest(
                pool=Pool.SYNCED,
                pool_root=synced,
                state_dir=state,
                ops=(FileOp(rel_path="v3/redirects.tsv", content=b""),),
                auto_commit=False,
            )
        )
    res_rep = publish(
        PublishRequest(
            pool=Pool.SYNCED,
            pool_root=synced,
            state_dir=state,
            ops=(
                FileOp(rel_path="v3/redirects.tsv", content=valid_row.encode("utf-8")),
            ),
            auto_commit=False,
        )
    )
    assert res_rep.status == "applied"
