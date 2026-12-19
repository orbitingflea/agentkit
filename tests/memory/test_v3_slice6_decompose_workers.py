"""Tests for bounded parallel batch execution (`--workers`) in Slice 6 decomposition."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from agentkit.memory import (
    AgentKitMemoryError,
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
    ValidationError,
    WriteLintConfig,
    load_pool_items,
)
from tools.rebuild_v3 import ChannelTaxonomy, TaxonomyChannel
from tools.rebuild_v3 import decompose as decompose_mod
from tools.rebuild_v3.cli import build_parser
from tools.rebuild_v3.cli import main as rebuild_cli_main
from tools.rebuild_v3.decompose import run_checkpointed_decomposition
from tools.rebuild_v3.report import generate_dry_run_report
from tools.rebuild_v3.taxonomy import save_taxonomy
from tools.rebuild_v3.v2_reader import load_all_v2_items


def _make_config(tmp_path: Path) -> HostConfig:
    seat = SeatProfile(name="strong", runner="mock", model="mock-strong", effort="high")
    return HostConfig(
        host=HostIdentity(id="test-host", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(
                synced=tmp_path / "live-synced", local=tmp_path / "live-local"
            ),
            state_dir=tmp_path / "live-state",
            sources=SourcesConfig(),
        ),
        extractor=ExtractorConfig(profile=seat),
        write_lint=WriteLintConfig(enabled=True, model_enabled=False),
        compactor=CompactorConfig(enabled=True, profile=seat),
        custom_runners=MappingProxyType({}),
    )


def _write_v2(
    pool_root: Path,
    item_id: str,
    *,
    keywords: str = "rule, topic",
    summary: str = "Summary",
    body: str = "Body fact.",
) -> None:
    d = pool_root / "items"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{item_id}.md").write_text(
        f'---\nid: {item_id}\nkeywords: "{keywords}"\nsummary: "{summary}"\n'
        f'sources:\n  - "session:legacy-{item_id}#1"\n---\n\n{body}\n',
        encoding="utf-8",
    )


def _taxonomy() -> ChannelTaxonomy:
    return ChannelTaxonomy(
        version=1,
        generated_at="2026-12-14T00:00:00Z",
        channels=(
            TaxonomyChannel(slug="global", label="Standing rules.", scan="always"),
            TaxonomyChannel(slug="ops", label="Operational notes.", scan="matched"),
        ),
    )


def _extract_batch_rows(prompt: str) -> list[dict[str, Any]]:
    marker = "Legacy batch items:\n"
    return list(json.loads(prompt.split(marker, 1)[1]))


def _migrated_reply(
    rows: list[dict[str, Any]],
    *,
    drop_ids: frozenset[str] = frozenset(),
) -> str:
    disps: list[dict[str, Any]] = []
    for row in rows:
        lid = row["legacy_id"]
        if lid in drop_ids:
            disps.append(
                {
                    "legacy_id": lid,
                    "action": "dropped",
                    "drop_reason": "obsolete progress note",
                    "atoms": [],
                }
            )
            continue
        disps.append(
            {
                "legacy_id": lid,
                "action": "migrated",
                "drop_reason": "",
                "atoms": [
                    {
                        "keywords": row["keywords"],
                        "summary": row["summary"],
                        "body": row["body"],
                        "channels": ["global"],
                        "sources": row["sources"],
                    }
                ],
            }
        )
    return json.dumps({"dispositions": disps})


@pytest.mark.parametrize("bad_workers", [0, -1, -5, False, True])
def test_workers_validation_rejects_invalid_values(
    tmp_path: Path, bad_workers: Any
) -> None:
    cfg = _make_config(tmp_path)
    v2_s = tmp_path / "v2-s"
    _write_v2(v2_s, "s-001")
    items = load_all_v2_items(v2_s, None, include_git_dates=False)
    stage_s = tmp_path / "stage-s"
    work_dir = tmp_path / "work"

    with pytest.raises(ValidationError, match="workers must be >= 1"):
        run_checkpointed_decomposition(
            items=items,
            taxonomy=_taxonomy(),
            staging_synced=stage_s,
            staging_local=None,
            work_dir=work_dir,
            config=cfg,
            workers=bad_workers,
            runner_override={"mock": lambda _r: OrganizerResult(reply="{}")},
        )
    assert not stage_s.exists()
    assert not work_dir.exists()


def test_parallel_workers_bounded_isolated_scratch_and_serialized_commits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_config(tmp_path)
    v2_s = tmp_path / "v2-s"
    for idx in range(1, 7):
        body = (
            "Refers to s-001 and dropped s-002."
            if idx == 6
            else f"Independent durable fact #{idx}."
        )
        _write_v2(v2_s, f"s-{idx:03d}", summary=f"Fact {idx}", body=body)
    items = load_all_v2_items(v2_s, None, include_git_dates=False)

    stage_s = tmp_path / "stage-s"
    work_dir = tmp_path / "work"
    barrier = threading.Barrier(3, timeout=5.0)
    lock = threading.Lock()
    state = {"active": 0, "max_active": 0, "barrier_hits": 0, "retry_once": True}
    seen_scratch_dirs: list[Path] = []
    commit_threads: list[threading.Thread] = []

    orig_mint = decompose_mod.mint_item_id
    orig_write_json = decompose_mod.atomic_write_json

    def _spy_mint(*args: Any, **kwargs: Any) -> str:
        commit_threads.append(threading.current_thread())
        return orig_mint(*args, **kwargs)

    def _spy_write_json(*args: Any, **kwargs: Any) -> None:
        commit_threads.append(threading.current_thread())
        orig_write_json(*args, **kwargs)

    monkeypatch.setattr(decompose_mod, "mint_item_id", _spy_mint)
    monkeypatch.setattr(decompose_mod, "atomic_write_json", _spy_write_json)

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        rows = _extract_batch_rows(req.prompt)
        lid = rows[0]["legacy_id"]
        assert req.stage_dir.is_dir()
        marker_file = req.stage_dir / "worker-probe.txt"
        assert not marker_file.exists()
        marker_file.write_text(lid, encoding="utf-8")

        with lock:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
            seen_scratch_dirs.append(req.stage_dir)
            should_sync = state["barrier_hits"] < 3
            if should_sync:
                state["barrier_hits"] += 1
        try:
            if should_sync:
                barrier.wait()
            assert marker_file.read_text(encoding="utf-8") == lid
            with lock:
                do_retry = lid == "s-003" and state["retry_once"]
                if do_retry:
                    state["retry_once"] = False
            if do_retry:
                return OrganizerResult(reply="not json")
            return OrganizerResult(
                reply=_migrated_reply(rows, drop_ids=frozenset({"s-002"}))
            )
        finally:
            with lock:
                state["active"] -= 1

    dres = run_checkpointed_decomposition(
        items=items,
        taxonomy=_taxonomy(),
        staging_synced=stage_s,
        staging_local=None,
        work_dir=work_dir,
        config=cfg,
        batch_size=1,
        workers=3,
        runner_override={"mock": _runner},
        checked_date="2026-12-14",
    )

    assert state["max_active"] == 3
    assert len(seen_scratch_dirs) == 7
    assert len(set(seen_scratch_dirs)) == 7
    assert all(not d.exists() for d in seen_scratch_dirs)
    assert commit_threads
    assert all(t is threading.main_thread() for t in commit_threads)

    assert dres.total_legacy == 6
    assert dres.processed_legacy == 6
    assert dres.migrated_legacy == 5
    assert dres.dropped_legacy == 1
    assert dres.emitted_items == 5
    assert dres.refs_rewritten == 1
    assert any("s-002 (dropped)" in d for d in dres.dangling_refs)
    assert dres.lint_report.ok

    staged_items = load_pool_items(stage_s, Pool.SYNCED)
    assert len(staged_items) == 5
    assert len({item.id for item in staged_items}) == 5
    s1_item = next(i for i in staged_items if "Fact 1" in i.summary)
    s6_item = next(i for i in staged_items if "Fact 6" in i.summary)
    assert s1_item.id in s6_item.body
    assert "s-001" not in s6_item.body

    ckpt_after = json.loads(
        (work_dir / "decompose-checkpoint.json").read_text(encoding="utf-8")
    )
    assert set(ckpt_after["dispositions"]) == {f"s-{i:03d}" for i in range(1, 7)}

    rep = generate_dry_run_report(
        legacy_items=items,
        staging_synced=stage_s,
        staging_local=None,
        work_dir=work_dir,
    )
    assert rep.ready_for_cutover is True


def test_parallel_partial_failure_stops_new_submissions_and_resumes_across_worker_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_config(tmp_path)
    v2_s = tmp_path / "v2-s"
    for idx in range(1, 5):
        _write_v2(v2_s, f"s-{idx:03d}", summary=f"Card {idx}", body=f"Fact {idx}.")
    items = load_all_v2_items(v2_s, None, include_git_dates=False)

    stage_s = tmp_path / "stage-s"
    work_dir = tmp_path / "work"
    release_s1 = threading.Event()
    lock = threading.Lock()
    called_ids: list[str] = []
    fail_s2 = {"flag": True}

    orig_wait = decompose_mod.wait

    def _spy_wait(fs: Any, **kwargs: Any) -> Any:
        done, not_done = orig_wait(fs, **kwargs)
        if any(f.exception() is not None for f in done):
            release_s1.set()
        return done, not_done

    monkeypatch.setattr(decompose_mod, "wait", _spy_wait)

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        rows = _extract_batch_rows(req.prompt)
        lid = rows[0]["legacy_id"]
        with lock:
            called_ids.append(lid)
        if lid == "s-002" and fail_s2["flag"]:
            fail_s2["flag"] = False
            return OrganizerResult(error_kind="timeout", error_message="batch 1 boom")
        if lid == "s-001":
            assert release_s1.wait(timeout=5.0)
        return OrganizerResult(reply=_migrated_reply(rows))

    with pytest.raises(AgentKitMemoryError, match="batch 1 boom"):
        run_checkpointed_decomposition(
            items=items,
            taxonomy=_taxonomy(),
            staging_synced=stage_s,
            staging_local=None,
            work_dir=work_dir,
            config=cfg,
            batch_size=1,
            workers=2,
            runner_override={"mock": _runner},
            checked_date="2026-12-14",
        )

    assert set(called_ids) == {"s-001", "s-002"}
    ckpt = json.loads(
        (work_dir / "decompose-checkpoint.json").read_text(encoding="utf-8")
    )
    assert sorted(ckpt["dispositions"]) == ["s-001"]
    assert ckpt["in_flight_batch"] is None
    assert ckpt["refs_rewritten"] is False

    called_ids.clear()
    dres = run_checkpointed_decomposition(
        items=items,
        taxonomy=_taxonomy(),
        staging_synced=stage_s,
        staging_local=None,
        work_dir=work_dir,
        config=cfg,
        batch_size=1,
        workers=1,
        runner_override={"mock": _runner},
        checked_date="2026-12-14",
    )
    assert called_ids == ["s-002", "s-003", "s-004"]
    assert dres.processed_legacy == 4
    assert dres.emitted_items == 4
    assert dres.lint_report.ok


def test_workers_1_checkpoint_resumes_cleanly_with_parallel_workers(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    v2_s = tmp_path / "v2-s"
    for idx in range(1, 5):
        _write_v2(v2_s, f"s-{idx:03d}", summary=f"Card {idx}", body=f"Fact {idx}.")
    items = load_all_v2_items(v2_s, None, include_git_dates=False)

    stage_s = tmp_path / "stage-s"
    work_dir = tmp_path / "work"
    fail_s2 = {"flag": True}
    resumed_ids: list[str] = []
    lock = threading.Lock()

    def _runner(req: OrganizerRequest) -> OrganizerResult:
        rows = _extract_batch_rows(req.prompt)
        lid = rows[0]["legacy_id"]
        with lock:
            resumed_ids.append(lid)
        if lid == "s-002" and fail_s2["flag"]:
            fail_s2["flag"] = False
            return OrganizerResult(error_kind="timeout", error_message="stop at b1")
        return OrganizerResult(reply=_migrated_reply(rows))

    with pytest.raises(AgentKitMemoryError, match="stop at b1"):
        run_checkpointed_decomposition(
            items=items,
            taxonomy=_taxonomy(),
            staging_synced=stage_s,
            staging_local=None,
            work_dir=work_dir,
            config=cfg,
            batch_size=1,
            workers=1,
            runner_override={"mock": _runner},
            checked_date="2026-12-14",
        )

    resumed_ids.clear()
    dres = run_checkpointed_decomposition(
        items=items,
        taxonomy=_taxonomy(),
        staging_synced=stage_s,
        staging_local=None,
        work_dir=work_dir,
        config=cfg,
        batch_size=1,
        workers=3,
        runner_override={"mock": _runner},
        checked_date="2026-12-14",
    )
    assert set(resumed_ids) == {"s-002", "s-003", "s-004"}
    assert dres.processed_legacy == 4
    assert dres.emitted_items == 4
    assert dres.lint_report.ok


def test_cli_decompose_workers_flag_default_execution_and_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parsed = build_parser().parse_args(
        ["decompose", "--taxonomy", "t.json", "--work-dir", "w", "--host", "h.toml"]
    )
    assert parsed.workers == 1

    v2_s = tmp_path / "v2-s"
    for idx in range(1, 5):
        _write_v2(v2_s, f"s-{idx:03d}", summary=f"Item {idx}", body=f"Body {idx}.")
    tax_path = tmp_path / "tax.json"
    save_taxonomy(tax_path, _taxonomy())

    runner_py = tmp_path / "parallel_runner.py"
    runner_py.write_text(
        "import json, threading\n"
        "from agentkit.memory import OrganizerResult\n"
        "_LOCK = threading.Lock()\n"
        "_SEEN = []\n"
        "def run(req):\n"
        "    assert req.stage_dir is not None and req.stage_dir.is_dir()\n"
        "    with _LOCK:\n"
        "        _SEEN.append(str(req.stage_dir))\n"
        "        assert len(_SEEN) == len(set(_SEEN))\n"
        "    rows = json.loads(req.prompt.split('Legacy batch items:\\n', 1)[1])\n"
        "    disps = [{\n"
        "        'legacy_id': r['legacy_id'], 'action': 'migrated', 'drop_reason': '',\n"
        "        'atoms': [{'keywords': r['keywords'], 'summary': r['summary'],\n"
        "                   'body': r['body'], 'channels': ['global'], 'sources': r['sources']}]\n"
        "    } for r in rows]\n"
        "    return OrganizerResult(reply=json.dumps({'dispositions': disps}))\n",
        encoding="utf-8",
    )
    host_toml = tmp_path / "host.toml"
    host_toml.write_text(
        '[host]\nid = "h1"\ntag = "a1"\n\n'
        f'[runners.par]\nfile = {json.dumps(str(runner_py))}\nfunc = "run"\n\n'
        '[profiles.p]\nrunner = "par"\nmodel = "m"\n\n'
        '[extractor]\nprofile = "p"\n',
        encoding="utf-8",
    )

    bad_rc = rebuild_cli_main(
        [
            "decompose",
            "--synced",
            str(v2_s),
            "--staging-synced",
            str(tmp_path / "bad-stage"),
            "--taxonomy",
            str(tax_path),
            "--work-dir",
            str(tmp_path / "bad-work"),
            "--host",
            str(host_toml),
            "--workers",
            "0",
        ]
    )
    assert bad_rc == 1
    assert "workers must be >= 1" in capsys.readouterr().err

    stage_s = tmp_path / "stage-s"
    work_dir = tmp_path / "work"
    rc = rebuild_cli_main(
        [
            "decompose",
            "--synced",
            str(v2_s),
            "--staging-synced",
            str(stage_s),
            "--taxonomy",
            str(tax_path),
            "--work-dir",
            str(work_dir),
            "--host",
            str(host_toml),
            "--batch-size",
            "1",
            "--workers",
            "2",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["processed_legacy"] == 4
    assert payload["emitted_items"] == 4
    assert payload["lint_ok"] is True
