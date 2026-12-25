"""Regression tests for Slice 2 store, routing, CLI, config, and drain review fixes."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from agentkit.agent import FileSessionCursor, FileSessionTarget
from agentkit.memory import (
    ConflictError,
    FileOp,
    OrganizerResult,
    Pool,
    PublishRequest,
    RedirectEntry,
    StoreLayout,
    ValidationError,
    _journal,
    append_item,
    default_state_dir,
    drain_all,
    format_channel,
    format_item,
    format_redirects,
    init_v3_pool,
    lint_store,
    list_catalog,
    load_host_config,
    load_routing,
    mint_repo_source,
    nudge_organizer,
    publish,
    read_item_detail,
    repair_routing,
    verify_v3_store,
)
from agentkit.memory._bookmarks import bookmark_path, load_bookmark, target_key
from agentkit.memory._cli import main as cli_main
from agentkit.memory._drain import _drain_transcript
from agentkit.memory._ops import _plan_routing_repairs_with_deps

S1 = "s-03k9ma10001"
S2 = "s-03k9ma10002"
S3 = "s-03k9ma10003"
S9 = "s-03k9ma10009"
L1 = "l-03k9ma10001"
SRC = "session:sess-1@a1b2c3d4#L1-L2#sha:0123456789ab"
TS = "2026-12-13T20:15:00Z"


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return proc.stdout


def test_i02_i07_i26_cli_read_redirect_and_mixed_initialized_pools(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    uninit = tmp_path / "uninit_local"
    state = tmp_path / "state"
    code = tmp_path / "code"
    (code / "a.txt").parent.mkdir(parents=True, exist_ok=True)
    (code / "a.txt").write_text("line\n", encoding="utf-8")
    src = mint_repo_source("a.txt", 1, 1, "line")

    init_v3_pool(synced, Pool.SYNCED)
    id_s1, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="k1",
        summary="Synced 1.",
        sources=[src],
        body="Synced 1 body.",
        as_of="2026-12-13",
        auto_commit=False,
    )
    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel("global", "Global rules.", "always", "2026-12-13", [id_s1]),
        encoding="utf-8",
    )

    # I07: list succeeds when one configured pool is uninitialized; explicit --pool fails loud.
    rc = cli_main(
        [
            "list",
            "--synced",
            str(synced),
            "--local",
            str(uninit),
            "--state-dir",
            str(state),
        ]
    )
    assert rc == 0
    assert "global (always, 1):" in capsys.readouterr().out
    with pytest.raises(ValidationError, match="version fence"):
        load_routing(synced, uninit, state_dir=state, pools=(Pool.LOCAL,))

    # I26: read_item_detail keeps synced channels even when configured local pool is uninitialized.
    detail = read_item_detail(synced, uninit, id_s1, state_dir=state)
    assert detail.channels == ("global",)

    # I02: reading live synced partner & redirected synced target prints accurate partner label.
    init_v3_pool(local, Pool.LOCAL)
    id_l1, _ = append_item(
        local,
        Pool.LOCAL,
        state_dir=state,
        host_tag="a1",
        keywords="kl",
        summary="Local 1.",
        sources=[src],
        body="Local 1 body.",
        as_of="2026-12-13",
        revises=[id_s1],
        synced_root=synced,
        auto_commit=False,
    )
    assert (
        cli_main(
            [
                "read",
                id_s1,
                "--synced",
                str(synced),
                "--local",
                str(local),
                "--state-dir",
                str(state),
            ]
        )
        == 0
    )
    out_live = capsys.readouterr().out
    assert f"partner={id_l1} status=open" in out_live
    assert "redirected ->" not in out_live

    # Redirect id_s1 -> id_s2 and read id_s2.
    id_s2, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="k2",
        summary="Synced 2.",
        sources=[src],
        body="Synced 2 body.",
        as_of="2026-12-13",
        auto_commit=False,
    )
    (synced / "v3" / "items" / f"{id_s1}.md").unlink()
    (synced / "v3" / "redirects.tsv").write_text(
        format_redirects(
            [RedirectEntry(old_id=id_s1, new_ids=(id_s2,), date="2026-12-13")]
        ),
        encoding="utf-8",
    )
    assert (
        cli_main(
            [
                "read",
                id_s2,
                "--synced",
                str(synced),
                "--local",
                str(local),
                "--state-dir",
                str(state),
            ]
        )
        == 0
    )
    out_target = capsys.readouterr().out
    assert f"partner={id_l1} (via redirect from {id_s1})" in out_target
    assert "redirected ->" not in out_target


def test_i05_i19_i21_i22_i30_i34_i49_yaml_init_checkout_config_and_lint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # I05: dates/timestamps are quoted in serialized item and channel frontmatter.
    rendered_item = format_item(
        S1, "k", "S.", [SRC], "Body.", as_of="2026-12-13", recorded_at=TS
    )
    assert 'as_of: "2026-12-13"' in rendered_item
    assert f'recorded_at: "{TS}"' in rendered_item
    rendered_ch = format_channel("global", "Global.", "always", "2026-12-13", [])
    assert 'checked: "2026-12-13"' in rendered_ch

    # I30: CLI `agentkit memory init` initializes configured pools.
    synced = tmp_path / "cli_synced"
    local = tmp_path / "cli_local"
    rc = cli_main(["init", "--synced", str(synced), "--local", str(local), "--json"])
    assert rc == 0
    init_out = json.loads(capsys.readouterr().out)
    assert [row["pool"] for row in init_out["initialized"]] == ["synced", "local"]
    verify_v3_store(synced, Pool.SYNCED)
    verify_v3_store(local, Pool.LOCAL)

    # I34: Fresh Git checkout of empty initialized pool (no v3/items/) works everywhere.
    origin = tmp_path / "empty_origin"
    origin.mkdir()
    _git(origin, "init", "-q")
    _git(origin, "config", "user.name", "Tester")
    _git(origin, "config", "user.email", "tester@example.com")
    init_v3_pool(origin, Pool.SYNCED)
    _git(origin, "add", "v3")
    _git(origin, "commit", "-qm", "init empty")
    clone = tmp_path / "empty_clone"
    _git(tmp_path, "clone", "-q", str(origin), str(clone))
    assert not (clone / "v3" / "items").exists()
    verify_v3_store(clone, Pool.SYNCED)
    assert lint_store(clone, None).ok
    assert list_catalog(StoreLayout(synced=clone)).entries == ()
    assert load_routing(clone, None, state_dir=tmp_path / "st_clone").buffer_ids == ()
    first_id, res_first = append_item(
        clone,
        Pool.SYNCED,
        state_dir=tmp_path / "st_clone",
        host_tag="a1",
        keywords="first",
        summary="First item.",
        sources=[SRC],
        body="First body.",
        as_of="2026-12-13",
        auto_commit=False,
    )
    assert res_first.status == "applied"
    assert (clone / "v3" / "items" / f"{first_id}.md").is_file()

    # I19: reading a redirect whose targets were all deleted raises ValidationError.
    (synced / "v3" / "redirects.tsv").write_text(
        format_redirects([RedirectEntry(old_id=S1, new_ids=(S2,), date="2026-12-13")]),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="redirected to deleted target"):
        read_item_detail(synced, None, S1, state_dir=tmp_path / "st_redir")

    # I21: list_catalog without explicit state_dir replays committed journal in default_state_dir().
    class _Crash(RuntimeError):
        pass

    with pytest.raises(_Crash), pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            _journal,
            "apply_committed_journal_locked",
            lambda _p: (_ for _ in ()).throw(_Crash("boom")),
        )
        publish(
            PublishRequest(
                pool=Pool.SYNCED,
                pool_root=synced,
                state_dir=default_state_dir(),
                ops=(
                    FileOp(
                        rel_path=f"v3/items/{S3}.md",
                        content=format_item(
                            S3,
                            "rec",
                            "Recovered.",
                            [SRC],
                            "Recovered body.",
                            as_of="2026-12-13",
                            recorded_at=TS,
                        ).encode("utf-8"),
                    ),
                ),
                auto_commit=False,
            ),
        )
    assert [e.id for e in list_catalog(StoreLayout(synced=synced)).entries] == [S3]

    # I22: Minimal host.toml without [compactor] sets compactor.enabled=False, profile=None.
    cfg_path = tmp_path / "minimal_host.toml"
    cfg_path.write_text(
        '[host]\nid = "h1"\ntag = "a1"\n'
        '[profiles.ext]\nrunner = "claude"\nmodel = "haiku"\n'
        '[extractor]\nprofile = "ext"\n',
        encoding="utf-8",
    )
    cfg = load_host_config(cfg_path)
    assert cfg.compactor.enabled is False and cfg.compactor.profile is None

    # I49: Synced channel labels are checked for home paths and local item IDs.
    (synced / "v3" / "channels" / "bad.md").write_text(
        format_channel(
            "bad", f"Uses /home/alice/work and {L1}", "matched", "2026-12-13", []
        ),
        encoding="utf-8",
    )
    rep = lint_store(synced, None)
    assert not rep.ok
    msgs = [i.message for i in rep.issues]
    assert any("machine-local home path in channel label" in m for m in msgs)
    assert any("cannot reference local item" in m for m in msgs)


def test_i10_i14_i28_i47_i53_ops_crlf_split_revises_and_repair_guards(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)

    # I10: CRLF conflicts.json does not break append_item CAS.
    (synced / "v3" / "conflicts.json").write_bytes(b"[\r\n]\r\n")
    id_a, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="a",
        summary="A.",
        sources=[SRC],
        body="A.",
        as_of="2026-12-13",
        auto_commit=False,
    )
    id_b, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="b",
        summary="B.",
        sources=[SRC],
        body="B.",
        as_of="2026-12-13",
        auto_commit=False,
    )

    # I14: 1-to-2 split redirect creates conflict edges with BOTH surviving targets.
    (synced / "v3" / "redirects.tsv").write_text(
        format_redirects(
            [RedirectEntry(old_id=S1, new_ids=(id_a, id_b), date="2026-12-13")]
        ),
        encoding="utf-8",
    )
    id_c, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="c",
        summary="C.",
        sources=[SRC],
        body="C.",
        as_of="2026-12-13",
        revises=[S1],
        auto_commit=False,
    )
    routing = load_routing(synced, None, state_dir=state)
    pairs = {(c.id_a, c.id_b) for c in routing.conflicts}
    assert len(pairs) == 2 and all(id_c in p for p in pairs)

    # I14: If targets[0] (id_a) is deleted, revises=[S1] still resolves to targets[1] (id_b).
    (synced / "v3" / "items" / f"{id_a}.md").unlink()
    (synced / "v3" / "conflicts.json").write_text("[]\n", encoding="utf-8")
    id_d, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="d",
        summary="D.",
        sources=[SRC],
        body="D.",
        as_of="2026-12-13",
        revises=[S1],
        auto_commit=False,
    )
    routing2 = load_routing(synced, None, state_dir=state)
    assert len(routing2.conflicts) == 1
    assert {routing2.conflicts[0].id_a, routing2.conflicts[0].id_b} == {id_b, id_d}

    # I47: One malformed non-global channel (invalid checked date) does not abort repair_routing.
    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel("global", "Global.", "always", "2026-12-13", [id_b, S9]),
        encoding="utf-8",
    )
    (synced / "v3" / "channels" / "broken.md").write_text(
        "---\nchannel: broken\nlabel: Broken\nscan: matched\nchecked: not-a-date\n---\n",
        encoding="utf-8",
    )
    outcome = repair_routing(synced, None, state_dir=state, auto_commit=False)
    assert "synced/v3/channels/global.md" in outcome.repaired_files
    (synced / "v3" / "channels" / "broken.md").unlink()

    # I53: _plan_routing_repairs_with_deps returns CAS read_deps that catch concurrent edits.
    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel("global", "Global.", "always", "2026-12-13", [id_b, S9]),
        encoding="utf-8",
    )
    updates, read_deps = _plan_routing_repairs_with_deps(synced, Pool.SYNCED)
    assert "v3/channels/global.md" in read_deps
    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel("global", "Concurrent edit.", "always", "2026-12-13", [id_b]),
        encoding="utf-8",
    )
    with pytest.raises(ConflictError):
        publish(
            PublishRequest(
                pool=Pool.SYNCED,
                pool_root=synced,
                state_dir=state,
                ops=tuple(FileOp(rel_path=r, content=d) for r, d in updates),
                read_deps=read_deps,
                auto_commit=False,
            )
        )

    # I28: Unparseable existing global.md is NEVER silently overwritten with empty default.
    (synced / "v3" / "channels" / "global.md").write_text(
        "corrupt frontmatter without delimiters\n", encoding="utf-8"
    )
    with pytest.raises(ValidationError, match="unparseable frontmatter"):
        repair_routing(synced, None, state_dir=state, auto_commit=False)


def test_i29_i36_i43_drain_preserves_ready_handles_errors_and_validates_git_commit(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    cfg_path = tmp_path / "host.toml"
    cfg_path.write_text(
        f'[host]\nid = "h1"\ntag = "a1"\n'
        f'[paths]\nsynced = "{synced}"\nstate_dir = "{state}"\n'
        '[profiles.ext]\nrunner = "claude"\nmodel = "haiku"\n'
        '[extractor]\nprofile = "ext"\n',
        encoding="utf-8",
    )

    # I29: missing transcript cleans up bookmark cleanly.
    layout = StoreLayout(synced=synced)
    tr_missing = tmp_path / "gone.jsonl"
    tr_missing.write_text("{}\n", encoding="utf-8")
    nudge_organizer(
        synced,
        session="s-miss",
        targets=[FileSessionTarget.from_input(tr_missing)],
        host_config=cfg_path,
        state_dir=state,
        spawn=False,
        now=100.0,
    )
    k_miss = target_key(layout, FileSessionTarget.from_input(tr_missing))
    tr_missing.unlink()
    out_miss = _drain_transcript(
        k_miss, state_dir=state, host_config=cfg_path, now_fn=lambda: 100.0
    )
    assert out_miss.status == "noop"
    assert not bookmark_path(state, k_miss).exists()

    # I29: config load error returns runner_failed and preserves bookmark trigger.
    tr_ok = tmp_path / "ok.jsonl"
    tr_ok.write_text("{}\n", encoding="utf-8")
    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text("[unknown]\nx = 1\n", encoding="utf-8")
    nudge_organizer(
        synced,
        session="s-err",
        targets=[FileSessionTarget.from_input(tr_ok)],
        host_config=bad_cfg,
        state_dir=state,
        spawn=False,
        now=100.0,
    )
    k_err = target_key(layout, FileSessionTarget.from_input(tr_ok))
    out_err = _drain_transcript(
        k_err, state_dir=state, host_config=bad_cfg, now_fn=lambda: 100.0
    )
    assert out_err.status == "runner_failed"
    bm_err = load_bookmark(bookmark_path(state, k_err))
    assert bm_err is not None and bm_err.force_extract is True

    # I36: runner failure preserves bookmark trigger for retry (not silently cleared).
    tr_real = tmp_path / "real.jsonl"
    tr_real.write_text(
        '{"role": "user", "content": "Remember to use exponential backoff on HTTP 503."}\n',
        encoding="utf-8",
    )
    nudge_organizer(
        synced,
        session="s-ready",
        targets=[FileSessionTarget.from_input(tr_real)],
        host_config=cfg_path,
        state_dir=state,
        spawn=False,
        now=100.0,
    )
    k_ready = target_key(layout, FileSessionTarget.from_input(tr_real))
    out_ready = _drain_transcript(
        k_ready,
        state_dir=state,
        host_config=cfg_path,
        runner_override={
            "claude": lambda _req: OrganizerResult(
                error_kind="runner_error", error_message="transient failure"
            )
        },
        now_fn=lambda: 100.0,
    )
    assert out_ready.status == "runner_failed"
    bm_ready = load_bookmark(bookmark_path(state, k_ready))
    assert bm_ready is not None and bm_ready.force_extract is True
    assert (
        isinstance(bm_ready.cursor, FileSessionCursor)
        and bm_ready.cursor.byte_offset == 0
    )

    # I43: drain_all does NOT commit a repo with invalid store.toml or failing lint.
    git_repo = tmp_path / "git_bad"
    git_repo.mkdir()
    _git(git_repo, "init", "-q")
    _git(git_repo, "config", "user.name", "Tester")
    _git(git_repo, "config", "user.email", "tester@example.com")
    init_v3_pool(git_repo, Pool.SYNCED)
    _git(git_repo, "add", "v3")
    _git(git_repo, "commit", "-qm", "init")
    head0 = _git(git_repo, "rev-parse", "HEAD").strip()
    (git_repo / "v3" / "store.toml").write_text("version = 2\n", encoding="utf-8")
    bad_ver_cfg = tmp_path / "bad_ver_host.toml"
    bad_ver_cfg.write_text(
        f'[host]\nid = "h1"\ntag = "a1"\n'
        f'[paths]\nsynced = "{git_repo}"\nstate_dir = "{state}"\n'
        '[profiles.ext]\nrunner = "claude"\nmodel = "haiku"\n'
        '[extractor]\nprofile = "ext"\n',
        encoding="utf-8",
    )
    drain_all(state, host_config=bad_ver_cfg, spawn=False, now=100.0)
    assert _git(git_repo, "rev-parse", "HEAD").strip() == head0
