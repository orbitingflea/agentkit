"""Tests for v3 anchored source resolution, receipts, v3 host.toml config, and v3 CLI views."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentkit.agent import FileSessionTarget
from agentkit.memory import (
    RECEIPT_LOG_ENV_VAR,
    ConfigError,
    Pool,
    RedirectEntry,
    append_item,
    file_header_hash8,
    format_channel,
    format_redirects,
    init_v3_pool,
    load_host_config,
    load_host_paths,
    load_receipts,
    mint_repo_source,
    parse_source_ref,
    resolve_source,
)
from agentkit.memory._cli import main as cli_main


def test_anchored_source_resolution_ambiguity_guard_and_receipts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    roots_dir = tmp_path / "transcripts"
    roots_dir.mkdir()
    tr1 = roots_dir / "sess-abc.jsonl"
    tr1.write_text(
        '{"role":"user","text":"header line"}\n'
        '{"role":"assistant","text":"exact verified rule line"}\n'
        '{"role":"assistant","text":"tail"}\n',
        encoding="utf-8",
    )
    h8 = file_header_hash8(tr1)
    excerpt = '{"role":"assistant","text":"exact verified rule line"}'
    b1 = FileSessionTarget.from_input(tr1).read()
    assert b1 is not None
    ref = b1.source_locator(2, 2, excerpt, session_id="sess-abc")
    parsed = parse_source_ref(ref)
    assert (
        parsed.kind == "session" and parsed.file_hash8 == h8 and parsed.line_start == 2
    )

    ok_res = resolve_source(ref, transcript_roots=[roots_dir])
    assert ok_res.verified and excerpt in ok_res.excerpt

    # Legacy source is parsed but NEVER verifiable.
    leg_res = resolve_source(
        "legacy:session:2026-11-27#1", transcript_roots=[roots_dir]
    )
    assert not leg_res.verified and leg_res.reason == "legacy_unverifiable"

    # Ambiguity guard: two files sharing the same 4096-byte header hash with different line 2.
    tr2 = roots_dir / "sess-abc-diverged.jsonl"
    pad_header = "X" * 4096 + "\n"
    tr1.write_text(pad_header + "alpha verified line\n", encoding="utf-8")
    tr2.write_text(pad_header + "beta diverged line\n", encoding="utf-8")
    h8_pad = file_header_hash8(tr1)
    assert file_header_hash8(tr2) == h8_pad
    b_pad = FileSessionTarget.from_input(tr1).read()
    assert b_pad is not None
    ref_ambig = b_pad.source_locator(2, 2, "alpha verified line", session_id="sess-abc")
    ambig_res = resolve_source(ref_ambig, transcript_roots=[roots_dir])
    assert not ambig_res.verified and ambig_res.reason == "ambiguous_source"

    # Removing diverged copy restores clean verification + CLI receipt issuance.
    tr2.unlink()
    synced = tmp_path / "synced"
    state = tmp_path / "state"
    receipt_log = tmp_path / "receipts.jsonl"
    init_v3_pool(synced, Pool.SYNCED)
    item_id, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="src, test",
        summary="Anchored source rule.",
        sources=[ref_ambig],
        body="Anchored body.",
        as_of="2026-12-13",
        auto_commit=False,
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(RECEIPT_LOG_ENV_VAR, str(receipt_log))
    rc = cli_main(
        [
            "source",
            "show",
            item_id,
            "--synced",
            str(synced),
            "--state-dir",
            str(state),
            "--transcript-root",
            str(roots_dir),
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["sources"][0]["verified"] is True
    receipts = load_receipts(receipt_log)
    assert len(receipts) == 1 and receipts[0].item_id == item_id


def test_v3_host_toml_config_validation(tmp_path: Path) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    cfg_path = tmp_path / "host.toml"
    cfg_path.write_text(
        f"""
[host]
id = "primary-host"
tag = "a1"

[paths]
synced = "{synced}"
local = "{local}"
state_dir = "{tmp_path / 'state'}"

[profiles.extractor]
runner = "claude"
model = "claude-haiku"
effort = "low"

[profiles.compactor]
runner = "agy"
model = "gemini-4"
effort = "high"

[profiles.write_lint]
runner = "codex"
model = "mini"
effort = "low"

[extractor]
profile = "extractor"
launches = ["interactive-cli", "acp", "t3-thread"]
delta_tokens_threshold = 30000
idle_fallback_seconds = 600
chunk_step_tokens = 30000
chunk_overlap_tokens = 10000
timeout_seconds = 300
max_concurrency = 4

[write_lint]
enabled = true
model_enabled = true
profile = "write_lint"
timeout_seconds = 15

[compactor]
enabled = true
profile = "compactor"
timeout_seconds = 1200
buffer_high = 20
buffer_max_age_hours = 6
buffer_batch_size = 30
drawer_soft_min = 10
drawer_soft_max = 100
patrol_interval_hours = 4
min_gap_minutes = 10

[sources]
transcript_roots = ["{tmp_path / 'tr'}"]
""",
        encoding="utf-8",
    )
    cfg = load_host_config(cfg_path)
    assert cfg.host.id == "primary-host" and cfg.host.tag == "a1"
    assert cfg.extractor.delta_tokens_threshold == 30_000
    assert cfg.extractor.chunk_step_tokens == 30_000
    assert cfg.extractor.chunk_overlap_tokens == 10_000
    assert cfg.write_lint.model_enabled and cfg.write_lint.profile is not None
    assert cfg.compactor.drawer_soft_max == 100
    assert cfg.paths.sources.transcript_roots == ((tmp_path / "tr").resolve(),)

    hp = load_host_paths(cfg_path)
    assert hp.layout == cfg.paths.layout and hp.sources == cfg.paths.sources

    # Legacy [organizer] section is rejected cleanly.
    bad_cfg = tmp_path / "legacy.toml"
    bad_cfg.write_text('[organizer]\nprofile = "x"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown key"):
        load_host_paths(bad_cfg)

    # Numeric-only host.tag rejected.
    bad_tag = tmp_path / "bad_tag.toml"
    bad_tag.write_text('[host]\nid = "h"\ntag = "12"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="host.tag"):
        load_host_paths(bad_tag)


def test_v3_cli_list_views_and_read_redirect(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    synced = tmp_path / "synced"
    state = tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    code = tmp_path / "code"
    (code / "a.txt").parent.mkdir(parents=True, exist_ok=True)
    (code / "a.txt").write_text("line1\n", encoding="utf-8")
    src = mint_repo_source("a.txt", 1, 1, "line1")

    id1, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="k1",
        summary="Filed global item.",
        sources=[src],
        body="Body 1.",
        as_of="2026-12-13",
        auto_commit=False,
    )
    id2, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="k2",
        summary="Buffered item.",
        sources=[src],
        body="Body 2.",
        as_of="2026-12-13",
        auto_commit=False,
    )
    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel("global", "Global rules.", "always", "2026-12-13", [id1]),
        encoding="utf-8",
    )

    # Default L0 desktop
    assert cli_main(["list", "--synced", str(synced), "--state-dir", str(state)]) == 0
    out_default = capsys.readouterr().out
    assert (
        "L0 buffer (1):" in out_default
        and id2 in out_default
        and "global (always, 1):" in out_default
    )

    # --buffer
    assert (
        cli_main(
            ["list", "--buffer", "--synced", str(synced), "--state-dir", str(state)]
        )
        == 0
    )
    out_buf = capsys.readouterr().out
    assert id2 in out_buf and id1 not in out_buf

    # --channel global
    assert (
        cli_main(
            [
                "list",
                "--channel",
                "global",
                "--synced",
                str(synced),
                "--state-dir",
                str(state),
            ]
        )
        == 0
    )
    out_ch = capsys.readouterr().out
    assert id1 in out_ch and id2 not in out_ch

    # --tree
    assert (
        cli_main(["list", "--tree", "--synced", str(synced), "--state-dir", str(state)])
        == 0
    )
    out_tree = capsys.readouterr().out
    assert id1 in out_tree and id2 in out_tree

    # Redirected read reports target cleanly
    old_id = "s-03k9ma1zzzz"
    (synced / "v3" / "redirects.tsv").write_text(
        format_redirects(
            [RedirectEntry(old_id=old_id, new_ids=(id1,), date="2026-12-13")]
        ),
        encoding="utf-8",
    )
    assert (
        cli_main(
            [
                "read",
                old_id,
                "--synced",
                str(synced),
                "--state-dir",
                str(state),
                "--json",
            ]
        )
        == 0
    )
    redir_json = json.loads(capsys.readouterr().out)
    assert redir_json["state"] == "redirected"
    assert redir_json["redirected_to"] == [id1]


def test_default_transcript_roots_expands_providers_containers_and_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("AGENTKIT_TRANSCRIPT_ARCHIVE_DIR", raising=False)
    monkeypatch.delenv("AGENTKIT_TRANSCRIPT_ARCHIVE_INDEX", raising=False)
    from agentkit.memory._config import default_transcript_roots

    home_claude = tmp_path / ".claude" / "projects" / "proj-a" / "home-claude.jsonl"
    home_codex = tmp_path / ".codex" / "sessions" / "2026" / "home-codex.jsonl"
    home_agy_cli = (
        tmp_path
        / ".gemini"
        / "antigravity-cli"
        / "brain"
        / "c-home"
        / ".system_generated"
        / "logs"
        / "transcript_full.jsonl"
    )
    home_agy = (
        tmp_path
        / ".gemini"
        / "antigravity"
        / "brain"
        / "c-desk"
        / ".system_generated"
        / "logs"
        / "transcript_full.jsonl"
    )
    c1_claude = (
        tmp_path
        / ".agent-containers"
        / "c1"
        / "claude"
        / "projects"
        / "proj-b"
        / "c1-claude.jsonl"
    )
    c2_codex = (
        tmp_path
        / ".agent-containers"
        / "c2"
        / "codex"
        / "sessions"
        / "2026"
        / "c2-codex.jsonl"
    )
    c3_agy_cli = (
        tmp_path
        / ".agent-containers"
        / "c3"
        / "gemini"
        / "antigravity-cli"
        / "brain"
        / "conv-3"
        / ".system_generated"
        / "logs"
        / "transcript_full.jsonl"
    )
    c4_agy = (
        tmp_path
        / ".agent-containers"
        / "c4"
        / "gemini"
        / "antigravity"
        / "brain"
        / "conv-4"
        / ".system_generated"
        / "logs"
        / "transcript_full.jsonl"
    )

    outside = tmp_path / "outside" / "claude" / "projects"
    outside.mkdir(parents=True)
    (tmp_path / ".agent-containers").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".agent-containers" / "sym-container").symlink_to(outside.parent.parent)
    sym_c = tmp_path / ".agent-containers" / "c5" / "claude"
    sym_c.mkdir(parents=True)
    (sym_c / "projects").symlink_to(outside)
    sym_mid = tmp_path / ".agent-containers" / "c6"
    sym_mid.mkdir(parents=True)
    (sym_mid / "claude").symlink_to(outside.parent)

    samples = [
        ("home-claude", home_claude),
        ("home-codex", home_codex),
        ("home-agy-cli", home_agy_cli),
        ("home-agy", home_agy),
        ("c1-claude", c1_claude),
        ("c2-codex", c2_codex),
        ("c3-agy-cli", c3_agy_cli),
        ("c4-agy", c4_agy),
    ]
    refs: list[tuple[str, str]] = []
    for label, path in samples:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"role": "user", "content": f"hdr-{label}"})
            + "\n"
            + json.dumps({"role": "assistant", "content": f"body-{label}"})
            + "\n",
            encoding="utf-8",
        )
        batch = FileSessionTarget.from_input(path).read()
        assert batch is not None
        excerpt = batch.source_excerpt(2, 2)
        assert excerpt is not None
        refs.append((label, batch.source_locator(2, 2, excerpt, session_id=label)))

    roots = default_transcript_roots()
    assert tmp_path / ".claude" / "projects" in roots
    assert tmp_path / ".codex" / "sessions" in roots
    assert tmp_path / ".gemini" / "antigravity-cli" / "brain" in roots
    assert tmp_path / ".gemini" / "antigravity" / "brain" in roots
    assert tmp_path / ".agent-containers" / "c1" / "claude" / "projects" in roots
    assert tmp_path / ".agent-containers" / "c2" / "codex" / "sessions" in roots
    assert (
        tmp_path / ".agent-containers" / "c3" / "gemini" / "antigravity-cli" / "brain"
        in roots
    )
    assert (
        tmp_path / ".agent-containers" / "c4" / "gemini" / "antigravity" / "brain"
        in roots
    )
    assert (
        tmp_path / ".agent-containers" / "sym-container" / "claude" / "projects"
        not in roots
    )
    assert tmp_path / ".agent-containers" / "c5" / "claude" / "projects" not in roots
    assert tmp_path / ".agent-containers" / "c6" / "claude" / "projects" not in roots

    cfg_path = tmp_path / "host-defaults.toml"
    cfg_path.write_text(f'[paths]\nsynced = "{tmp_path / "s"}"\n', encoding="utf-8")
    hp = load_host_paths(cfg_path)
    assert hp.sources.transcript_roots == roots

    for label, ref in refs:
        res = resolve_source(ref, transcript_roots=hp.sources.transcript_roots)
        assert res.verified is True, f"{label}: {res.reason}"
        assert f"body-{label}" in res.excerpt

    archived_uid = "bbbb2222-2222-4222-8222-222222222222"
    archive_dir = tmp_path / "cold-archive"
    arch_file = (
        archive_dir / "claude" / "2026-12-01" / archived_uid / f"{archived_uid}.jsonl"
    )
    arch_file.parent.mkdir(parents=True)
    arch_file.write_text(
        '{"role":"user","content":"archived-hdr"}\n'
        '{"role":"assistant","content":"archived-body"}\n',
        encoding="utf-8",
    )
    arch_batch = FileSessionTarget.from_input(arch_file).read()
    assert arch_batch is not None
    arch_excerpt = arch_batch.source_excerpt(2, 2)
    assert arch_excerpt is not None
    arch_ref = arch_batch.source_locator(2, 2, arch_excerpt, session_id=archived_uid)
    monkeypatch.setenv("AGENTKIT_TRANSCRIPT_ARCHIVE_DIR", str(archive_dir))

    arch_res = resolve_source(arch_ref, transcript_roots=hp.sources.transcript_roots)
    assert arch_res.verified is True
    assert "archived-body" in arch_res.excerpt
    assert arch_res.resolved_path == f"archive:{arch_file}"
