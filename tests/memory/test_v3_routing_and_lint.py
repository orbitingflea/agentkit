"""Tests for v3 version fence, channels, derived L0 buffer, R3 partner snapshots, and --repair-routing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentkit.memory import (
    ConflictRecord,
    PartnerSnapshot,
    Pool,
    RedirectEntry,
    ValidationError,
    format_channel,
    format_conflicts_json,
    format_item,
    format_redirects,
    init_v3_pool,
    lint_store,
    load_routing,
    repair_routing,
    resolve_redirect,
    verify_v3_store,
)
from agentkit.memory._cli import main as cli_main
from agentkit.memory._lint import lint_virtual_pool
from agentkit.memory.helper_plugin import handle as selector_handle
from agentkit.memory.helper_plugin import requests as selector_requests
from tests.memory._support import BatchResult, SelectorCtx

S1 = "s-03k9ma10001"
S2 = "s-03k9ma10002"
S3 = "s-03k9ma10003"
L1 = "l-03k9ma10001"
L2 = "l-03k9ma10002"
SRC = "session:sess-1@a1b2c3d4#L1-L2#sha:0123456789ab"
TS = "2026-12-13T20:15:00Z"


def _put_item(pool_root: Path, pool: Pool, item_id: str, summary: str = "Rule.") -> str:
    init_v3_pool(pool_root, pool)
    raw = format_item(
        item_id,
        "kw",
        summary,
        [SRC],
        f"Body for {item_id}.",
        as_of="2026-12-13",
        recorded_at=TS,
    )
    (pool_root / "v3" / "items" / f"{item_id}.md").write_text(raw, encoding="utf-8")
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def test_version_fence_rejects_legacy_v2_and_bad_store_toml(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy"
    (legacy / "items").mkdir(parents=True)
    with pytest.raises(ValidationError, match="version fence"):
        verify_v3_store(legacy, Pool.SYNCED)

    bad_ver = tmp_path / "bad_ver"
    init_v3_pool(bad_ver, Pool.SYNCED)
    (bad_ver / "v3" / "store.toml").write_text("version = 2\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="unsupported store version"):
        verify_v3_store(bad_ver, Pool.SYNCED)


def test_corrupt_index_guard_and_derived_l0_buffer_with_overlay_merge(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    _put_item(synced, Pool.SYNCED, S1, "Global rule.")
    _put_item(synced, Pool.SYNCED, S2, "Buffered synced.")
    _put_item(local, Pool.LOCAL, L1, "Local overlay on agentkit-memory.")
    _put_item(local, Pool.LOCAL, L2, "Buffered local.")

    # Temp files in .tmp/ never leak into derived L0 buffer.
    (synced / ".tmp" / f"{S3}.md").write_text("temp", encoding="utf-8")

    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel("global", "Shared global rules.", "always", "2026-12-13", [S1]),
        encoding="utf-8",
    )
    (synced / "v3" / "channels" / "agentkit-memory.md").write_text(
        format_channel(
            "agentkit-memory", "Synced memory rules.", "matched", "2026-12-13", []
        ),
        encoding="utf-8",
    )
    (local / "v3" / "channels" / "agentkit-memory.md").write_text(
        format_channel(
            "agentkit-memory",
            "Local memory overlay.",
            "matched",
            "2026-12-12",
            [L1],
        ),
        encoding="utf-8",
    )
    (local / "v3" / "channels" / "host-ops.md").write_text(
        format_channel("host-ops", "Local-only host ops.", "matched", "2026-12-12", []),
        encoding="utf-8",
    )

    routing = load_routing(synced, local, state_dir=state)
    assert routing.buffer_ids == (S2, L2)
    assert routing.channels["agentkit-memory"].label == "Local memory overlay."
    assert routing.channels["agentkit-memory"].local_members == (L1,)
    assert "host-ops" in routing.channels
    assert routing.item_channels[S1] == ("global",)
    assert routing.item_channels[S2] == ()
    assert routing.item_channels[L1] == ("agentkit-memory",)

    # Removing global.md from a non-empty pool fails loud (corrupt-index guard).
    (synced / "v3" / "channels" / "global.md").unlink()
    with pytest.raises(ValidationError, match="corrupt-index guard"):
        load_routing(synced, local, state_dir=state)


def test_redirects_chain_resolution_and_cycle_detection() -> None:
    redirects = {
        S1: RedirectEntry(old_id=S1, new_ids=(S2,), date="2026-12-10"),
        S2: RedirectEntry(old_id=S2, new_ids=(S3,), date="2026-12-11"),
    }
    assert resolve_redirect(S1, redirects) == (S3,)
    assert resolve_redirect(S3, redirects) == ()

    cyclic = {
        S1: RedirectEntry(old_id=S1, new_ids=(S2,), date="2026-12-10"),
        S2: RedirectEntry(old_id=S2, new_ids=(S1,), date="2026-12-11"),
    }
    with pytest.raises(ValidationError, match="cycle"):
        resolve_redirect(S1, cyclic)


def test_r3_cross_pool_partner_snapshot_reconciliation(tmp_path: Path) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    rev_s1 = _put_item(synced, Pool.SYNCED, S1, "Original synced assertion.")
    rev_l1 = _put_item(local, Pool.LOCAL, L1, "Local override.")
    snap = PartnerSnapshot(
        id=S1,
        rev=rev_s1,
        keywords="kw",
        summary="Original synced assertion.",
        as_of="2026-12-13",
        sources=(SRC,),
    )
    conflict = ConflictRecord(
        id_a=L1,
        id_b=S1,
        rev_a=rev_l1,
        rev_b=rev_s1,
        noted_at=TS,
        status="open",
        partner_snapshot=snap,
    )
    (local / "v3" / "conflicts.json").write_text(
        format_conflicts_json([conflict]), encoding="utf-8"
    )

    # 1. Unchanged synced partner -> open, no recheck needed.
    r1 = load_routing(synced, local, state_dir=state)
    assert len(r1.conflicts) == 1
    assert r1.conflicts[0].status == "open"
    assert not r1.conflicts[0].needs_recheck
    assert r1.conflicts[0].resolved_partner_ids == (S1,)

    # 2. In-place mutation of S1 -> partner_changed + partner_snapshot preserved.
    _put_item(synced, Pool.SYNCED, S1, "Mutated synced assertion.")
    r2 = load_routing(synced, local, state_dir=state)
    assert r2.conflicts[0].status == "partner_changed"
    assert r2.conflicts[0].needs_recheck
    assert r2.conflicts[0].partner_snapshot == snap

    # 3. S1 redirected to S2 -> follows redirect + needs_recheck + partner_snapshot preserved.
    _put_item(synced, Pool.SYNCED, S2, "Replacement synced item.")
    (synced / "v3" / "items" / f"{S1}.md").unlink()
    (synced / "v3" / "redirects.tsv").write_text(
        format_redirects([RedirectEntry(old_id=S1, new_ids=(S2,), date="2026-12-13")]),
        encoding="utf-8",
    )
    r3 = load_routing(synced, local, state_dir=state)
    assert r3.conflicts[0].resolved_partner_ids == (S2,)
    assert r3.conflicts[0].needs_recheck
    assert r3.conflicts[0].partner_snapshot == snap

    # 4. S2 deleted too (no surviving redirect target) -> orphaned_synced_partner.
    (synced / "v3" / "items" / f"{S2}.md").unlink()
    r4 = load_routing(synced, local, state_dir=state)
    assert r4.conflicts[0].status == "orphaned_synced_partner"
    assert r4.conflicts[0].needs_recheck
    assert r4.conflicts[0].partner_snapshot == snap


def test_lint_h4_rules_and_cli_repair_routing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    synced = tmp_path / "synced"
    state = tmp_path / "state"
    _put_item(synced, Pool.SYNCED, S1)
    # Assign S1 to 3 channels (>2 violates H4) + include dangling S3 + @channel: pointer.
    (synced / "v3" / "channels" / "global.md").write_text(
        format_channel("global", "Global rules.", "always", "2026-12-13", [S1, S3]),
        encoding="utf-8",
    )
    (synced / "v3" / "channels" / "alpha.md").write_text(
        format_channel("alpha", "Alpha.", "matched", "2026-12-13", [S1])
        + "@channel:beta\n",
        encoding="utf-8",
    )
    (synced / "v3" / "channels" / "beta.md").write_text(
        format_channel("beta", "Beta.", "matched", "2026-12-13", [S1]),
        encoding="utf-8",
    )

    rep = lint_store(synced, None, state_dir=state)
    assert not rep.ok
    msgs = [i.message for i in rep.issues]
    assert any("dangling channel member pointer" in m for m in msgs)
    assert any("depth-3" in m for m in msgs)
    assert any("max is 2" in m for m in msgs)

    # CLI --repair-routing fixes all routing issues via publish().
    rc = cli_main(
        [
            "lint",
            "--synced",
            str(synced),
            "--state-dir",
            str(state),
            "--repair-routing",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["repaired_files"]

    routing = load_routing(synced, None, state_dir=state)
    assert routing.item_channels[S1] == ("alpha", "global")
    assert S3 not in routing.channels["global"].synced_members
    assert repair_routing(synced, None, state_dir=state).repaired_files == ()


def test_overlay_merge_combines_distinct_pool_channel_labels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    _put_item(synced, Pool.SYNCED, S1, "Synced connector rule.")
    _put_item(synced, Pool.SYNCED, S2, "Synced identical-label rule.")
    _put_item(synced, Pool.SYNCED, S3, "Synced populated rule.")
    _put_item(local, Pool.LOCAL, L1, "Local finance rule.")
    _put_item(local, Pool.LOCAL, L2, "Local identical-label rule.")

    (synced / "v3" / "channels" / "personal-wiki.md").write_text(
        format_channel(
            "personal-wiki",
            "Synced wiki connectors.",
            "matched",
            "2026-12-21",
            [S1],
        ),
        encoding="utf-8",
    )
    (local / "v3" / "channels" / "personal-wiki.md").write_text(
        format_channel(
            "personal-wiki",
            "Local finance and billing routines.",
            "matched",
            "2026-12-21",
            [L1],
        ),
        encoding="utf-8",
    )
    (synced / "v3" / "channels" / "shared-same.md").write_text(
        format_channel(
            "shared-same", "Identical description.", "matched", "2026-12-21", [S2]
        ),
        encoding="utf-8",
    )
    (local / "v3" / "channels" / "shared-same.md").write_text(
        format_channel(
            "shared-same", " Identical description. ", "matched", "2026-12-21", [L2]
        ),
        encoding="utf-8",
    )
    (synced / "v3" / "channels" / "synced-populated.md").write_text(
        format_channel(
            "synced-populated", "Active synced docs.", "matched", "2026-12-21", [S3]
        ),
        encoding="utf-8",
    )
    (local / "v3" / "channels" / "synced-populated.md").write_text(
        format_channel(
            "synced-populated", "Stale empty local shell.", "matched", "2026-12-20", []
        ),
        encoding="utf-8",
    )
    (synced / "v3" / "channels" / "both-empty.md").write_text(
        format_channel("both-empty", "Synced empty.", "matched", "2026-12-21", []),
        encoding="utf-8",
    )
    (local / "v3" / "channels" / "both-empty.md").write_text(
        format_channel("both-empty", "Local empty.", "matched", "2026-12-21", []),
        encoding="utf-8",
    )

    routing = load_routing(synced, local, state_dir=state)
    expected_merged = "Synced wiki connectors. | Local finance and billing routines."
    assert routing.channels["personal-wiki"].label == expected_merged
    assert routing.channels["shared-same"].label == "Identical description."
    assert routing.channels["synced-populated"].label == "Active synced docs."
    assert routing.channels["both-empty"].label == "Synced empty. | Local empty."

    assert (
        cli_main(
            [
                "list",
                "--synced",
                str(synced),
                "--local",
                str(local),
                "--state-dir",
                str(state),
                "--channel",
                "personal-wiki",
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["label"] == expected_merged

    assert (
        cli_main(
            [
                "list",
                "--synced",
                str(synced),
                "--local",
                str(local),
                "--state-dir",
                str(state),
                "--pool",
                "local",
                "--channel",
                "personal-wiki",
                "--json",
            ]
        )
        == 0
    )
    assert (
        json.loads(capsys.readouterr().out)["label"]
        == "Local finance and billing routines."
    )

    cfg = tmp_path / "host.toml"
    cfg.write_text(
        f'[paths]\nsynced = "{synced}"\nlocal = "{local}"\nstate_dir = "{state}"\n',
        encoding="utf-8",
    )
    ctx = SelectorCtx(
        events=(
            {
                "event": "PromptSubmit",
                "session_id": "sess-merged-label",
                "cwd": str(tmp_path),
                "prompt": "Check monthly finance billing",
            },
        ),
        cursor=None,
        options={"host_config": str(cfg)},
        final_round=False,
    )
    wave0 = selector_requests(ctx)
    root_req = next(r for r in wave0 if r.key == "root")
    assert f"- personal-wiki: {expected_merged}" in (root_req.system_prompt or "")

    ok_root = SimpleNamespace(
        status="ok",
        reply=json.dumps({"channels": ["personal-wiki"], "picks": []}),
        error_kind=None,
        error_message="",
        duration_ms=10,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )
    more = selector_handle(ctx, (BatchResult("root", ok_root),))
    assert getattr(more, "agentkit_helper_control", None) == "more_requests"
    ch_req = next(r for r in more.requests if r.key == "channel:personal-wiki")
    assert "Notes about `personal-wiki`:" in (ch_req.system_prompt or "")


def test_lint_virtual_pool_preserves_dotfile_and_h5_issue_order() -> None:
    s1_raw = format_item(
        S1,
        "kw l-",
        "03k9ma10003 summary.",
        [SRC],
        f"See [rel](other.md) and {L2} before {L1}.",
        as_of="2026-12-13",
        recorded_at=TS,
    )
    s2_raw = format_item(
        S2,
        f"kw {L1}",
        "Summary with /home/alice/secret.",
        [SRC],
        "Clean body.",
        as_of="2026-12-13",
        recorded_at=TS,
    )
    files: dict[str, bytes] = {
        "v3/store.toml": b"version = 3\n",
        "v3/channels/global.md": format_channel(
            "global", "Global rules.", "always", "2026-12-13", []
        ).encode("utf-8"),
        "v3/items/bad.md": b"bad",
        "v3/items/.md": b"dot",
        "v3/items/..md": b"dotdot",
        "v3/items/-bad.md": b"dash-bad",
        "v3/items/note.txt": b"txt",
        f"v3/items/{S2}.md": s2_raw.encode("utf-8"),
        f"v3/items/{S1}.md": s1_raw.encode("utf-8"),
    }

    checked, issues = lint_virtual_pool(Pool.SYNCED, files)
    assert checked == 6
    assert [(i.file, i.message) for i in issues] == [
        (
            f"synced/v3/items/{S1}.md",
            "H3 relative Markdown prose link found; use bare v3 item IDs instead",
        ),
        (
            f"synced/v3/items/{S2}.md",
            "H5 forbidden machine-local home path in item text",
        ),
        ("synced/v3/items/-bad.md", "invalid v3 item id: '-bad'"),
        ("synced/v3/items/..md", "invalid v3 item id: '.'"),
        ("synced/v3/items/.md", "invalid v3 item id: ''"),
        ("synced/v3/items/bad.md", "invalid v3 item id: 'bad'"),
        ("synced/v3/items/note.txt", "H3 only '.md' files belong inside v3/items/"),
        (
            f"synced/v3/items/{S1}.md",
            f"H5 synced item cannot reference local item: {L1}",
        ),
        (
            f"synced/v3/items/{S1}.md",
            f"H5 synced item cannot reference local item: {L2}",
        ),
        (
            f"synced/v3/items/{S2}.md",
            f"H5 synced item cannot reference local item: {L1}",
        ),
    ]
