"""Unit tests for v3 catalog listing, item reads, one-shot freshness, and compaction replay."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agentkit.agent import FileSessionTarget
from agentkit.memory import (
    Pool,
    ReadFreshness,
    StoreLayout,
    ValidationError,
    check_read_freshness,
    encode_base32,
    format_read_cmd,
    format_read_freshness,
    list_catalog,
    load_session_context,
    read_item,
    replay_session,
)
from agentkit.memory._cli import main as cli_main
from agentkit.memory._conflicts import (
    ConflictRecord,
    PartnerSnapshot,
    format_conflicts_json,
)
from agentkit.memory._session_state import _load_session_state, _session_path
from tests.memory._support import write_item
from tests.memory.conftest import record_injected

S1 = "s-03k9ma10001"
S2 = "s-03k9ma10002"
S3 = "s-03k9ma10003"
S4 = "s-03k9ma10004"
L1 = "l-03k9ma10001"
L2 = "l-03k9ma10002"

SRC = "session:sess-1@a1b2c3d4#L1-L2#sha:0123456789ab"
TS = "2026-12-13T20:15:00Z"


def _write(
    pool_root: Path,
    item_id: str,
    summary: str,
    body: str,
    *,
    keywords: str = "tag",
    as_of: str = "2026-12-13",
) -> Path:
    return write_item(
        pool_root,
        item_id,
        keywords=keywords,
        summary=summary,
        body=body,
        as_of=as_of,
        source=SRC,
    )[0]


def test_list_catalog_orders_synced_then_local_and_warns(tmp_path: Path) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    _write(synced, S4, "Synced 4.", "Body 4.")
    _write(synced, S1, "Synced 1.", "Body 1.")
    _write(local, L2, "Local 2.", "Local body 2.")
    _write(local, L1, "Local 1.", "Local body 1.")
    (synced / "v3" / "items" / f"{S3}.md").write_text("broken file", encoding="utf-8")

    snap = list_catalog(StoreLayout(synced=synced, local=local))
    assert [(e.pool, e.id) for e in snap.entries] == [
        (Pool.SYNCED, S1),
        (Pool.SYNCED, S4),
        (Pool.LOCAL, L1),
        (Pool.LOCAL, L2),
    ]
    assert len(snap.warnings) == 1
    assert f"synced/{S3}.md" in snap.warnings[0]

    local_only = list_catalog(
        StoreLayout(synced=synced, local=local), pools=(Pool.LOCAL,)
    )
    assert [e.id for e in local_only.entries] == [L1, L2]


def test_read_item_shows_metadata_sources_body_and_logs_telemetry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    _write(synced, S1, "Auth rule.", "Require signed tokens.")
    _write(local, L1, "Host note.", "Runs at ~/local/bin.")

    for item_id, expected_body, expected_pool in (
        (S1, "Require signed tokens.", "synced"),
        (L1, "Runs at ~/local/bin.", "local"),
    ):
        rc = cli_main(
            [
                "read",
                item_id,
                "--synced",
                str(synced),
                "--local",
                str(local),
                "--session",
                "sess-1",
                "--state-dir",
                str(state),
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert expected_body in out
        assert "as_of: 2026-12-13" in out
        assert "state: buffer" in out
        assert SRC in out

        rows = [
            json.loads(line)
            for line in (state / "telemetry.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert rows[-1]["session"] == "sess-1"
        assert rows[-1]["pool"] == expected_pool
        assert rows[-1]["id"] == item_id


def test_one_shot_read_freshness_updates_deletes_and_rearms_on_reread(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    p_s1 = _write(synced, S1, "Rule v1.", "Body v1.")
    p_l1 = _write(local, L1, "Local v1.", "Local body v1.")
    transcript = tmp_path / "t.jsonl"
    transcript.write_text("{}\n", encoding="utf-8")

    added = record_injected(state, "sess-1", [S1, L1, S1], transcript=transcript)
    assert added == (S1, L1)
    assert record_injected(state, "sess-1", [S1]) == ()

    read_item(synced, local, S1, session="sess-1", state_dir=state)
    read_item(synced, local, L1, session="sess-1", state_dir=state)

    os.utime(p_s1, None)
    f0 = check_read_freshness(synced, local, session="sess-1", state_dir=state)
    assert not f0.has_changes
    assert format_read_freshness(f0) == ""

    _write(synced, S1, "Rule v2.", "Body v2.")
    f1 = check_read_freshness(synced, local, session="sess-1", state_dir=state)
    assert [e.id for e in f1.updated_read] == [S1]
    assert f1.deleted_read == ()
    rendered = format_read_freshness(f1)
    assert "superseded" in rendered
    assert "agentkit memory read <id> --session sess-1" in rendered
    assert f"- {S1}: tag | Rule v2." in rendered

    _write(synced, S1, "Rule v3.", "Body v3.")
    assert not check_read_freshness(
        synced, local, session="sess-1", state_dir=state
    ).has_changes

    read_item(synced, local, S1, session="sess-1", state_dir=state)
    _write(synced, S1, "Rule v4.", "Body v4.")
    f3 = check_read_freshness(synced, local, session="sess-1", state_dir=state)
    assert [e.id for e in f3.updated_read] == [S1]

    p_l1.unlink()
    f4 = check_read_freshness(synced, local, session="sess-1", state_dir=state)
    assert f4.deleted_read == (L1,)
    assert "deleted" in format_read_freshness(f4)
    ctx = load_session_context("sess-1", state_dir=state)
    assert ctx.injected == (S1,)
    assert ctx.target == FileSessionTarget.from_input(transcript)

    assert not check_read_freshness(
        synced, local, session="sess-1", state_dir=state
    ).has_changes


def test_freshness_that_exceeds_one_hook_reply_continues_at_the_next_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    ids = [f"s-03k9ma1{encode_base32(n, 4)}" for n in range(1, 41)]
    paths = [_write(synced, item_id, "Rule v1.", "Body v1.") for item_id in ids]
    for item_id in ids:
        read_item(synced, None, item_id, session="s-big", state_dir=state)
    for item_id in ids[:30]:
        _write(synced, item_id, "Rule v2.", "Body v2.")
    for path in paths[30:]:
        path.unlink()

    limit = 800
    monkeypatch.setattr("agentkit.memory._replay._MAX_HOOK_REPLY_BYTES", limit)
    updated: list[str] = []
    deleted: list[str] = []
    checks = 0
    while (
        found := check_read_freshness(synced, None, session="s-big", state_dir=state)
    ).has_changes:
        assert len(json.dumps(format_read_freshness(found))) <= limit
        updated += [e.id for e in found.updated_read]
        deleted += found.deleted_read
        checks += 1
    assert checks > 1
    assert (sorted(updated), sorted(deleted)) == (ids[:30], ids[30:])


def test_malformed_file_does_not_emit_false_deletion_notice(tmp_path: Path) -> None:
    synced = tmp_path / "synced"
    state = tmp_path / "state"
    p1 = _write(synced, S1, "Rule 1.", "Body 1.")
    read_item(synced, None, S1, session="s1", state_dir=state)

    p1.write_text("temporarily broken yaml", encoding="utf-8")
    f_bad = check_read_freshness(synced, None, session="s1", state_dir=state)
    assert f_bad.deleted_read == ()
    assert f_bad.updated_read == ()
    assert len(f_bad.warnings) == 1

    _write(synced, S1, "Rule 1.", "Repaired body 2.")
    f_fixed = check_read_freshness(synced, None, session="s1", state_dir=state)
    assert [e.id for e in f_fixed.updated_read] == [S1]


def test_a_missing_pool_or_bad_redirects_do_not_look_like_deleted_cards(
    tmp_path: Path,
) -> None:
    synced, local, state = (tmp_path / name for name in ("synced", "local", "state"))
    path = _write(synced, S1, "Rule v1.", "Body 1.")
    local_path = _write(local, L1, "Local rule.", "Body 1.")
    for item_id in (S1, L1):
        read_item(synced, local, item_id, session="s1", state_dir=state)

    def _check() -> ReadFreshness:
        return check_read_freshness(synced, local, session="s1", state_dir=state)

    synced.rename(tmp_path / "away")
    local_path.unlink()
    assert _check().deleted_read == (L1,)
    (tmp_path / "away").rename(synced)
    _write(local, L1, "Local rule.", "Body 1.")
    read_item(synced, local, L1, session="s1", state_dir=state)
    _write(synced, S1, "Rule v2.", "Body 2.")
    redirects = synced / "v3" / "redirects.tsv"
    redirects.write_text("bad row\n", encoding="utf-8")
    path.rename(tmp_path / "card")
    _write(local, L1, "Local rule v2.", "Body 2.")
    found = _check()
    assert "redirects.tsv line 1" in found.warnings[0]
    assert found.deleted_read == () and [e.id for e in found.updated_read] == [L1]
    (tmp_path / "card").rename(path)
    assert [entry.id for entry in _check().updated_read] == [S1]


def test_replay_session_clears_read_prunes_deleted_and_returns_live_catalog(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    local = tmp_path / "local"
    state = tmp_path / "state"
    _write(synced, S1, "Synced v1.", "Body 1.")
    p_s2 = _write(synced, S2, "Will delete.", "Body 2.")
    _write(local, L1, "Local v1", "Local body 1.")

    record_injected(state, "s-compact", [L1, S2, S1])
    for item_id in (L1, S2, S1):
        read_item(synced, local, item_id, session="s-compact", state_dir=state)

    _write(synced, S1, "Synced v2", "Body 1 updated.")
    p_s2.unlink()

    plan = replay_session(synced, local, session="s-compact", state_dir=state)
    assert {m.id for m in plan.replayed_items} == {S1, L1}
    assert "--session s-compact" in plan.text
    assert f"- {S1} [2026-12-13]: Synced v2. Body 1 updated." in plan.text
    assert f"- {L1} [2026-12-13]: Local v1. Local body 1." in plan.text
    assert S2 not in plan.text

    assert load_session_context("s-compact", state_dir=state).injected == (S1, L1)
    assert not check_read_freshness(
        synced, local, session="s-compact", state_dir=state
    ).has_changes


def test_replayed_catalog_grows_and_shrinks_with_the_reads_between_compactions(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    ids = [f"s-03k9ma1{encode_base32(n, 4)}" for n in range(1, 13)]
    for item_id in ids:
        _write(synced, item_id, "Rule.", "Body.")

    for reads in (ids[:3], ids[2:3], ids[2:8], [], ids[9:11]):
        record_injected(state, "s-long", ids)
        for item_id in reads:
            read_item(synced, None, item_id, session="s-long", state_dir=state)
        plan = replay_session(synced, None, session="s-long", state_dir=state)
        latest_first = tuple(reversed(reads))
        assert tuple(m.id for m in plan.replayed_items) == latest_first
        assert load_session_context("s-long", state_dir=state).injected == latest_first


def test_replay_session_rejects_unavailable_referenced_pool_and_allows_unreferenced_pool(
    tmp_path: Path,
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    _write(synced, S1, "Synced 1.", "Body 1.")
    _write(local, L1, "Local 1.", "Local body 1.")

    session = "s-missing-pool"
    record_injected(state, session, [S1, L1])
    read_item(synced, local, L1, session=session, state_dir=state)

    synced.rename(tmp_path / "synced-away")
    with pytest.raises(ValidationError, match="synced pool is unavailable"):
        replay_session(synced, local, session=session, state_dir=state)

    preserved = _load_session_state(_session_path(state, session))
    assert set(preserved.read) == {L1}
    assert set(preserved.injected) == {S1, L1}

    local_only_session = "s-local-only"
    record_injected(state, local_only_session, [L1])
    read_item(None, local, L1, session=local_only_session, state_dir=state)
    local_plan = replay_session(
        synced, local, session=local_only_session, state_dir=state
    )
    assert [m.id for m in local_plan.replayed_items] == [L1]

    (tmp_path / "synced-away").rename(synced)
    restored = replay_session(synced, local, session=session, state_dir=state)
    assert [m.id for m in restored.replayed_items] == [L1]


def test_corrupted_session_state_recovers_and_rejects_blank_session(
    tmp_path: Path,
) -> None:
    synced = tmp_path / "synced"
    state = tmp_path / "state"
    _write(synced, S1, "Rule.", "Body.")
    record_injected(state, "s1", [S1])

    for snap in (state / "sessions").glob("*.json"):
        snap.write_text("{not valid json", encoding="utf-8")
    recovered = check_read_freshness(synced, None, session="s1", state_dir=state)
    assert not recovered.has_changes
    assert recovered.warnings

    with pytest.raises(ValidationError, match="session"):
        check_read_freshness(synced, None, session="   ", state_dir=state)
    with pytest.raises(ValidationError, match="session"):
        read_item(synced, None, S1, session="", state_dir=state)


def test_cli_list_and_read_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    synced = tmp_path / "synced"
    _write(synced, S1, "Use for retries.", "Backoff body.", keywords="http")

    assert cli_main(["list", "--synced", str(synced), "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["buffer"] == [
        {
            "pool": "synced",
            "id": S1,
            "as_of": "2026-12-13",
            "keywords": "http",
            "summary": "Use for retries.",
        }
    ]
    assert listed["channels"][0]["slug"] == "global"

    assert cli_main(["read", S1, "--synced", str(synced), "--json"]) == 0
    item_json = json.loads(capsys.readouterr().out)
    assert item_json["id"] == S1
    assert item_json["as_of"] == "2026-12-13"
    assert item_json["recorded_at"] == TS
    assert item_json["state"] == "buffer"
    assert item_json["sources"] == [SRC]
    assert item_json["body"] == "Backoff body."


def test_format_read_cmd_and_notices_include_quoted_host_config(tmp_path: Path) -> None:
    assert format_read_cmd("sess-1") == "agentkit memory read <id> --session sess-1"
    assert format_read_cmd("-lead") == "agentkit memory read <id> --session=-lead"
    spaced_cfg = tmp_path / "my config" / "host.toml"
    assert (
        format_read_cmd("sess-1", host_config=spaced_cfg)
        == f"agentkit memory read <id> --session sess-1 --host '{spaced_cfg.resolve()}'"
    )
    rel_cfg = Path("-dash/host.toml")
    assert (
        format_read_cmd("sess-1", host_config=rel_cfg)
        == f"agentkit memory read <id> --session sess-1 --host {rel_cfg.resolve()}"
    )

    synced = tmp_path / "synced"
    state = tmp_path / "state"
    _write(synced, S1, "Rule v1.", "Body v1.")
    record_injected(state, "sess-h", [S1])
    read_item(synced, None, S1, session="sess-h", state_dir=state)
    _write(synced, S1, "Rule v2.", "Body v2.")

    freshness = check_read_freshness(synced, None, session="sess-h", state_dir=state)
    fresh_text = format_read_freshness(freshness, host_config=spaced_cfg)
    assert (
        f"agentkit memory read <id> --session sess-h --host '{spaced_cfg}'"
        in fresh_text
    )

    replay_plan = replay_session(
        synced, None, session="sess-h", state_dir=state, host_config=spaced_cfg
    )
    assert (
        f"agentkit memory read <id> --session sess-h --host '{spaced_cfg}'"
        in replay_plan.text
    )


def test_replay_session_rejects_unavailable_pool_referenced_in_earlier_history(
    tmp_path: Path,
) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    _, rev_s1 = write_item(
        synced, S1, keywords="tag", summary="Synced rule.", body="Body S1.", source=SRC
    )
    _, rev_l1 = write_item(
        local, L1, keywords="tag", summary="Local rule.", body="Body L1.", source=SRC
    )
    (local / "v3" / "conflicts.json").write_text(
        format_conflicts_json(
            [
                ConflictRecord(
                    id_a=L1,
                    id_b=S1,
                    rev_a=rev_l1,
                    rev_b=rev_s1,
                    noted_at=TS,
                    partner_snapshot=PartnerSnapshot(
                        id=S1,
                        rev=rev_s1,
                        keywords="tag",
                        summary="Synced rule.",
                        as_of="2026-12-13",
                        sources=(SRC,),
                    ),
                )
            ]
        ),
        encoding="utf-8",
    )

    session = "s-earlier-pool"
    record_injected(state, session, [S1, L1])
    first = replay_session(synced, local, session=session, state_dir=state)
    assert first.replayed_items == ()
    assert load_session_context(session, state_dir=state).injected == ()
    assert load_session_context(session, state_dir=state).delivered == (S1, L1)

    local.rename(tmp_path / "local-away")
    read_item(synced, local, S1, session=session, state_dir=state)

    with pytest.raises(ValidationError, match="local pool is unavailable"):
        replay_session(synced, local, session=session, state_dir=state)

    preserved = _load_session_state(_session_path(state, session))
    assert set(preserved.read) == {S1}
    assert preserved.earlier == [S1, L1]

    (tmp_path / "local-away").rename(local)
    restored = replay_session(synced, local, session=session, state_dir=state)
    assert "[CONFLICT" in restored.text
    assert {m.id for m in restored.replayed_items} == {S1, L1}


def test_freshness_preserves_deleted_and_redirected_reads_in_delivery_history(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    p_s1 = _write(synced, S1, "Deleted rule.", "Body 1.")
    p_s2 = _write(synced, S2, "Redirected rule.", "Body 2.")
    p_s3 = _write(synced, S3, "Surviving rule.", "Body 3.")
    _write(synced, S4, "Redirect target.", "Body 4.")

    session = "s-fresh-history"
    record_injected(state, session, [S1, S2])
    for item_id in (S1, S2, S3):
        read_item(synced, None, item_id, session=session, state_dir=state)

    p_s1.unlink()
    p_s2.unlink()
    (synced / "v3" / "redirects.tsv").write_text(
        f"{S2}\t{S4}\t2026-12-13\n", encoding="utf-8"
    )

    freshness = check_read_freshness(synced, None, session=session, state_dir=state)
    assert freshness.deleted_read == (S1,)
    assert freshness.redirected_read == ((S2, (S4,)),)

    ctx = load_session_context(session, state_dir=state)
    assert ctx.read == (S3,)
    assert ctx.injected == ()
    assert ctx.delivered == (S1, S2, S3)

    replay_session(synced, None, session=session, state_dir=state)
    read_item(synced, None, S3, session=session, state_dir=state)
    p_s3.unlink()
    freshness2 = check_read_freshness(synced, None, session=session, state_dir=state)
    assert freshness2.deleted_read == (S3,)
    after = _load_session_state(_session_path(state, session))
    assert after.earlier == [S1, S2, S3]
    assert load_session_context(session, state_dir=state).delivered == (S1, S2, S3)
