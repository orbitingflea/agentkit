"""Regression tests for skipping unchanged atomic writes in `_locked_session`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import FileSessionTarget
from agentkit.memory import _session_state as session_state_mod
from agentkit.memory import (
    check_read_freshness,
    encode_base32,
    load_session_context,
    read_item,
)
from agentkit.memory._session_state import _load_session_state, _session_path
from tests.memory._support import write_item
from tests.memory.conftest import record_injected

S1 = "s-03k9ma10001"
S2 = "s-03k9ma10002"
S3 = "s-03k9ma10003"
S4 = "s-03k9ma10004"
SRC = "session:sess-1@a1b2c3d4#L1-L2#sha:0123456789ab"


def _write(pool_root: Path, item_id: str, summary: str, body: str) -> Path:
    return write_item(
        pool_root,
        item_id,
        keywords="tag",
        summary=summary,
        body=body,
        as_of="2026-12-13",
        source=SRC,
    )[0]


def _spy_atomic_writes(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    writes: list[Path] = []
    real_write = session_state_mod.atomic_write_bytes

    def _wrapped(path: Path, data: bytes, **kwargs: Any) -> None:
        writes.append(path)
        real_write(path, data, **kwargs)

    monkeypatch.setattr(session_state_mod, "atomic_write_bytes", _wrapped)
    return writes


def test_unchanged_check_read_freshness_skips_atomic_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    transcript = tmp_path / "t.jsonl"
    transcript.write_text("{}\n", encoding="utf-8")
    target = FileSessionTarget.from_input(transcript)

    # 0-read existing session
    sess_empty = "sess-empty"
    assert not check_read_freshness(
        synced, None, session=sess_empty, state_dir=state, target=target
    ).has_changes
    empty_path = _session_path(state, sess_empty)
    empty_stat = empty_path.stat()
    empty_bytes = empty_path.read_bytes()

    # 10-read existing session
    sess_ten = "sess-ten"
    ids = [f"s-03k9ma1{encode_base32(n, 4)}" for n in range(1, 11)]
    for idx, item_id in enumerate(ids, start=1):
        _write(synced, item_id, f"Rule {idx}.", f"Body {idx}.")
    record_injected(state, sess_ten, ids, transcript=transcript)
    for item_id in ids:
        read_item(synced, None, item_id, session=sess_ten, state_dir=state)
    ten_path = _session_path(state, sess_ten)
    ten_stat = ten_path.stat()
    ten_bytes = ten_path.read_bytes()

    writes = _spy_atomic_writes(monkeypatch)

    for target_arg in (None, target):
        f_empty = check_read_freshness(
            synced, None, session=sess_empty, state_dir=state, target=target_arg
        )
        assert not f_empty.has_changes
        assert f_empty.warnings == ()

        f_ten = check_read_freshness(
            synced, None, session=sess_ten, state_dir=state, target=target_arg
        )
        assert not f_ten.has_changes
        assert f_ten.warnings == ()

    assert writes == []
    assert (empty_path.stat().st_ino, empty_path.stat().st_mtime_ns) == (
        empty_stat.st_ino,
        empty_stat.st_mtime_ns,
    )
    assert empty_path.read_bytes() == empty_bytes
    assert (ten_path.stat().st_ino, ten_path.stat().st_mtime_ns) == (
        ten_stat.st_ino,
        ten_stat.st_mtime_ns,
    )
    assert ten_path.read_bytes() == ten_bytes


def test_first_creation_writes_session_file_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    session = "sess-first-create"
    snap_path = _session_path(state, session)
    assert not snap_path.exists()

    writes = _spy_atomic_writes(monkeypatch)
    first = check_read_freshness(synced, None, session=session, state_dir=state)
    assert not first.has_changes
    assert writes == [snap_path]
    assert snap_path.exists()
    assert (snap_path.stat().st_mode & 0o777) == 0o600
    assert json.loads(snap_path.read_text(encoding="utf-8"))["session"] == session

    stat_after_create = snap_path.stat()
    second = check_read_freshness(synced, None, session=session, state_dir=state)
    assert not second.has_changes
    assert writes == [snap_path]
    assert (snap_path.stat().st_ino, snap_path.stat().st_mtime_ns) == (
        stat_after_create.st_ino,
        stat_after_create.st_mtime_ns,
    )


def test_corruption_and_normalization_recovery_write_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    session = "sess-recover"
    snap_path = _session_path(state, session)
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    writes = _spy_atomic_writes(monkeypatch)

    # 1. Malformed JSON recovers and writes clean snapshot.
    snap_path.write_text("{broken json", encoding="utf-8")
    f_corrupt = check_read_freshness(synced, None, session=session, state_dir=state)
    assert f_corrupt.warnings
    assert len(writes) == 1
    assert json.loads(snap_path.read_text(encoding="utf-8"))["session"] == session

    # Subsequent unchanged call does not rewrite.
    assert not check_read_freshness(
        synced, None, session=session, state_dir=state
    ).warnings
    assert len(writes) == 1

    # 2. Non-object JSON recovers and writes clean snapshot.
    snap_path.write_text("[1, 2, 3]\n", encoding="utf-8")
    f_array = check_read_freshness(synced, None, session=session, state_dir=state)
    assert f_array.warnings
    assert len(writes) == 2

    # 3. Valid JSON that is normalized on load (extra keys, formatting).
    snap_path.write_text(
        json.dumps(
            {
                "extra": True,
                "session": session,
                "round": -5,
                "read_seq": 0,
                "injected": [
                    {"id": S1, "round": 1, "line_hash": "abc", "grade": 99, "seq": 1}
                ],
                "read": {},
                "seen_conflicts": {},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    f_norm = check_read_freshness(synced, None, session=session, state_dir=state)
    assert f_norm.warnings == ()
    assert len(writes) == 3
    normalized = json.loads(snap_path.read_text(encoding="utf-8"))
    assert "extra" not in normalized
    assert "seen_conflicts" not in normalized
    assert normalized["round"] == 0
    assert "grade" not in normalized["injected"][0]
    assert snap_path.read_bytes().endswith(b"\n")

    # Subsequent unchanged call skips write now that bytes are canonical.
    check_read_freshness(synced, None, session=session, state_dir=state)
    assert len(writes) == 3

    # 4. Malformed read table emits warning and rewrites canonical JSON.
    snap_path.write_text(
        json.dumps(
            {"injected": [], "read": [], "read_seq": 0, "round": 0, "session": session},
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    f_bad_read = check_read_freshness(synced, None, session=session, state_dir=state)
    assert any("read" in w for w in f_bad_read.warnings)
    assert len(writes) == 4
    assert json.loads(snap_path.read_text(encoding="utf-8"))["read"] == {}

    # 5. Canonical bytes with overly broad permissions (0644) rewrite to restore 0600.
    snap_path.chmod(0o644)
    f_perm = check_read_freshness(synced, None, session=session, state_dir=state)
    assert f_perm.warnings == ()
    assert len(writes) == 5
    assert (snap_path.stat().st_mode & 0o777) == 0o600

    # Subsequent unchanged call skips write now that mode is 0600 and bytes are canonical.
    check_read_freshness(synced, None, session=session, state_dir=state)
    assert len(writes) == 5


def test_target_change_and_read_freshness_changes_write_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    _write(synced, S1, "Rule 1 v1.", "Body 1 v1.")
    p2 = _write(synced, S2, "Rule 2 v1.", "Body 2 v1.")
    p3 = _write(synced, S3, "Rule 3 v1.", "Body 3 v1.")
    _write(synced, S4, "Rule 4 v1.", "Body 4 v1.")

    t1_file = tmp_path / "t1.jsonl"
    t2_file = tmp_path / "t2.jsonl"
    t1_file.write_text("{}\n", encoding="utf-8")
    t2_file.write_text("{}\n", encoding="utf-8")
    target1 = FileSessionTarget.from_input(t1_file)
    target2 = FileSessionTarget.from_input(t2_file)

    session = "sess-mutations"
    record_injected(state, session, [S1, S2, S3], transcript=t1_file)
    for item_id in (S1, S2, S3):
        read_item(synced, None, item_id, session=session, state_dir=state)

    writes = _spy_atomic_writes(monkeypatch)

    # Target update writes once and persists.
    check_read_freshness(synced, None, session=session, state_dir=state, target=target2)
    assert len(writes) == 1
    assert load_session_context(session, state_dir=state).target == target2

    # Same target again does not write.
    check_read_freshness(synced, None, session=session, state_dir=state, target=target2)
    assert len(writes) == 1
    assert target1 != target2

    # Updated read writes once and clears the read hash of S1.
    _write(synced, S1, "Rule 1 v2.", "Body 1 v2.")
    f_upd = check_read_freshness(synced, None, session=session, state_dir=state)
    assert [e.id for e in f_upd.updated_read] == [S1]
    assert len(writes) == 2
    read_after_upd = _load_session_state(_session_path(state, session)).read
    assert read_after_upd[S1]["sha256"] == ""

    # Redirected read writes once and pops S2 from read and injected.
    p2.unlink()
    (synced / "v3" / "redirects.tsv").write_text(
        f"{S2}\t{S4}\t2026-12-13\n", encoding="utf-8"
    )
    f_redir = check_read_freshness(synced, None, session=session, state_dir=state)
    assert f_redir.redirected_read == ((S2, (S4,)),)
    assert len(writes) == 3
    st_after_redir = _load_session_state(_session_path(state, session))
    assert S2 not in st_after_redir.read
    assert S2 not in st_after_redir.injected

    # Deleted read writes once and pops S3 from read and injected.
    p3.unlink()
    f_del = check_read_freshness(synced, None, session=session, state_dir=state)
    assert f_del.deleted_read == (S3,)
    assert len(writes) == 4
    st_after_del = _load_session_state(_session_path(state, session))
    assert S3 not in st_after_del.read
    assert S3 not in st_after_del.injected

    # Subsequent unchanged call performs zero writes.
    f_clean = check_read_freshness(synced, None, session=session, state_dir=state)
    assert not f_clean.has_changes
    assert len(writes) == 4


def test_deferred_freshness_notices_write_on_progress_then_skip_when_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    ids = [f"s-03k9ma1{encode_base32(n, 4)}" for n in range(1, 21)]
    for item_id in ids:
        _write(synced, item_id, "Rule v1.", "Body v1.")
        read_item(synced, None, item_id, session="s-defer", state_dir=state)
    for item_id in ids:
        _write(synced, item_id, "Rule v2.", "Body v2.")

    monkeypatch.setattr("agentkit.memory._replay._MAX_HOOK_REPLY_BYTES", 600)
    writes = _spy_atomic_writes(monkeypatch)

    seen: list[str] = []
    batches = 0
    for _ in range(len(ids) + 1):
        found = check_read_freshness(synced, None, session="s-defer", state_dir=state)
        if not found.has_changes:
            break
        assert found.updated_read
        seen.extend(e.id for e in found.updated_read)
        batches += 1
    else:
        pytest.fail("deferred freshness did not converge")

    assert batches > 1
    assert sorted(seen) == ids
    # One write per non-empty batch; the terminating empty check wrote nothing.
    assert len(writes) == batches
