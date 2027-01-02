import os
from pathlib import Path

import pytest
from archive_helpers import PACK_NATIVE, T3_CHILD, T3_STAMP, T3_THREAD

from agentkit.agent import _view_archive_index
from agentkit.agent._errors import SessionViewError
from agentkit.agent._view_archive_index import read_index, t3_member_name


def test_single_uuid_keeps_exact_rows_across_case_and_line_endings(
    tmp_path: Path,
) -> None:
    index = tmp_path / "index.tsv"
    upper = PACK_NATIVE.upper()
    mixed = PACK_NATIVE.capitalize()
    index.write_bytes(
        f"#key\tclaude\t{upper}\thost\tdone\tcomment\n"
        f"key\tclaude\t{mixed}\thost\tstaged\tpending\r\n"
        f"key\tclaude\tother\thost\tdone\t{upper}.jsonl\r"
        f"key\tclaude\t {upper} \thost\tdone\tfirst\r"
        f"key\tclaude\t{mixed}\thost\tdone\tsecond".encode() + b"\xff"
    )
    matches = read_index(index, (mixed,))
    rows = matches.rows(PACK_NATIVE, None)
    assert [(row.uid, row.rel) for row in rows] == [
        (upper, "first"),
        (mixed, "second\ufffd"),
    ]


def test_single_uuid_still_validates_matching_rows(tmp_path: Path) -> None:
    index = tmp_path / "index.tsv"
    index.write_text(f"key\tclaude\t{PACK_NATIVE}\n")
    with pytest.raises(SessionViewError, match="columns"):
        read_index(index, (PACK_NATIVE,)).rows(PACK_NATIVE, None)


@pytest.mark.parametrize("session_ids", [(), (PACK_NATIVE,)])
def test_thread_alias_keeps_owner_with_or_without_native_query(
    tmp_path: Path, session_ids: tuple[str, ...]
) -> None:
    index = tmp_path / "index.tsv"
    rel = t3_member_name(T3_THREAD)
    suffix = f"host\tdone\t{rel}\t123\t{T3_STAMP}\tt3thread1\tdigest"
    index.write_text(
        f"key\tclaude\t{PACK_NATIVE.upper()}\thost\tdone\tnative\n"
        f"batch\tt3\t{T3_THREAD}\t{suffix}\n"
        f"batch\tt3\t{T3_CHILD}\t{suffix}\n"
    )
    matches = read_index(index, session_ids, thread_id=T3_CHILD)
    assert tuple(matches.native) == session_ids
    if session_ids:
        assert [row.rel for row in matches.rows(PACK_NATIVE, None)] == ["native"]
    (alias,) = matches.rows(T3_CHILD, "t3")
    assert alias.rel == rel
    assert matches.other_owners == {alias}


def test_non_uuid_session_id_keeps_case(tmp_path: Path) -> None:
    index = tmp_path / "index.tsv"
    index.write_text(
        "key\tclaude\tWorker-42\thost\tdone\texact\n"
        "key\tclaude\tworker-42\thost\tdone\tother\n"
    )
    matches = read_index(index, ("Worker-42",))
    assert [row.rel for row in matches.rows("Worker-42", None)] == ["exact"]


def test_thread_alias_skips_interleaved_non_t3_and_resets_on_other_t3(
    tmp_path: Path,
) -> None:
    index = tmp_path / "index.tsv"
    rel = t3_member_name(T3_THREAD)
    other_rel = t3_member_name("thread:other")
    suffix = f"host\tdone\t{rel}\t123\t{T3_STAMP}\tt3thread1\tdigest"
    other_suffix = f"host\tdone\t{other_rel}\t123\t{T3_STAMP}\tt3thread1\tdigest"
    index.write_text(
        f"batch\t T3 \t{T3_THREAD}\t{suffix}\n"
        "# comment line\n"
        "remote_key\tprovider\tuid\thost\tstatus\trel\n"
        "malformed\trow\n"
        f"batch\tt3\tstaged-thread\thost\tstaged\t{other_rel}\t123\t{T3_STAMP}\tt3thread1\tdigest\n"
        f"key\tclaude\t{PACK_NATIVE}\thost\tdone\tnative\n"
        f"batch\tt3\t{T3_CHILD}\t{suffix}\n"
        f"batch\tt3\tthread:other\t{other_suffix}\n"
        f"batch\tt3\t{T3_CHILD}\t{suffix}\n",
        encoding="utf-8",
    )
    matches = read_index(index, (PACK_NATIVE,), thread_id=T3_CHILD)
    assert [row.rel for row in matches.rows(PACK_NATIVE, None)] == ["native"]
    rows = matches.rows(T3_CHILD, "t3")
    assert len(rows) == 2
    # Only the first alias shares the contiguous owner; the second resets after thread:other,
    # and both produce identical IndexRow values so other_owners holds that single row.
    assert matches.other_owners == {rows[0]}

    # When only the post-reset alias matches, other_owners must stay empty.
    reset_index = tmp_path / "reset.tsv"
    reset_index.write_text(
        f"batch\tt3\t{T3_THREAD}\t{suffix}\n"
        f"batch\tt3\tthread:other\t{other_suffix}\n"
        f"batch\tt3\t{T3_CHILD}\t{suffix}\n",
        encoding="utf-8",
    )
    reset_matches = read_index(reset_index, (), thread_id=T3_CHILD)
    assert len(reset_matches.rows(T3_CHILD, "t3")) == 1
    assert reset_matches.other_owners == set()


def test_json_escaped_owner_still_marks_other_owner(tmp_path: Path) -> None:
    index = tmp_path / "index.tsv"
    target = "thread:alias-1"
    escaped = r"\u0074hread:alias-1"
    rel = t3_member_name(target)
    suffix = f"host\tdone\t{rel}\t123\t{T3_STAMP}\tt3thread1\tdigest"
    index.write_text(
        f"batch\tt3\t{escaped}\t{suffix}\n"
        f"batch\tt3\t{target}\t{suffix}\n",
        encoding="utf-8",
    )
    matches = read_index(index, (), thread_id=target)
    (row,) = matches.rows(target, "t3")
    assert matches.other_owners == {row}


@pytest.mark.parametrize("chunk_size", [7, 17, 64, 128])
def test_chunk_boundaries_universal_newlines_non_ascii_and_long_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chunk_size: int
) -> None:
    monkeypatch.setattr(_view_archive_index, "_SCAN_CHUNK_BYTES", chunk_size)
    monkeypatch.setattr(_view_archive_index, "_BACKWARD_INITIAL_BYTES", chunk_size)
    index = tmp_path / "index.tsv"
    owner = "thread:中文-αβγ"
    alias = "thread:alias-中文"
    rel = t3_member_name(owner)
    suffix = f"host\tdone\t{rel}\t123\t{T3_STAMP}\tt3thread1\tdigest"
    padding = "x" * 200
    index.write_bytes(
        f"#comment\tclaude\t{PACK_NATIVE}\th\tdone\tskip\r\n"
        f"k1\tclaude\t {PACK_NATIVE.upper()} \th\tdone\tfirst\r"
        f"b1\t T3 \t{owner}\t{suffix}\r\r\n"
        f"k2\tcodex\t{padding}\th\tdone\tlong\r\n"
        f"b1\tt3\t{alias}\t{suffix}".encode()
    )
    matches = read_index(index, (PACK_NATIVE,), thread_id=alias)
    assert [row.rel for row in matches.rows(PACK_NATIVE, None)] == ["first"]
    (row,) = matches.rows(alias, "t3")
    assert matches.other_owners == {row}


def test_adversarial_encoding_surrogates_and_multi_uuid(tmp_path: Path) -> None:
    index = tmp_path / "index.tsv"
    uuids = tuple(f"aaaa1111-1111-4111-8111-11111111111{i}" for i in range(5))
    rel = t3_member_name(uuids[0])
    suffix = f"host\tdone\t{rel}\t123\t{T3_STAMP}\tt3thread1\tdigest"
    raw_lines = [
        f"k0\tclaude\t{uuids[0].upper()}\th\tdone\tu0\n".encode(),
        f"k4\tcodex\t{uuids[4]}\th\tdone\tu4\n".encode(),
        b"kbad\tclaude\tbad\xffid\th\tdone\treplaced\n",
        b"kempty\tclaude\t   \th\tdone\tempty_uid\n",
        f"b0\tt3\t{uuids[0]}\t{suffix}\n".encode(),
    ]
    index.write_bytes(b"".join(raw_lines))

    # Multi-UUID + thread_id overlapping one UUID (different case)
    matches = read_index(index, uuids, thread_id=uuids[0])
    assert [r.rel for r in matches.rows(uuids[0], None)] == ["u0"]
    assert [r.rel for r in matches.rows(uuids[4], None)] == ["u4"]
    assert len(matches.rows(uuids[0], "t3")) == 1
    assert matches.other_owners == set()

    # Query containing replacement char falls back to text scan and matches invalid UTF-8 byte.
    rep = read_index(index, ("bad\ufffdid",))
    assert [r.rel for r in rep.rows("bad\ufffdid", None)] == ["replaced"]

    # Empty string query falls back to text scan and matches blank uid column.
    empty = read_index(index, ("",))
    assert [r.rel for r in empty.rows("", None)] == ["empty_uid"]

    # Lone surrogate cannot match UTF-8 decoded text and must not raise.
    surr = read_index(index, ("\ud800",), thread_id="\ud800")
    assert surr.rows("\ud800", None) == []
    assert surr.rows("\ud800", "t3") == []

    # Empty queries return empty matches on regular file.
    none_q = read_index(index, (), thread_id="")
    assert none_q.native == {} and none_q.threads == []


def test_pread_fallback_preserves_forward_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(os, "pread", raising=False)
    monkeypatch.setattr(_view_archive_index, "_SCAN_CHUNK_BYTES", 64)
    monkeypatch.setattr(_view_archive_index, "_BACKWARD_INITIAL_BYTES", 32)
    index = tmp_path / "index.tsv"
    rel = t3_member_name(T3_THREAD)
    suffix = f"host\tdone\t{rel}\t123\t{T3_STAMP}\tt3thread1\tdigest"
    index.write_text(
        f"batch\tt3\t{T3_THREAD}\t{suffix}\n"
        f"batch\tt3\t{T3_CHILD}\t{suffix}\n"
        f"key\tclaude\t{PACK_NATIVE}\thost\tdone\tafter_alias\n",
        encoding="utf-8",
    )
    matches = read_index(index, (PACK_NATIVE,), thread_id=T3_CHILD)
    (alias,) = matches.rows(T3_CHILD, "t3")
    assert matches.other_owners == {alias}
    assert [row.rel for row in matches.rows(PACK_NATIVE, None)] == ["after_alias"]


def test_many_session_ids_fallback_keeps_exact_matches(tmp_path: Path) -> None:
    index = tmp_path / "index.tsv"
    uuids = tuple(f"aaaa1111-1111-4111-8111-11111111{i:04x}" for i in range(20))
    index.write_text(
        "".join(
            f"k{i}\tclaude\t{uid.upper()}\th\tdone\trel-{i}\n"
            for i, uid in enumerate(uuids)
        ),
        encoding="utf-8",
    )
    matches = read_index(index, uuids)
    assert [matches.rows(uid, None)[0].rel for uid in uuids] == [
        f"rel-{i}" for i in range(20)
    ]
