from pathlib import Path

import pytest
from archive_helpers import PACK_NATIVE, T3_CHILD, T3_STAMP, T3_THREAD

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
