from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from archive_helpers import (
    ATTACH_DB as DB,
)
from archive_helpers import (
    ATTACH_RAW as RAW,
)
from archive_helpers import (
    ATTACH_REL as REL,
)
from archive_helpers import (
    PACK_AGY,
    PACK_CHILD,
    PACK_NAME,
    pack_direct,
    pack_packed,
    setup_pack_archive,
)
from archive_helpers import (
    PACK_NATIVE as UID,
)
from archive_helpers import (
    pack_combine as combine,
)
from archive_helpers import (
    pack_companion as companion,
)

import agentkit.agent
from agentkit.agent._cli import main


@pytest.fixture(autouse=True)
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    setup_pack_archive(tmp_path, monkeypatch)


def rejected(capsysbinary: pytest.CaptureFixture[bytes], *args: str) -> None:
    assert main(["view", UID, *args]) == 1
    captured = capsysbinary.readouterr()
    assert captured.out == b""
    assert isinstance(json.loads(captured.err), dict)


def test_list_and_read_companions(
    tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes]
) -> None:
    batch = pack_packed(tmp_path, tmp_path / PACK_NAME)
    child = pack_packed(tmp_path, tmp_path / PACK_CHILD, rel=PACK_CHILD, kind="child")
    empty = f"{UID}/subagents/agent-w.meta.json"
    combine(
        tmp_path,
        batch,
        child.read_bytes(),
        companion(tmp_path),
        companion(tmp_path, empty, b""),
        companion(tmp_path, "other", uid="bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"),
        companion(tmp_path, DB, provider="antigravity"),
    )
    assert main(["view", UID.upper(), "--attachments"]) == 0
    assert json.loads(capsysbinary.readouterr().out) == [
        {"rel": empty, "size": 0, "sha256": sha256(b"").hexdigest()},
        {"rel": REL, "size": len(RAW), "sha256": sha256(RAW).hexdigest()},
    ]
    for rel, raw in [(empty, b""), (REL, RAW)]:
        assert main(["view", UID, "--archive-only", "--attachment", rel]) == 0
        assert capsysbinary.readouterr() == (raw, b"")
        assert not (tmp_path / rel).exists()
    for rel in [
        "other",
        DB,
        "结果.jsonl",
        "./" + REL,
        REL.upper(),
        PACK_NAME,
        PACK_CHILD,
    ]:
        rejected(capsysbinary, "--attachment", rel)
    assert agentkit.agent.read_session_view(thread_id=UID).events[0].text == "ask"


def test_database_and_secondary_transcript(
    tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes]
) -> None:
    provider = "antigravity"
    path = tmp_path / "brain" / UID / "logs/transcript_full.jsonl"
    batch = pack_packed(tmp_path, path, provider=provider, data=PACK_AGY)
    other = f"brain/{UID}/other/transcript_full.jsonl"
    data = b"SQLite format 3\0\xff"
    combine(
        tmp_path,
        batch,
        companion(tmp_path, DB, data, provider=provider),
        companion(tmp_path, other, provider=provider),
    )
    assert main(["view", UID, "--attachment", DB]) == 0
    assert capsysbinary.readouterr() == (data, b"")
    assert main(["view", UID, "--attachment", other]) == 0
    assert capsysbinary.readouterr() == (RAW, b"")
    assert agentkit.agent.read_session_view(path=path).events[0].text == "ask"


@pytest.mark.parametrize("winner", ["empty", "packed", "direct", "tie", "damaged"])
def test_only_winning_primary(
    tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes], winner: str
) -> None:
    origin = tmp_path / PACK_NAME
    old = (
        companion(tmp_path, digest="bad") if winner == "packed" else companion(tmp_path)
    )
    combine(tmp_path, pack_packed(tmp_path, origin), old)
    if winner == "direct":
        pack_direct(tmp_path, 2)
    elif winner == "tie":
        pack_packed(tmp_path, tmp_path / "other" / PACK_NAME)
    else:
        batch = pack_packed(tmp_path, origin, version=2)
        if winner == "packed":
            combine(tmp_path, batch, companion(tmp_path, REL, b"new", version=2))
            assert main(["view", UID, "--attachment", REL]) == 0
            assert capsysbinary.readouterr() == (b"new", b"")
            return
        if winner == "damaged":
            batch.write_bytes(b"")
        else:
            assert main(["view", UID, "--attachments"]) == 0
            assert json.loads(capsysbinary.readouterr().out) == []
    rejected(capsysbinary, "--attachment", REL)


@pytest.mark.parametrize("damage", ["digest", "size", "missing", "gzip"])
def test_no_bytes_before_verification(
    tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes], damage: str
) -> None:
    batch = pack_packed(tmp_path, tmp_path / PACK_NAME)
    src, frames = json.loads(companion(tmp_path))
    if damage == "digest":
        src[7] = "a" * 64
    elif damage == "size":
        src[6] += 1
    else:
        obj = tmp_path / "packs" / frames[0][0]
        if damage == "gzip":
            obj.write_bytes(b"x" * obj.stat().st_size)
        else:
            obj.unlink()
    combine(tmp_path, batch, (json.dumps([src, frames]) + "\n").encode())
    assert main(["view", UID, "--attachments"]) == 0
    assert json.loads(capsysbinary.readouterr().out)[0]["rel"] == REL
    rejected(capsysbinary, "--attachment", REL)


@pytest.mark.parametrize(
    "fields",
    [
        {"version": 2},
        {"origin": "/wrong"},
        {"digest": "bad"},
        {"size": True},
        {"kind": "primary"},
        {"rel": "../x", "origin": "/dir/../x"},
        {"rel": "/x", "origin": "//x"},
        {"rel": "a\\b", "origin": "/a\\b"},
        {},
    ],
)
def test_malformed_group(
    tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes], fields: dict[str, Any]
) -> None:
    batch = pack_packed(tmp_path, tmp_path / PACK_NAME)
    second = () if fields else (companion(tmp_path, REL, b"different"),)
    combine(tmp_path, batch, companion(tmp_path, **fields), *second)
    rejected(capsysbinary, "--attachments")
    rejected(capsysbinary, "--attachment", REL)


@pytest.mark.parametrize(
    "flags",
    [
        ["--attachments"],
        ["--raw"],
        ["--json"],
        ["--source", "t3"],
        ["--view", "trace"],
        ["--start-line", "1"],
        ["--limit", "1"],
        ["--path", "local"],
        ["--thread", UID],
    ],
)
def test_incompatible_modes(
    tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes], flags: list[str]
) -> None:
    combine(tmp_path, pack_packed(tmp_path, tmp_path / PACK_NAME), companion(tmp_path))
    rejected(capsysbinary, "--attachment", REL, *flags)


def test_distinct_names_by_case(
    tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes]
) -> None:
    batch = pack_packed(tmp_path, tmp_path / PACK_NAME)
    a, b = f"{UID}/results/A.txt", f"{UID}/results/a.txt"
    combine(tmp_path, batch, companion(tmp_path, a, b"A"), companion(tmp_path, b, b"a"))
    for rel, data in [(a, b"A"), (b, b"a")]:
        assert main(["view", UID, "--attachment", rel]) == 0
        assert capsysbinary.readouterr() == (data, b"")


def test_ambiguous_provider(
    tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes]
) -> None:
    pack_packed(tmp_path, tmp_path / PACK_NAME)
    path = tmp_path / "brain" / UID / "logs/transcript_full.jsonl"
    pack_packed(tmp_path, path, provider="antigravity", data=PACK_AGY)
    assert main(["view", UID, "--attachments"]) == 1
    captured = capsysbinary.readouterr()
    assert not captured.out
    assert json.loads(captured.err) == {
        "uid": UID,
        "providers": ["antigravity", "claude"],
    }
