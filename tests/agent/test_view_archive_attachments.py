from __future__ import annotations

import gzip
import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
import test_view_archive_packs as packs

import agentkit.agent
from agentkit.agent._cli import main
from agentkit.agent._view_archive_pack import Version

archive = packs.archive
UID = packs.NATIVE
REL = f"{UID}/tool-results/结果.jsonl"
RAW = b"\x00\xff\r\n\x80"
DB = f"conversations/{UID}.db"


def companion(home: Path, rel: str = REL, data: bytes = RAW, **fields: Any) -> bytes:
    source = Version(
        "claude",
        UID,
        str(home / rel),
        rel,
        packs.OLD,
        1,
        len(data),
        sha256(data).hexdigest(),
        "attachment",
    )._replace(**fields)
    frames = []
    if data:
        payload = gzip.compress(data)
        name = sha256(payload).hexdigest() + ".gz"
        (home / "packs" / name).write_bytes(payload)
        frames.append([name, 0, len(payload), len(payload)])
    return (json.dumps([source, frames], separators=(",", ":")) + "\n").encode()


def combine(home: Path, batch: Path, *records: bytes | Path) -> None:
    parts = [r.read_bytes() if isinstance(r, Path) else r for r in (batch, *records)]
    data = b"".join(sorted(parts))
    name = sha256(data).hexdigest() + ".batch"
    (home / "packs" / name).write_bytes(data)
    index = home / "index"
    text = index.read_text()
    for item in (batch, *records):
        if isinstance(item, Path):
            text = text.replace(item.name, name)
    index.write_text(text)


def rejected(capsysbinary: pytest.CaptureFixture[bytes], *args: str) -> None:
    assert main(["view", UID, *args]) == 1
    captured = capsysbinary.readouterr()
    assert captured.out == b""
    assert isinstance(json.loads(captured.err), dict)


def test_list_and_read_companions(
    tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes]
) -> None:
    batch = packs.packed(tmp_path, tmp_path / packs.NAME)
    child = packs.packed(
        tmp_path, tmp_path / packs.CHILD, rel=packs.CHILD, kind="child"
    )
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
        packs.NAME,
        packs.CHILD,
    ]:
        rejected(capsysbinary, "--attachment", rel)
    assert agentkit.agent.read_session_view(thread_id=UID).events[0].text == "ask"


def test_database_and_secondary_transcript(
    tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes]
) -> None:
    provider = "antigravity"
    path = tmp_path / "brain" / UID / "logs/transcript_full.jsonl"
    batch = packs.packed(tmp_path, path, provider=provider, data=packs.AGY)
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
    origin = tmp_path / packs.NAME
    old = (
        companion(tmp_path, digest="bad") if winner == "packed" else companion(tmp_path)
    )
    combine(tmp_path, packs.packed(tmp_path, origin), old)
    if winner == "direct":
        packs.direct(tmp_path, 2)
    elif winner == "tie":
        packs.packed(tmp_path, tmp_path / "other" / packs.NAME)
    else:
        batch = packs.packed(tmp_path, origin, version=2)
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
    batch = packs.packed(tmp_path, tmp_path / packs.NAME)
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
    batch = packs.packed(tmp_path, tmp_path / packs.NAME)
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
    combine(
        tmp_path, packs.packed(tmp_path, tmp_path / packs.NAME), companion(tmp_path)
    )
    rejected(capsysbinary, "--attachment", REL, *flags)


def test_distinct_names_by_case(
    tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes]
) -> None:
    batch = packs.packed(tmp_path, tmp_path / packs.NAME)
    a, b = f"{UID}/results/A.txt", f"{UID}/results/a.txt"
    combine(tmp_path, batch, companion(tmp_path, a, b"A"), companion(tmp_path, b, b"a"))
    for rel, data in [(a, b"A"), (b, b"a")]:
        assert main(["view", UID, "--attachment", rel]) == 0
        assert capsysbinary.readouterr() == (data, b"")


def test_ambiguous_provider(
    tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes]
) -> None:
    packs.packed(tmp_path, tmp_path / packs.NAME)
    path = tmp_path / "brain" / UID / "logs/transcript_full.jsonl"
    packs.packed(tmp_path, path, provider="antigravity", data=packs.AGY)
    assert main(["view", UID, "--attachments"]) == 1
    captured = capsysbinary.readouterr()
    assert not captured.out
    assert json.loads(captured.err) == {
        "uid": UID,
        "providers": ["antigravity", "claude"],
    }
