from __future__ import annotations

import gzip
import json
import os
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import pytest

import agentkit.agent
from agentkit.agent._cli import main

NATIVE = "aaaa1111-1111-4111-8111-111111111111"
WORKER = "thread:delegated-task:sample"
CLAUDE = (
    '{"type":"user","message":{"role":"user","content":"ask"}}\n'
    '{"type":"assistant","message":{"role":"assistant","content":"reply"}}\n'
)
AGY = (
    '{"type":"USER_INPUT","step_index":0,"content":"ask"}\n'
    '{"type":"PLANNER_RESPONSE","step_index":1,"content":"reply"}\n'
)
CODEX = (
    '{"type":"response_item","payload":{"type":"message","role":"user","content":"ask"}}\n'
    '{"type":"response_item","payload":{"type":"message","role":"assistant","content":"reply"}}\n'
)
STAMP = "2026-12-01T00:00:00Z"
OLD = "2026-11-30T00:00:00Z"
NAME = f"{NATIVE}.jsonl"
CHILD = f"{NATIVE}/subagents/agent-aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa.jsonl"


@pytest.fixture(autouse=True)
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("T3CODE_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    (tmp_path / "packs").mkdir()
    (tmp_path / ".agentkit").mkdir()
    (tmp_path / ".agentkit/config.json").write_text(
        json.dumps(
            {
                "transcriptArchive": {
                    "dir": "~/direct",
                    "index": "~/index",
                    "packDir": "~/packs",
                }
            }
        )
    )


def direct(home: Path, version: int, stamp: str = STAMP) -> Path:
    key = f"claude/2026-12-01/{NATIVE}__v{version}"
    path = home / "direct" / key / NAME
    path.parent.mkdir(parents=True)
    path.write_text(CLAUDE.replace("ask", "direct"))
    with (home / "index").open("a") as out:
        print(
            f"store:{key}\tclaude\t{NATIVE}\towner\tverified\t{NAME}\t{path.stat().st_size}\t{stamp}",
            file=out,
        )
    return path


def packed(
    home: Path,
    origin: Path,
    *,
    version: int = 1,
    stamp: str = STAMP,
    provider: str = "claude",
    data: str = CLAUDE,
    kind: str = "primary",
    rel: str | None = None,
    uid: str = NATIVE,
) -> Path:
    rel = rel or origin.name
    raw = data.encode()
    digest = sha256(raw).hexdigest()
    frames = []
    for offset in range(0, len(raw), 16 << 20):
        chunk = raw[offset : offset + (16 << 20)]
        prefix = gzip.compress(b"unrelated")
        frame = gzip.compress(chunk)
        payload = prefix + frame + b"other"
        name = sha256(payload).hexdigest() + ".gz"
        (home / "packs" / name).write_bytes(payload)
        frames.append([name, len(prefix), len(frame), len(payload)])
    src = [provider, uid, str(origin), rel, stamp, version, len(raw), digest, kind]
    manifest = (json.dumps([src, frames], separators=(",", ":")) + "\n").encode()
    batch = home / "packs" / (sha256(manifest).hexdigest() + ".batch")
    batch.write_bytes(manifest)
    with (home / "index").open("a") as out:
        print(
            f"store:trial/sessions/{batch.name}\t{provider}\t{uid}\towner\tverified\t{rel}\t{len(raw)}\t{stamp}\tpack1\t{digest}",
            file=out,
        )
    return batch


@pytest.mark.parametrize(
    "provider,driver,name,data",
    [
        ("claude", "claudeAgent", NAME, CLAUDE),
        ("codex", "codex", f"rollout-2026-12-01-{NATIVE}.jsonl", CODEX),
        ("antigravity", "antigravity", "transcript_full.jsonl", AGY),
    ],
)
def test_packed_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    provider: str,
    driver: str,
    name: str,
    data: str,
) -> None:
    (tmp_path / "userdata").mkdir()
    with closing(sqlite3.connect(tmp_path / "userdata/statev2.sqlite")) as db, db:
        db.executescript("""
            CREATE TABLE orchestration_v2_projection_threads(thread_id, deleted_at);
            CREATE TABLE orchestration_v2_projection_provider_threads(provider_thread_id,thread_id,driver,payload_json);
            CREATE TABLE orchestration_v2_projection_run_attempts(provider_thread_id,thread_id,payload_json);
            """)
        db.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES (?,?)",
            (WORKER, STAMP),
        )
        ref = {
            "nativeThreadRef": {
                "nativeId": NATIVE.upper(),
                "driver": driver,
                "strength": "strong",
            }
        }
        db.execute(
            "INSERT INTO orchestration_v2_projection_provider_threads VALUES ('p',?,?,?)",
            (WORKER, driver, json.dumps(ref)),
        )
    origin = tmp_path / "subagents" / "旧" / provider / NATIVE / name
    packed(tmp_path, origin, provider=provider, data=data)
    for target in (NATIVE, WORKER, str(origin)):
        assert main(["view", target, "--json", "--view", "messages"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["source"] == "archive"
        assert [event["text"] for event in result["events"]] == ["ask", "reply"]


def test_original_path_and_child_before_version(tmp_path: Path) -> None:
    first = tmp_path / "old" / NAME
    other = tmp_path / "new" / NAME
    child = tmp_path / "new" / CHILD
    packed(tmp_path, first, stamp=OLD)
    packed(tmp_path, other, data=CLAUDE.replace("ask", "new"))
    packed(
        tmp_path,
        child,
        kind="child",
        rel=CHILD,
        version=3,
        data=CLAUDE.replace("ask", "child"),
    )
    assert agentkit.agent.read_session_view(thread_id=NATIVE).events[0].text == "new"
    assert agentkit.agent.read_session_view(path=first).events[0].text == "ask"
    assert agentkit.agent.read_session_view(path=child).events[0].text == "child"
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(path=tmp_path / "unknown" / NAME)


@pytest.mark.parametrize(
    "version,stamp,winner",
    [(10, STAMP, "ask"), (1, STAMP, "direct"), (10, OLD, "direct")],
)
def test_mixed_versions(tmp_path: Path, version: int, stamp: str, winner: str) -> None:
    plain = direct(tmp_path, 2)
    batch = packed(tmp_path, tmp_path / NAME, version=version, stamp=stamp)
    assert agentkit.agent.read_session_view(thread_id=NATIVE).events[0].text == winner
    assert (
        agentkit.agent.read_session_view(path=tmp_path / NAME).events[0].text == winner
    )
    if winner == "direct":
        plain.unlink()
    else:
        frame = json.loads(batch.read_text())[1][-1]
        (tmp_path / "packs" / frame[0]).unlink()
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=NATIVE)


def test_missing_latest_direct(tmp_path: Path) -> None:
    direct(tmp_path, 1)
    direct(tmp_path, 2).unlink()
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(path=tmp_path / NAME)


@pytest.mark.parametrize(
    "invalid",
    [
        "digest",
        "format",
        "time",
        "size",
        "manifest",
        "config",
        "symlink",
        "fifo",
        "frame",
        "kind",
        "origin",
    ],
)
def test_bad_new_version_never_returns_old_content(
    tmp_path: Path, invalid: str
) -> None:
    direct(tmp_path, 1, OLD)
    batch = packed(
        tmp_path,
        tmp_path / (CHILD if invalid == "origin" else NAME),
        kind="child" if invalid == "kind" else "primary",
        rel=NAME,
    )
    index = tmp_path / "index"
    lines = index.read_text().splitlines()
    columns = lines[-1].split("\t")
    if invalid == "manifest":
        batch.write_bytes(batch.read_bytes() + b" ")
    elif invalid == "config":
        (tmp_path / ".agentkit/config.json").write_text(
            json.dumps({"transcriptArchive": {"dir": "~/direct", "index": "~/index"}})
        )
    elif invalid == "symlink":
        target = batch.rename(tmp_path / "alias")
        batch.symlink_to(target)
    elif invalid == "fifo":
        batch.unlink()
        os.mkfifo(batch)
    elif invalid == "frame":
        name, offset, _, _ = json.loads(batch.read_text())[1][-1]
        with (tmp_path / "packs" / name).open("r+b") as stream:
            stream.seek(offset)
            stream.write(b"!")
    elif invalid in ("digest", "format", "time", "size"):
        i, value = {
            "digest": (9, "f" * 64),
            "format": (8, "pack2"),
            "time": (7, "2026-12-1T00:00:00Z"),
            "size": (6, "3"),
        }[invalid]
        columns[i] = value
        index.write_text(lines[0] + "\n" + "\t".join(columns) + "\n")
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=NATIVE)


def test_multiple_objects_and_final_digest(tmp_path: Path) -> None:
    origin = tmp_path / NAME
    batch = packed(tmp_path, origin, data="\n" + " " * (16 << 20) + CLAUDE)
    view = agentkit.agent.read_session_view(path=origin, start_line=3)
    assert [event.text for event in view.events] == ["reply"]
    source, frames = json.loads(batch.read_text())
    name, offset, size, _ = frames[-1]
    path = tmp_path / "packs" / name
    payload = path.read_bytes()
    raw = gzip.decompress(payload[offset : offset + size])
    forged = gzip.compress(raw.replace(b"ask", b"ASK"))
    altered = payload[:offset] + forged
    new_name = sha256(altered).hexdigest() + ".gz"
    (tmp_path / "packs" / new_name).write_bytes(altered)
    frames[-1] = [new_name, offset, len(forged), len(altered)]
    manifest = (json.dumps([source, frames], separators=(",", ":")) + "\n").encode()
    new_batch = sha256(manifest).hexdigest() + ".batch"
    (tmp_path / "packs" / new_batch).write_bytes(manifest)
    index = tmp_path / "index"
    index.write_text(index.read_text().replace(batch.name, new_batch))
    with pytest.raises(agentkit.agent.SessionViewError, match="sha256"):
        agentkit.agent.read_session_view(path=origin, start_line=3)


def test_shared_pack_selects_only_requested_member(tmp_path: Path) -> None:
    origin = tmp_path / NAME
    batch = packed(tmp_path, origin)
    child = packed(
        tmp_path,
        tmp_path / CHILD,
        kind="child",
        rel=CHILD,
        data=CLAUDE.replace("ask", "child"),
    )
    file, offset, _, _ = json.loads(child.read_text())[1][0]
    with (tmp_path / "packs" / file).open("r+b") as stream:
        stream.seek(offset)
        stream.write(b"!")
    combined = b"".join(sorted([batch.read_bytes(), child.read_bytes()]))
    name = sha256(combined).hexdigest() + ".batch"
    (tmp_path / "packs" / name).write_bytes(combined)
    index = tmp_path / "index"
    index.write_text(
        index.read_text().replace(batch.name, name).replace(child.name, name)
    )
    assert agentkit.agent.read_session_view(thread_id=NATIVE).events[0].text == "ask"
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(path=tmp_path / CHILD)


def test_packed_tie_requires_origin(tmp_path: Path) -> None:
    first = tmp_path / "a" / NAME
    second = tmp_path / "b" / NAME
    packed(tmp_path, first)
    packed(tmp_path, second, data=CLAUDE.replace("ask", "second"))
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=NATIVE)
    assert agentkit.agent.read_session_view(path=second).events[0].text == "second"


def test_pack_uses_only_selected_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin = tmp_path / NAME
    batch = packed(tmp_path, origin)
    source, frames = json.loads(batch.read_text())
    name, offset, size, total = frames[0]
    other = b"unrelated"
    attachment = [
        source[0],
        source[1],
        str(tmp_path / "tools.bin"),
        "tools.bin",
        STAMP,
        1,
        len(other),
        sha256(other).hexdigest(),
        "attachment",
    ]
    record = (
        json.dumps([attachment, [[name, 0, offset, total]]], separators=(",", ":"))
        + "\n"
    ).encode()
    both = b"".join(sorted([batch.read_bytes(), record]))
    combined = sha256(both).hexdigest() + ".batch"
    (tmp_path / "packs" / combined).write_bytes(both)
    index = tmp_path / "index"
    line = index.read_text().replace(batch.name, combined)
    index.write_text(
        line
        + f"store:trial/sessions/{combined}\tclaude\t{NATIVE}\towner\tverified\ttools.bin\t{len(other)}\t{STAMP}\tpack1\t{attachment[7]}\n"
    )
    reads = []
    pread = os.pread

    def capture(fd: int, count: int, position: int) -> bytes:
        reads.append((count, position))
        return pread(fd, count, position)

    monkeypatch.setattr(os, "pread", capture)
    assert agentkit.agent.read_session_view(path=origin).events[0].text == "ask"
    assert reads == [(size, offset)]


def test_provider_filter_precedes_validation(tmp_path: Path) -> None:
    origin = tmp_path / ".claude" / NAME
    packed(tmp_path, origin)
    with (tmp_path / "index").open("a") as out:
        print(f"bad\tcodex\t{NATIVE}", file=out)
    assert agentkit.agent.read_session_view(path=origin).events[0].text == "ask"
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=NATIVE)


def indexed_file(home: Path, key: str, rel: str = "", data: str = CLAUDE) -> None:
    file = home / "direct" / key / rel
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(data)
    with (home / "index").open("a") as out:
        print(
            f"store:{key}\tclaude\t{NATIVE}\towner\tverified\t{rel}\t10\t{STAMP}",
            file=out,
        )


def test_single_file_child_does_not_hide_parent(tmp_path: Path) -> None:
    direct(tmp_path, 1, OLD)
    indexed_file(tmp_path, f"claude/{CHILD}")
    assert agentkit.agent.read_session_view(thread_id=NATIVE).events[0].text == "direct"


def test_antigravity_inner_session_owns_transcript(tmp_path: Path) -> None:
    other = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    origin = tmp_path / NATIVE / "brain" / other / "logs" / "transcript_full.jsonl"
    packed(tmp_path, origin, provider="antigravity", data=AGY)
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=NATIVE)


@pytest.mark.parametrize("kind", ["attachment", "child"])
def test_newer_sibling_cannot_rank_primary(tmp_path: Path, kind: str) -> None:
    old = packed(tmp_path, tmp_path / NAME, stamp=OLD)
    rel = CHILD if kind == "child" else "tools.bin"
    sibling = packed(tmp_path, tmp_path / rel, kind=kind, rel=rel)
    combined = b"".join(sorted([old.read_bytes(), sibling.read_bytes()]))
    name = sha256(combined).hexdigest() + ".batch"
    (tmp_path / "packs" / name).write_bytes(combined)
    index = tmp_path / "index"
    index.write_text(
        index.read_text().replace(old.name, name).replace(sibling.name, name)
    )
    packed(
        tmp_path,
        tmp_path / NAME,
        stamp="2026-11-30T12:00:00Z",
        version=2,
        data=CLAUDE.replace("ask", "latest"),
    )
    assert agentkit.agent.read_session_view(thread_id=NATIVE).events[0].text == "latest"


def test_try_other_direct_file_only_in_winning_version(tmp_path: Path) -> None:
    direct(tmp_path, 1, OLD)
    path = direct(tmp_path, 2)
    other = path.rename(path.with_suffix(".ndjson"))
    index = tmp_path / "index"
    second = index.read_text().splitlines()[1]
    with index.open("a") as out:
        print(second.replace(NAME, other.name), file=out)
    other.write_text(CLAUDE)
    assert agentkit.agent.read_session_view(thread_id=NATIVE).events[0].text == "ask"
    other.unlink()
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=NATIVE)


def test_relative_origin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    packed(tmp_path, tmp_path / NAME)
    monkeypatch.chdir(tmp_path)
    assert agentkit.agent.read_session_view(path=NAME).events[0].text == "ask"


def test_uppercase_manifest_uuid(tmp_path: Path) -> None:
    packed(tmp_path, tmp_path / NAME, uid=NATIVE.upper())
    assert agentkit.agent.read_session_view(thread_id=NATIVE).events[0].text == "ask"


def test_direct_packed_tie_is_ambiguous(tmp_path: Path) -> None:
    direct(tmp_path, 1)
    packed(tmp_path, tmp_path / NAME)
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=NATIVE)


def test_nested_child_uuid_uses_parent(tmp_path: Path) -> None:
    rel = CHILD.replace("subagents/", "subagents/team/")
    path = tmp_path / rel
    packed(tmp_path, path, rel=rel, kind="child")
    assert agentkit.agent.read_session_view(path=path).events[0].text == "ask"


@pytest.mark.parametrize(
    "provider,rel,data",
    [
        ("claude", f".claude/projects/x/{NAME}", CLAUDE),
        ("codex", f".codex/sessions/rollout-2026-12-01-{NAME}", CODEX),
        ("antigravity", f".gemini/brain/{NATIVE}/logs/transcript_full.jsonl", AGY),
    ],
)
def test_provider_root_under_child_directory(
    tmp_path: Path, provider: str, rel: str, data: str
) -> None:
    outer = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    origin = tmp_path / ".codex" / outer / "subagents" / "jobs" / rel
    packed(tmp_path, origin, provider=provider, data=data)
    assert agentkit.agent.read_session_view(thread_id=NATIVE).events[0].text == "ask"
    assert agentkit.agent.read_session_view(path=origin).events[0].text == "ask"


@pytest.mark.parametrize("file_key", [False, True])
@pytest.mark.parametrize(
    "prefix", ["subagents/claude", "subagents", f"{NATIVE}/subagents/old/claude"]
)
def test_direct_prefix_does_not_hide_latest(
    tmp_path: Path, file_key: bool, prefix: str
) -> None:
    origin = tmp_path / ".claude" / NAME
    packed(tmp_path, origin, stamp=OLD)
    key = f"{prefix}/2026-12-01/{NATIVE}"
    path = tmp_path / "direct" / key / NAME
    path.parent.mkdir(parents=True)
    path.write_text(CLAUDE.replace("ask", "latest"))
    rel = NAME
    if file_key:
        key, rel = f"{key}/{NAME}", ""
    with (tmp_path / "index").open("a") as out:
        print(
            f"store:{key}\tclaude\t{NATIVE}\towner\tverified\t{rel}\t{path.stat().st_size}\t{STAMP}",
            file=out,
        )
    assert agentkit.agent.read_session_view(thread_id=NATIVE).events[0].text == "latest"
    assert agentkit.agent.read_session_view(path=origin).events[0].text == "latest"
    path.unlink()
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=NATIVE)


@pytest.mark.parametrize(
    "key,rel",
    [
        (f"claude/{NATIVE}__v2/subagents/codex", "agent-1.jsonl"),
        ("claude/subagents/agent-1.jsonl", ""),
        ("subagents/agent-1.jsonl", ""),
    ],
)
def test_direct_child_key_does_not_replace_parent(
    tmp_path: Path, key: str, rel: str
) -> None:
    direct(tmp_path, 1, OLD)
    indexed_file(tmp_path, key, rel)
    assert agentkit.agent.read_session_view(thread_id=NATIVE).events[0].text == "direct"


def test_provider_name_inside_child_path(tmp_path: Path) -> None:
    rel = CHILD.replace("subagents/", "subagents/codex/")
    path = tmp_path / ".claude" / "projects" / "x" / rel
    packed(tmp_path, path, rel=rel, kind="child")
    assert agentkit.agent.read_session_view(path=path).events[0].text == "ask"


def test_outer_uuid_cannot_supply_missing_owner(tmp_path: Path) -> None:
    root = tmp_path / NATIVE / "subagents" / "jobs" / ".gemini"
    path = root / "brain" / "logs" / "transcript_full.jsonl"
    packed(tmp_path, path, provider="antigravity", data=AGY)
    with pytest.raises(agentkit.agent.SessionViewError):
        agentkit.agent.read_session_view(thread_id=NATIVE)


@pytest.mark.parametrize("stamp", [STAMP, OLD])
def test_packed_child_beside_single_file_parent(tmp_path: Path, stamp: str) -> None:
    path = tmp_path / ".claude" / CHILD
    packed(tmp_path, path, rel=CHILD, kind="child", stamp=stamp)
    indexed_file(tmp_path, NAME, data=CLAUDE.replace("ask", "parent"))
    assert agentkit.agent.read_session_view(path=path).events[0].text == "ask"
