from __future__ import annotations

import gzip
import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from fake_t3 import serve_t3
from fakes import jsonl as _jsonl
from fakes import write_config

from agentkit._source_hash import format_file_source_locator, header_hash8_bytes
from agentkit.agent._proc import ProcOutcome
from agentkit.agent._view_archive_pack import Version

T3_THREAD = "thread:delegated-task:sample"
T3_NATIVE = "bbbb1111-1111-4111-8111-111111111111"
T3_CHILD = "child-42"
T3_STAMP = "2026-01-01T00:00:00Z"
T3_PREFIX = "orchestration_v2_projection_"

PACK_NATIVE = "aaaa1111-1111-4111-8111-111111111111"
PACK_WORKER = "thread:delegated-task:sample"
PACK_CLAUDE = (
    '{"type":"user","message":{"role":"user","content":"ask"}}\n'
    '{"type":"assistant","message":{"role":"assistant","content":"reply"}}\n'
)
PACK_AGY = (
    '{"type":"USER_INPUT","step_index":0,"content":"ask"}\n'
    '{"type":"PLANNER_RESPONSE","step_index":1,"content":"reply"}\n'
)
PACK_CODEX = (
    '{"type":"response_item","payload":{"type":"message","role":"user","content":"ask"}}\n'
    '{"type":"response_item","payload":{"type":"message","role":"assistant","content":"reply"}}\n'
)
PACK_STAMP = "2026-12-01T00:00:00Z"
PACK_OLD = "2026-11-30T00:00:00Z"
PACK_NAME = f"{PACK_NATIVE}.jsonl"
PACK_CHILD = f"{PACK_NATIVE}/subagents/agent-aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa.jsonl"

ATTACH_REL = f"{PACK_NATIVE}/tool-results/结果.jsonl"
ATTACH_RAW = b"\x00\xff\r\n\x80"
ATTACH_DB = f"conversations/{PACK_NATIVE}.db"

TREE_PENDING = "[Voice message: transcription pending]"
TREE_FAILED = "[Voice message: transcription failed]"
TREE_TABLE = "fork_tree_chat_nodes"


def t3_encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def t3_public_view(
    monkeypatch: pytest.MonkeyPatch,
    thread_id: str,
    metadata: dict[str, Any],
    *,
    error: str | None = None,
    response_id: str | None = None,
) -> None:
    def show(cmd: list[str], **kwargs: Any) -> ProcOutcome:
        if cmd[-1] != thread_id:
            return ProcOutcome(1, b"", b"unavailable", False, False)
        response = {
            "thread": {"threadId": response_id or thread_id},
            "items": [],
            "error": error,
            "sessionViewV1": metadata,
        }
        return ProcOutcome(0, t3_encode(response).encode(), b"", False, False)

    serve_t3(monkeypatch, show)


def t3_fixture(uid: str = T3_THREAD, version: int = 1) -> dict[str, Any]:
    def row(**kwargs: Any) -> dict[str, Any]:
        return {"thread_id": uid, **kwargs}

    def message(key: str, role: str, text: str) -> dict[str, Any]:
        return row(
            role=role,
            message_id=key,
            created_at=T3_STAMP,
            payload_json=t3_encode(
                {"id": key, "threadId": uid, "role": role, "text": text}
            ),
        )

    def turn(ordinal: int, kind: str, **kwargs: Any) -> dict[str, Any]:
        return row(
            ordinal=ordinal,
            turn_item_id=str(ordinal),
            type=kind,
            payload_json=t3_encode({"type": kind, "threadId": uid, **kwargs}),
        )

    ref = {"driver": "claudeAgent", "nativeId": T3_NATIVE, "strength": "strong"}
    child = {**ref, "nativeId": T3_CHILD}
    return {
        "format": "t3thread1",
        "thread_id": uid,
        "version": version,
        "metadata": {
            "aliases": [
                ["claudeAgent", T3_NATIVE],
                ["claudeAgent", T3_CHILD],
                ["codex", "attempt"],
            ],
            "gaps": ["native", "attachments"],
            "snapshot": T3_STAMP,
        },
        "tables": {
            T3_PREFIX + "threads": [row(payload_json=t3_encode({"id": uid}))],
            T3_PREFIX
            + "messages": [
                message("a", "assistant", "ok"),
                message("b", "user", "问\n?"),
            ],
            T3_PREFIX
            + "turn_items": [
                turn(1, "user_message", messageId="b", text="", textOmitted=True),
                turn(2, "command_execution", input="pwd", output="/tmp", exitCode=0),
                turn(3, "assistant_message", messageId="a", text="ok"),
            ],
            T3_PREFIX
            + "provider_threads": [
                row(
                    provider_thread_id="pt",
                    driver="claudeAgent",
                    payload_json=t3_encode({"nativeThreadRef": ref}),
                ),
                row(provider_thread_id="p2", driver="codex", payload_json="{}"),
            ],
            T3_PREFIX
            + "run_attempts": [
                row(
                    provider_thread_id="p2",
                    payload_json=t3_encode({"nativeThreadId": "attempt"}),
                )
            ],
            T3_PREFIX
            + "subagents": [
                {
                    "thread_id": "parent",
                    "child_thread_id": uid,
                    "payload_json": t3_encode(
                        {
                            "driver": "claudeAgent",
                            "nativeTaskRef": child,
                            "childThreadId": uid,
                        }
                    ),
                }
            ],
            "extension": [
                row(blob={"base64": "AP8="}, n=None, real=0.125, integer=2**62)
            ],
        },
    }


def t3_write(
    home: Path,
    data: dict[str, Any],
    *,
    raw: bytes | None = None,
    uid: str | None = None,
) -> bytes:
    uid = uid or data["thread_id"]
    metadata = data["metadata"]
    raw = raw if raw is not None else (t3_encode(data) + "\n").encode()
    compressed = gzip.compress(raw, mtime=0)
    name = sha256(compressed).hexdigest() + ".gz"
    (home / name).write_bytes(compressed)
    digest = sha256(raw).hexdigest()
    rel = sha256(uid.encode()).hexdigest() + ".json"
    source = [
        "t3",
        uid,
        "",
        rel,
        T3_STAMP,
        data["version"],
        len(raw),
        digest,
        "t3thread1",
    ]
    manifest = (
        t3_encode([source, [[name, 0, len(compressed), len(compressed)]], metadata])
        + "\n"
    ).encode()
    batch = sha256(manifest).hexdigest() + ".batch"
    (home / batch).write_bytes(manifest)
    with (home / "index.tsv").open("a") as out:
        for key in dict.fromkeys([uid, *(a[1] for a in metadata["aliases"])]):
            print(
                f"store:sessions/{batch}\tt3\t{t3_encode(key)[1:-1]}\towner\tverified\t{rel}\t{len(raw)}\t{T3_STAMP}\tt3thread1\t{digest}",
                file=out,
            )
    return raw


def setup_t3_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("T3CODE_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    write_config(
        tmp_path, {"transcriptArchive": {"index": "~/index.tsv", "packDir": "~"}}
    )


def setup_pack_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("T3CODE_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    (tmp_path / "packs").mkdir()
    write_config(
        tmp_path,
        {
            "transcriptArchive": {
                "dir": "~/direct",
                "index": "~/index",
                "packDir": "~/packs",
            }
        },
    )


def pack_direct(home: Path, version: int, stamp: str = PACK_STAMP) -> Path:
    key = f"claude/2026-12-01/{PACK_NATIVE}__v{version}"
    path = home / "direct" / key / PACK_NAME
    path.parent.mkdir(parents=True)
    path.write_text(PACK_CLAUDE.replace("ask", "direct"))
    with (home / "index").open("a") as out:
        print(
            f"store:{key}\tclaude\t{PACK_NATIVE}\towner\tverified\t{PACK_NAME}\t{path.stat().st_size}\t{stamp}",
            file=out,
        )
    return path


def pack_packed(
    home: Path,
    origin: Path,
    *,
    version: int = 1,
    stamp: str = PACK_STAMP,
    provider: str = "claude",
    data: str = PACK_CLAUDE,
    kind: str = "primary",
    rel: str | None = None,
    uid: str = PACK_NATIVE,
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


def pack_companion(
    home: Path, rel: str = ATTACH_REL, data: bytes = ATTACH_RAW, **fields: Any
) -> bytes:
    source = Version(
        "claude",
        PACK_NATIVE,
        str(home / rel),
        rel,
        PACK_OLD,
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


def pack_combine(home: Path, batch: Path, *records: bytes | Path) -> None:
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


def agy_jsonl(prompt: str, reply: str) -> bytes:
    return _jsonl(
        [
            {"step_index": 0, "type": "USER_INPUT", "content": prompt},
            {"step_index": 1, "type": "PLANNER_RESPONSE", "content": reply},
        ]
    )


def claude_jsonl(prompt: str, reply: str) -> bytes:
    return _jsonl(
        [
            {"type": "user", "message": {"role": "user", "content": prompt}},
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": reply}],
                },
            },
        ]
    )


def codex_jsonl(prompt: str, reply: str) -> bytes:
    return _jsonl(
        [
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": prompt}],
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": reply}],
                },
            },
        ]
    )


def tree_row(
    card_id: str,
    seq: int,
    *,
    role: str = "user",
    text: str = "",
    quote: str | None = None,
    voice: dict[str, Any] | None = None,
    voice_attachment: dict[str, Any] | None = None,
    parents: list[str] | None = None,
    consolidated_by: str | None = None,
    consolidated_from: list[str] | None = None,
    thread_id: str = T3_THREAD,
) -> dict[str, Any]:
    return {
        "id": card_id,
        "thread_id": thread_id,
        "role": role,
        "text": text,
        "quote": quote,
        "parents_json": json.dumps(parents or []),
        "seq": seq,
        "consolidated_by_id": consolidated_by,
        "consolidated_from_json": (
            json.dumps(consolidated_from) if consolidated_from is not None else None
        ),
        "voice_json": (
            json.dumps(voice, ensure_ascii=False) if voice is not None else None
        ),
        "voice_attachment_json": (
            json.dumps(voice_attachment, ensure_ascii=False)
            if voice_attachment is not None
            else None
        ),
    }


def file_locator(raw: str, line: int, *, session_id: str | None) -> str:
    data = raw.encode("utf-8")
    return format_file_source_locator(
        header_hash8_bytes(data),
        line,
        line,
        raw.splitlines()[line - 1],
        session_id=session_id,
    )
