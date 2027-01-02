from __future__ import annotations

import json
from pathlib import Path

import pytest
from archive_helpers import t3_fixture, t3_write
from fake_t3 import serve_t3
from fakes import write_config

from agentkit.agent import SessionViewError, read_session_view
from agentkit.agent._proc import ProcOutcome
from agentkit.agent._view_archive_config import ARCHIVE_DIR_ENV, ARCHIVE_INDEX_ENV

LOGICAL = "thread:logical:bound-1"
WORKER_PHYS = "logical-runner:bound-worker-1"
NAT_MAIN = "1111aaaa-1111-4111-8111-111111111111"
NAT_WORKER = "2222bbbb-2222-4222-8222-222222222222"


def _write_codex(path: Path, user: str, reply: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "type": "response_item",
            "timestamp": "2026-01-01T00:00:01Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": user}],
            },
        },
        {
            "type": "response_item",
            "timestamp": "2026-01-01T00:00:02Z",
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": reply}],
            },
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _setup_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(ARCHIVE_DIR_ENV, str(tmp_path / "archive"))
    monkeypatch.setenv(ARCHIVE_INDEX_ENV, str(tmp_path / "index.tsv"))
    write_config(
        tmp_path,
        {
            "transcriptArchive": {
                "dir": str(tmp_path / "archive"),
                "index": str(tmp_path / "index.tsv"),
                "packDir": str(tmp_path),
            }
        },
    )
    _write_codex(
        tmp_path / "archive" / "codex" / f"{NAT_MAIN}.jsonl",
        "MAIN PRIVATE",
        "MAIN REPLY",
    )
    _write_codex(
        tmp_path / "archive" / "codex" / f"{NAT_WORKER}.jsonl",
        "WORKER PRIVATE",
        "WORKER REPLY",
    )
    (tmp_path / "index.tsv").write_text(
        "\n".join(
            [
                f"store:codex\tcodex\t{NAT_MAIN}\towner\tverified\t{NAT_MAIN}.jsonl",
                f"store:codex\tcodex\t{NAT_WORKER}\towner\tverified\t{NAT_WORKER}.jsonl",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_filtered_live_multi_runner_view_does_not_fallback_to_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_archive(tmp_path, monkeypatch)
    t3_write(tmp_path, t3_fixture(LOGICAL))
    payload = {
        "thread": {"threadId": LOGICAL},
        "items": [],
        "sessionViewV1": {
            "empty": False,
            "runners": [
                {
                    "runnerId": "primary",
                    "name": "main",
                    "role": "primary",
                    "physicalThreadId": LOGICAL,
                    "status": "active",
                },
                {
                    "runnerId": "wrk-1",
                    "name": "worker-a",
                    "role": "worker",
                    "physicalThreadId": WORKER_PHYS,
                    "status": "active",
                },
            ],
        },
    }
    serve_t3(
        monkeypatch,
        lambda *a, **kw: ProcOutcome(
            0, json.dumps(payload).encode(), b"", False, False
        ),
    )
    view = read_session_view(thread_id=LOGICAL, view="messages")
    assert view.source == "t3"
    assert view.events == ()


def test_worker_runner_archive_fallback_via_runner_entry_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_archive(tmp_path, monkeypatch)

    def serve_worker_runner_entry(cmd: list[str], **kwargs: object) -> ProcOutcome:
        tid = cmd[-1]
        if tid == WORKER_PHYS:
            body = {
                "thread": {"threadId": WORKER_PHYS},
                "items": [],
                "sessionViewV1": {
                    "empty": True,
                    "runners": [
                        {
                            "runnerId": "wrk-1",
                            "name": "worker-a",
                            "role": "worker",
                            "physicalThreadId": WORKER_PHYS,
                            "status": "active",
                            "nativeSessions": [
                                {"provider": "codex", "sessionId": NAT_WORKER}
                            ],
                        }
                    ],
                },
            }
        else:
            body = {
                "thread": {"threadId": LOGICAL},
                "items": [],
                "sessionViewV1": {
                    "empty": True,
                    "nativeSessions": [{"provider": "codex", "sessionId": NAT_WORKER}],
                    "runners": [
                        {
                            "runnerId": "primary",
                            "name": "main",
                            "role": "primary",
                            "physicalThreadId": LOGICAL,
                            "status": "active",
                        },
                        {
                            "runnerId": "wrk-1",
                            "name": "worker-a",
                            "role": "worker",
                            "physicalThreadId": WORKER_PHYS,
                            "status": "active",
                            "nativeSessions": [
                                {"provider": "codex", "sessionId": NAT_WORKER}
                            ],
                        },
                    ],
                },
            }
        return ProcOutcome(0, json.dumps(body).encode(), b"", False, False)

    serve_t3(monkeypatch, serve_worker_runner_entry)

    with pytest.raises(SessionViewError):
        read_session_view(thread_id=LOGICAL, view="messages")

    worker_view = read_session_view(
        thread_id=LOGICAL, runner="worker-a", view="messages"
    )
    assert [e.text for e in worker_view.events] == ["WORKER PRIVATE", "WORKER REPLY"]


def test_worker_without_listed_sessions_cannot_inherit_primary_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_archive(tmp_path, monkeypatch)

    def serve_leaky_physical(cmd: list[str], **kwargs: object) -> ProcOutcome:
        tid = cmd[-1]
        if tid == WORKER_PHYS:
            body = {
                "thread": {"threadId": WORKER_PHYS},
                "items": [],
                "sessionViewV1": {
                    "empty": True,
                    "nativeSessions": [{"provider": "codex", "sessionId": NAT_MAIN}],
                },
            }
        else:
            body = {
                "thread": {"threadId": LOGICAL},
                "items": [],
                "sessionViewV1": {
                    "empty": True,
                    "runners": [
                        {
                            "runnerId": "primary",
                            "name": "main",
                            "role": "primary",
                            "physicalThreadId": LOGICAL,
                            "status": "active",
                            "nativeSessions": [
                                {"provider": "codex", "sessionId": NAT_MAIN}
                            ],
                        },
                        {
                            "runnerId": "wrk-1",
                            "name": "worker-a",
                            "role": "worker",
                            "physicalThreadId": WORKER_PHYS,
                            "status": "active",
                        },
                    ],
                },
            }
        return ProcOutcome(0, json.dumps(body).encode(), b"", False, False)

    serve_t3(monkeypatch, serve_leaky_physical)
    with pytest.raises(SessionViewError):
        read_session_view(thread_id=LOGICAL, runner="worker-a", view="messages")
