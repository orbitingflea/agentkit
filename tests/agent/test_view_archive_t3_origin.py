from __future__ import annotations

import json
from pathlib import Path

import pytest
from archive_helpers import (
    T3_PREFIX,
    T3_STAMP,
    T3_THREAD,
    setup_t3_archive,
    t3_fixture,
    t3_write,
)

import agentkit.agent
from agentkit.agent._cli import main


@pytest.fixture(autouse=True)
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    setup_t3_archive(tmp_path, monkeypatch)


HEADER = (
    '{"source": "archive", "provider": "t3", "native": false, '
    '"thread_id": "thread:delegated-task:sample", "gaps": ["native", "attachments"]}'
)
PURGE = {
    "effect_type": "thread-content.purge",
    "status": "succeeded",
    "created_at": "2026-01-01T00:00:01.000Z",
    "completed_at": "2026-01-01T00:00:01.017Z",
    "task": "thread:project:prior",
    "before_archive": True,
}


@pytest.mark.parametrize("kind", ["legacy", "backup", "purged"])
@pytest.mark.parametrize("empty", [False, True])
def test_backup_origin(
    tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes], kind: str, empty: bool
) -> None:
    data = t3_fixture()
    if empty:
        for table in ("messages", "turn_items"):
            data["tables"][T3_PREFIX + table] = []
    if kind != "legacy":
        source = {"name": "early.sqlite.zst", "sha256": "a" * 64}
        counts = {k: len(rows) for k, rows in data["tables"].items()}
        checked: list[dict[str, object]] = [{**source, "counts": counts}]
        if kind == "purged":
            checked.extend(
                {
                    "name": f"{key}.sqlite.zst",
                    "sha256": key * 64,
                    "counts": dict.fromkeys(counts, 0),
                    "purge": PURGE,
                }
                for key in ("b", "c")
            )
        data["metadata"].update(
            source_backup={**source, "completed_at": T3_STAMP}, checked_backups=checked
        )
    raw = t3_write(tmp_path, data)
    args = ["view", T3_THREAD, "--source", "t3"]

    def output(*flags: str) -> bytes:
        assert main([*args, *flags]) == 0
        return capsysbinary.readouterr().out

    assert output("--raw") == raw
    view = agentkit.agent.read_session_view(thread_id=T3_THREAD)
    expected = json.dumps(view.to_dict(), ensure_ascii=False, indent=2) + "\n"
    assert output("--json") == expected.encode()
    assert json.loads(expected)["thread"].items() >= data["metadata"].items()
    body = (
        ""
        if empty
        else "User: 问\n?\nTool: command_execution(command=pwd)\nAssistant: ok\n"
    )
    text = output()
    if kind == "legacy":
        assert text == (HEADER + "\n" + body).encode()
        return
    prefix = text.decode().removesuffix(body).removesuffix("\n")
    lines = prefix.splitlines()
    assert lines[:2] == [HEADER, '{"source_backup": "early.sqlite.zst"}']
    assert [json.loads(line) for line in lines[2:]] == (
        [{"purge": [PURGE]}] if kind == "purged" else []
    )
    assert text == (prefix + "\n" + body).encode()
    assert output("--max-chars", str(len(prefix))) == (prefix + "\n").encode()
    assert main([*args, "--max-chars", str(len(prefix) - 1)]) == 1
