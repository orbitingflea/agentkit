from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from archive_helpers import T3_PREFIX, T3_THREAD, t3_fixture, t3_write

from agentkit.agent import SessionViewError
from agentkit.agent._view_archive_config import ArchiveConfig
from agentkit.agent._view_archive_t3 import read_t3_archive

Tables = dict[str, list[dict[str, Any]]]


def change(table: str, index: int = 0, **fields: Any) -> Callable[[Tables], None]:
    return lambda tables: tables[T3_PREFIX + table][index].update(fields)


@pytest.mark.parametrize(
    "damage",
    [
        lambda tables: tables[T3_PREFIX + "threads"].clear(),
        lambda tables: tables[T3_PREFIX + "messages"].append(
            tables[T3_PREFIX + "messages"][0]
        ),
        lambda tables: tables[T3_PREFIX + "turn_items"].reverse(),
        lambda tables: tables.update({"": [{"thread_id": T3_THREAD}]}),
        change("threads", thread_id="other"),
        change("messages", role="tool"),
        change("messages", payload_json='{"id":"other","text":"ok"}'),
        change("messages", payload_json='{"text":"a","text":"b"}'),
        change("provider_threads", driver=None),
        change(
            "provider_threads",
            payload_json='{"nativeThreadRef":{"driver":"claudeAgent","strength":"strong"}}',
        ),
        change("run_attempts", payload_json='{"nativeThreadId":7}'),
        change("turn_items", 0, payload_json='{"type":"user_message"}'),
        change("turn_items", 1, type="unknown"),
        lambda tables: tables["extension"][0].update(blob={"base64": "?"}),
        lambda tables: tables["extension"][0].update(n=[1]),
    ],
)
def test_rejects_a_damaged_row(
    tmp_path: Path, damage: Callable[[Tables], None]
) -> None:
    data = t3_fixture()
    damage(data["tables"])
    t3_write(tmp_path, data)
    cfg = ArchiveConfig(
        archive_dir=None, archive_index=tmp_path / "index.tsv", pack_dir=tmp_path
    )
    archive = read_t3_archive(cfg, T3_THREAD, view="activity", limit=None)
    assert archive is not None
    with pytest.raises(SessionViewError, match="t3thread1"):
        _ = archive.view
