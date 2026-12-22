from __future__ import annotations

import json
import tracemalloc
from collections.abc import Callable, Iterator
from typing import Any

import pytest
import test_view_archive_t3 as t3

from agentkit.agent import SessionViewError, check_t3_thread, unique_json_object

Tables = dict[str, list[dict[str, Any]]]


def change(table: str, index: int = 0, **fields: Any) -> Callable[[Tables], None]:
    return lambda tables: tables[t3.PREFIX + table][index].update(fields)


def test_returns_the_sessions_that_the_rows_prove() -> None:
    data = t3.fixture()
    known = check_t3_thread(t3.THREAD, data["tables"])
    assert known == set(map(tuple, data["metadata"]["aliases"]))


@pytest.mark.parametrize(
    "damage",
    [
        lambda tables: tables[t3.PREFIX + "threads"].clear(),
        lambda tables: tables[t3.PREFIX + "messages"].append(
            tables[t3.PREFIX + "messages"][0]
        ),
        lambda tables: tables[t3.PREFIX + "turn_items"].reverse(),
        lambda tables: tables.update({"": [{"thread_id": t3.THREAD}]}),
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
def test_rejects_a_damaged_row(damage: Callable[[Tables], None]) -> None:
    tables = t3.fixture()["tables"]
    damage(tables)
    with pytest.raises(SessionViewError, match="t3thread1"):
        check_t3_thread(t3.THREAD, tables)


def test_reads_the_rows_one_at_a_time() -> None:
    size, count = 1 << 20, 48
    tables: dict[str, Any] = t3.fixture()["tables"]

    def rows() -> Iterator[dict[str, Any]]:
        for number in range(count):
            text = chr(97 + number % 26) * size
            yield {"thread_id": t3.THREAD, "number": number, "text": text}

    tracemalloc.start()
    try:
        check_t3_thread(t3.THREAD, {**tables, "extension": rows()})
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 8 * size


def test_unique_json_object() -> None:
    def load(text: str) -> Any:
        return json.loads(text, object_pairs_hook=unique_json_object)

    assert load('{"a":{"b":1},"c":2}') == {"a": {"b": 1}, "c": 2}
    with pytest.raises(ValueError, match="repeated"):
        load('{"a":{"b":1,"b":2}}')
