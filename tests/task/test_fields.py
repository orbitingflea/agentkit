from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from agentkit.task import (
    MAX_ASK_CHARS,
    MAX_BODY_CHARS,
    MAX_OVERVIEW_CHARS,
    MAX_STATUS_CHARS,
    MAX_TITLE_CHARS,
    TaskEvent,
    TaskStore,
    TaskWatcher,
    ValidationError,
)


def test_field_length_limits_accept_exact_tolerance_and_leave_labels_uncapped(
    tmp_path: Path,
) -> None:
    assert (
        MAX_TITLE_CHARS,
        MAX_OVERVIEW_CHARS,
        MAX_STATUS_CHARS,
        MAX_ASK_CHARS,
        MAX_BODY_CHARS,
    ) == (60, 400, 150, 150, 5_000)
    store = TaskStore(tmp_path)
    task = store.create(
        overview="  " + ("概" * 480) + "  ",
        title="  " + ("中" * 72) + "  ",
        state="blocked",
        status="s" * 180,
        ask="a" * 180,
        body="文" * 6_000,
        projects=["p" * 230],
        thread_key="k" * 230,
    )
    assert len(task.title) == 72
    assert len(task.overview or "") == 480
    assert store.get(task.id) == task


@pytest.mark.parametrize(
    ("field", "hard_limit", "message"),
    [
        (
            "title",
            72,
            (
                "title exceeds 60 characters (got 73). Raise the abstraction level "
                "instead of compressing wording: drop details, steps, dates, paths, "
                "numbers, and codenames so it only names the core topic (or split "
                "the task)."
            ),
        ),
        (
            "overview",
            480,
            (
                "overview exceeds 400 characters (got 481). Raise the abstraction "
                "level instead of compressing wording: drop technical details, "
                "branches, numbers, and codenames, move them to body, and keep only "
                "a qualitative summary."
            ),
        ),
        (
            "status",
            180,
            (
                "status exceeds 150 characters (got 181). Keep wording natural and "
                "move extra detail to body."
            ),
        ),
        (
            "ask",
            180,
            (
                "ask exceeds 150 characters (got 181). Keep wording natural and move "
                "extra detail to body."
            ),
        ),
        (
            "body",
            6_000,
            "body exceeds maximum length of 5000 characters (got 6001)",
        ),
    ],
)
def test_field_length_limits_reject_writes_reporting_base_limit(
    tmp_path: Path, field: str, hard_limit: int, message: str
) -> None:
    events: list[TaskEvent] = []
    missing_root = tmp_path / "missing"
    oversized = "x" * (hard_limit + 1)
    pattern = re.escape(message)

    missing_store = TaskStore(missing_root, on_event=events.append)
    create_kwargs: dict[str, Any] = {
        "title": "ok",
        "overview": "Overview.",
        "state": "blocked" if field == "ask" else "in_progress",
        field: oversized,
    }
    with pytest.raises(ValidationError, match=pattern) as exc_info:
        missing_store.create(**create_kwargs)
    assert str(hard_limit) not in str(exc_info.value)
    assert not missing_root.exists()
    assert events == []

    store = TaskStore(tmp_path / "store", on_event=events.append)
    created = store.create(overview="Overview.", title="ok")
    events.clear()
    before = (tmp_path / "store" / "t-1.md").read_text(encoding="utf-8")

    update_kwargs: dict[str, Any] = {field: oversized}
    if field == "ask":
        update_kwargs["state"] = "blocked"
    with pytest.raises(ValidationError, match=pattern) as exc_info:
        store.update(created.id, **update_kwargs)
    assert str(hard_limit) not in str(exc_info.value)
    assert (tmp_path / "store" / "t-1.md").read_text(encoding="utf-8") == before
    assert events == []
    assert [
        p.name
        for p in (tmp_path / "store").iterdir()
        if p.name.startswith(".agentkit-task-tmp-")
    ] == []


def test_non_blocked_oversized_ask_reports_state_invariant(tmp_path: Path) -> None:
    store = TaskStore(tmp_path)
    with pytest.raises(ValidationError, match="must not carry an ask"):
        store.create(overview="Overview.", title="ok", state="todo", ask="x" * 181)
    task = store.create(overview="Overview.", title="ok")
    with pytest.raises(ValidationError, match="must not carry an ask"):
        store.update(task.id, state="in_progress", ask="x" * 181)


def test_legacy_oversized_task_remains_readable_updatable_and_deletable(
    tmp_path: Path,
) -> None:
    (tmp_path / "t-1.md").write_text(
        "---\n"
        "id: t-1\n"
        f"title: {'t' * 220}\n"
        "state: blocked\n"
        f"status: {'s' * 220}\n"
        f"ask: {'a' * 220}\n"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00Z\n"
        "---\n"
        f"{'b' * 7_000}",
        encoding="utf-8",
    )
    errors: list[tuple[Path, Exception]] = []
    watcher = TaskWatcher(tmp_path, on_error=lambda p, e: errors.append((p, e)))
    assert watcher.poll() == []
    assert errors == []

    store = TaskStore(tmp_path)
    assert [t.id for t in store.list()] == ["t-1"]
    assert len(store.get("t-1").body) == 7_000

    # Updating an unrelated field leaves untouched legacy fields intact.
    still_blocked = store.update("t-1", status="short status")
    assert still_blocked.status == "short status"
    assert still_blocked.ask == "a" * 220
    assert len(still_blocked.body) == 7_000

    # Leaving blocked auto-clears a legacy oversized ask.
    unblocked = store.update("t-1", state="in_progress")
    assert unblocked.ask is None

    # Writing a new oversized value still fails; trimming succeeds.
    with pytest.raises(
        ValidationError, match=r"title exceeds 60 characters \(got 73\)"
    ):
        store.update("t-1", title="n" * 73)
    trimmed = store.update("t-1", title="short", body="trimmed", state="done")
    assert trimmed.title == "short"
    assert trimmed.body == "trimmed"

    deleted = store.delete("t-1")
    assert deleted is not None and deleted.id == "t-1"
    assert not (tmp_path / "t-1.md").exists()


@pytest.mark.parametrize("bad", [None, "", "   ", "a\nb"])
def test_create_requires_inline_overview(tmp_path: Path, bad: Any) -> None:
    store = TaskStore(tmp_path)
    with pytest.raises(ValidationError, match="overview"):
        store.create(title="ok", overview=bad)
    assert not any(tmp_path.iterdir())


def test_update_overview_replaces_but_cannot_clear(tmp_path: Path) -> None:
    store = TaskStore(tmp_path)
    task = store.create(title="ok", overview="  First summary.  ")
    assert task.overview == "First summary."
    assert store.update(task.id, status="going").overview == "First summary."
    assert store.update(task.id, overview="Second.").overview == "Second."
    before = (tmp_path / "t-1.md").read_text(encoding="utf-8")
    bad_values: list[Any] = [None, " ", "a\rb"]
    for bad in bad_values:
        with pytest.raises(ValidationError, match="overview"):
            store.update(task.id, overview=bad)
    assert (tmp_path / "t-1.md").read_text(encoding="utf-8") == before


def test_legacy_task_without_overview_stays_compatible(tmp_path: Path) -> None:
    (tmp_path / "t-1.md").write_text(
        "---\n"
        "id: t-1\n"
        f"title: {'t' * 100}\n"
        "state: todo\n"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00Z\n"
        "---\n",
        encoding="utf-8",
    )
    store = TaskStore(tmp_path)
    assert store.get("t-1").overview is None
    updated = store.update("t-1", state="in_progress")
    assert updated.overview is None
    assert updated.title == "t" * 100
    assert "overview:" not in (tmp_path / "t-1.md").read_text(encoding="utf-8")
    added = store.update("t-1", overview="Now summarized.")
    assert store.get("t-1") == added
    assert added.overview == "Now summarized."
