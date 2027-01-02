"""Regression tests for Core invariants I1, I2, I9, and list_thread_rows."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from support.chat import PartialAdapter as _PartialAdapter
from support.chat import RecordingAdapter

from agentkit.chat import Channel, Core, OutboundLeakError, PartialDelivery
from agentkit.chat._types import ListedThread

_CANARY_TOKEN = "ghp_" + "k9mPqR2vWx7nZb4cDf8hJk3sTy6uLp5qMn0r"
_CANARY_ENV = "HOME=/home/ubuntu\nPATH=/usr/bin:/bin\nUSER=ubuntu\nSHELL=/bin/bash"


def test_i1_all_public_core_methods_reject_after_close_with_zero_adapter_calls(
    tmp_path: Path,
) -> None:
    adapter = RecordingAdapter(channels=(Channel("p1", "Main"),))
    core = Core(data_dir=tmp_path, adapter=adapter)
    thread, _, _, _ = core.receive("p1", "k1", "hi")
    msg_id = core.post("p1", "k1", "agent msg")
    core.close()

    before = (
        len(adapter.messages),
        len(adapter.edits),
        len(adapter.deletes),
        len(adapter.notices),
        len(adapter.opened),
        len(adapter.busy),
        len(adapter.statuses),
        len(adapter.changes),
        len(adapter.title_changes),
    )

    calls: list[Callable[[], Any]] = [
        lambda: core.ensure_thread("p1", "k2", title="New"),
        lambda: core.receive("p1", "k1", "late"),
        lambda: core.on_close("p1", "k1"),
        lambda: core.on_rename("p1", "k1", "k1-new", "Renamed"),
        lambda: core.open_thread("p1", "Opened", "body"),
        lambda: core.post("p1", "k1", "late"),
        lambda: core.post_by_id("p1", thread.id, "late"),
        lambda: core.edit("p1", "k1", msg_id, "late"),
        lambda: core.edit_by_id("p1", thread.id, msg_id, "late"),
        lambda: core.edit_last_by_id("p1", thread.id, "late"),
        lambda: core.delete("p1", "k1", msg_id),
        lambda: core.delete_by_id("p1", thread.id, msg_id),
        lambda: core.update_thread("p1", "k1", status="done"),
        lambda: core.update_thread_by_id("p1", thread.id, status="done"),
        lambda: core.notify_by_id("p1", thread.id, "late"),
        lambda: core.set_busy_by_id("p1", thread.id, True),
        lambda: core.sync_display_statuses({thread.id: "blocked"}),
        lambda: core.set_title(thread.id, "Late"),
        lambda: core.adopt_title("p1", "k1", "Adopted"),
        lambda: core.record_title_shown("p1", "k1", "Shown"),
        lambda: core.unrecord_title_shown("p1", "k1", "Shown"),
        lambda: core.confirm_title_shown("p1", "k1", "Shown"),
        lambda: core.thread_lock(thread.id),
        lambda: core.find_thread_by_key("p1", "k1"),
        lambda: core.find_thread_by_id(thread.id),
        lambda: core.is_project_allowed("p1"),
        lambda: core.list_threads("p1"),
        lambda: core.list_channels(),
        lambda: core.list_all_threads(),
        lambda: core.list_thread_rows(),
        lambda: core.resolve_thread("k1"),
        lambda: core.read_thread("k1"),
        lambda: core.list_messages("p1", "k1"),
        lambda: core.list_message_records("p1", "k1"),
        lambda: core.has_live_ext_id("p1", thread.id, "1"),
        lambda: core.has_ext_id("p1", thread.id, "1"),
        lambda: core.thread_log("p1", thread.id),
        lambda: core.thread_snapshot("p1", thread.id),
        lambda: core.scan_threads(),
        lambda: core.scan_title_states(),
        lambda: core.log_signature("p1", thread.id),
        lambda: core.log_signatures([("p1", thread.id)]),
        lambda: core.other_open_threads("p1", thread.id),
        lambda: core.read("p1", "k1"),
    ]
    for call in calls:
        with pytest.raises(RuntimeError, match="Core is closed"):
            call()

    after = (
        len(adapter.messages),
        len(adapter.edits),
        len(adapter.deletes),
        len(adapter.notices),
        len(adapter.opened),
        len(adapter.busy),
        len(adapter.statuses),
        len(adapter.changes),
        len(adapter.title_changes),
    )
    assert after == before


@pytest.mark.parametrize("op", ["open_thread", "on_close", "on_rename"])
def test_i1_slow_on_change_holds_core_close_and_allows_reentrant_reads(
    tmp_path: Path, op: str
) -> None:
    in_hook = threading.Event()
    release_hook = threading.Event()
    hook_finished = threading.Event()
    reentrant_ok: list[bool] = []
    core_ref: list[Core] = []
    armed = {"active": False}

    def on_change(project: str, _key: str) -> None:
        if not armed["active"]:
            return
        in_hook.set()
        assert release_hook.wait(timeout=3.0)
        # Re-entrant read on the same thread must still succeed while close() waits.
        assert core_ref[0].list_threads(project)
        reentrant_ok.append(True)
        hook_finished.set()

    adapter = RecordingAdapter(on_change_hook=on_change)
    core = Core(data_dir=tmp_path, adapter=adapter)
    core_ref.append(core)
    core.receive("p1", "k1", "seed")
    armed["active"] = True

    actions: dict[str, Callable[[], Any]] = {
        "open_thread": lambda: core.open_thread("p1", "New", "hello"),
        "on_close": lambda: core.on_close("p1", "k1"),
        "on_rename": lambda: core.on_rename("p1", "k1", "k2", "Renamed"),
    }
    worker = threading.Thread(target=actions[op])
    worker.start()
    assert in_hook.wait(timeout=3.0)

    close_done = threading.Event()
    closer = threading.Thread(target=lambda: (core.close(), close_done.set()))
    closer.start()
    assert not close_done.wait(timeout=0.08)

    release_hook.set()
    closer.join(timeout=3.0)
    worker.join(timeout=3.0)
    assert close_done.is_set()
    assert hook_finished.is_set()
    assert reentrant_ok == [True]


def test_i2_core_records_partial_delivery_and_forwards_has_files(
    tmp_path: Path,
) -> None:
    adapter = _PartialAdapter()
    attachment = tmp_path / "doc.txt"
    attachment.write_text("payload", encoding="utf-8")
    root_err = OSError("chunk failed")

    with Core(data_dir=tmp_path / "data", adapter=adapter) as core:
        thread, _, _, _ = core.receive("p1", "k1", "hi", ext_id="u1")
        adapter.changes.clear()

        # Partial send with empty ext_id logs nothing and fires no on_change.
        adapter.send_plan.append(PartialDelivery("", root_err))
        with pytest.raises(PartialDelivery) as empty_send:
            core.post("p1", "k1", "unposted")
        assert empty_send.value.cause is root_err
        assert len(core.list_message_records("p1", "k1")) == 1
        assert adapter.changes == []

        # Partial send with non-empty ext_id persists exact visible ext_id.
        adapter.send_plan.append(PartialDelivery("100", root_err))
        with pytest.raises(PartialDelivery) as partial_send:
            core.post("p1", "k1", "chunked")
        assert partial_send.value.ext_id == "100"
        recs = core.list_message_records("p1", "k1")
        assert len(recs) == 2 and recs[1][0].text == "chunked" and recs[1][1] == "100"
        assert adapter.changes == [("p1", "k1")]
        partial_msg_id = recs[1][0].id

        # File edit forwards has_files=True; partial edit updates surviving ext_id.
        adapter.send_plan.append("200,201,202")
        multi_id = core.post("p1", "k1", "orig", files=[str(attachment)])
        adapter.changes.clear()
        adapter.edit_plan.append(PartialDelivery("200,202", root_err))
        with pytest.raises(PartialDelivery):
            core.edit("p1", "k1", multi_id, "shorter")
        assert adapter.edit_calls[-1] == ("200,201,202", "shorter", True)
        recs_map = {
            m.id: (m.text, ext) for m, ext in core.list_message_records("p1", "k1")
        }
        assert recs_map[multi_id] == ("orig", "200,202")
        assert adapter.changes == [("p1", "k1")]

        # Retry edit now receives surviving ext_id "200,202".
        adapter.edit_plan.append("202")
        core.edit("p1", "k1", multi_id, "shorter")
        assert adapter.edit_calls[-1] == ("200,202", "shorter", True)
        recs_map = {
            m.id: (m.text, ext) for m, ext in core.list_message_records("p1", "k1")
        }
        assert recs_map[multi_id] == ("shorter", "202")

        # Partial edit with empty ext_id tombstones the message.
        adapter.edit_plan.append(PartialDelivery("", root_err))
        with pytest.raises(PartialDelivery):
            core.edit("p1", "k1", partial_msg_id, "gone")
        assert adapter.edit_calls[-1] == ("100", "gone", False)
        assert partial_msg_id not in {m.id for m in core.list_messages("p1", "k1")}

        # Partial edit_last_by_id updates surviving ext_id on the latest agent message.
        adapter.send_plan.append("250,251")
        last_id = core.post("p1", "k1", "latest")
        adapter.changes.clear()
        adapter.edit_plan.append(PartialDelivery("251", root_err))
        with pytest.raises(PartialDelivery):
            core.edit_last_by_id("p1", thread.id, "latest-shorter")
        assert adapter.edit_calls[-1] == ("250,251", "latest-shorter", False)
        recs_map = {
            m.id: (m.text, ext) for m, ext in core.list_message_records("p1", "k1")
        }
        assert recs_map[last_id] == ("latest", "251")
        assert adapter.changes == [("p1", "k1")]

        # Partial delete updates surviving ext_id; retry deletes only remaining IDs.
        adapter.send_plan.append("300,301,302")
        del_id = core.post("p1", "k1", "delete me")
        adapter.changes.clear()
        adapter.delete_plan.append(PartialDelivery("301,302", root_err))
        with pytest.raises(PartialDelivery):
            core.delete("p1", "k1", del_id)
        assert adapter.delete_calls[-1] == "300,301,302"
        recs_map = {
            m.id: (m.text, ext) for m, ext in core.list_message_records("p1", "k1")
        }
        assert recs_map[del_id] == ("delete me", "301,302")
        assert adapter.changes == [("p1", "k1")]

        adapter.delete_plan.append(PartialDelivery("", root_err))
        with pytest.raises(PartialDelivery):
            core.delete("p1", "k1", del_id)
        assert adapter.delete_calls[-1] == "301,302"
        assert del_id not in {m.id for m in core.list_messages("p1", "k1")}


@pytest.mark.parametrize("canary", [_CANARY_TOKEN, _CANARY_ENV])
def test_i9_core_ensure_thread_and_outbound_entries_block_leaks(
    tmp_path: Path, canary: str
) -> None:
    adapter = RecordingAdapter()
    with Core(data_dir=tmp_path, adapter=adapter) as core:
        # Inbound receive (update_title=False) still allows human text and title.
        thread, _, _, _ = core.receive("p1", "inbound", f"user {canary}", title=canary)
        assert thread.title == canary

        clean, _ = core.ensure_thread("p1", "k1", title="Safe")
        m_agent = core.post("p1", "k1", "ok")
        adapter.changes.clear()
        adapter.title_changes.clear()

        for call in (
            lambda: core.ensure_thread("p1", "k-new", title=canary, update_title=True),
            lambda: core.ensure_thread("p1", "k1", title=canary, update_title=True),
            lambda: core.set_title(clean.id, canary),
            lambda: core.open_thread("p1", canary, "ok"),
            lambda: core.open_thread("p1", "Safe", canary),
            lambda: core.post("p1", "k1", canary),
            lambda: core.edit("p1", "k1", m_agent, canary),
            lambda: core.edit_last_by_id("p1", clean.id, canary),
            lambda: core.notify_by_id("p1", clean.id, canary),
        ):
            with pytest.raises(OutboundLeakError):
                call()

        found = core.find_thread_by_key("p1", "k1")
        assert found is not None and found.title == "Safe"
        assert core.find_thread_by_key("p1", "k-new") is None
        assert adapter.title_changes == []
        assert adapter.notices == []
        assert adapter.opened == []


def test_list_thread_rows_returns_sorted_listed_threads_with_thread_mtime(
    tmp_path: Path,
) -> None:
    adapter = RecordingAdapter(
        channels=(Channel("p1", "Main"), Channel("p2", "Ops")),
        hidden_projects=("hidden",),
    )
    with Core(data_dir=tmp_path, adapter=adapter) as core:
        t1, _, _, _ = core.receive("p1", "k1", "one", title="First")
        t2, _, _, _ = core.receive("p2", "k2", "two", title="Second")
        t3, _, _, _ = core.receive("p1", "k3", "three", title="Done one")
        core.receive("hidden", "kh", "secret", title="Hidden")
        core.update_thread("p1", "k3", status="done")

        for proj, tid, mtime in (
            ("p1", t1.id, 100.0),
            ("p2", t2.id, 300.0),
            ("p1", t3.id, 200.0),
        ):
            for suffix in (".json", ".jsonl"):
                path = tmp_path / proj / "threads" / f"{tid}{suffix}"
                if path.exists():
                    os.utime(path, (mtime, mtime))

        channels, open_rows = core.list_thread_rows()
        assert channels == [Channel("p1", "Main"), Channel("p2", "Ops")]
        assert open_rows == [
            ListedThread("p2", "Ops", t2.id, "k2", "open", "Second", 300.0),
            ListedThread("p1", "Main", t1.id, "k1", "open", "First", 100.0),
        ]

        _, all_rows = core.list_thread_rows(status="all")
        assert [row.id for row in all_rows] == [t2.id, t3.id, t1.id]

        ch_p1, done_rows = core.list_thread_rows(channel="p1", status="done")
        assert ch_p1 == [Channel("p1", "Main")]
        assert done_rows == [
            ListedThread("p1", "Main", t3.id, "k3", "done", "Done one", 200.0)
        ]

        with pytest.raises(ValueError, match="Unknown channel"):
            core.list_thread_rows(channel="missing")


def test_list_thread_rows_mtime_parity_syscalls_and_case_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentkit.chat._store import ThreadStore

    adapter = RecordingAdapter(
        channels=(
            Channel("p1", "Main"),
            Channel("p2", "Ops"),
            Channel("P1", "UpperAlias"),
        ),
        hidden_projects=("hidden",),
    )
    store = ThreadStore(tmp_path)
    with Core(data_dir=tmp_path, adapter=adapter) as core:
        t_json, _, _, _ = core.receive("p1", "k-json", "m1", title="JsonNewer")
        t_jsonl, _, _, _ = core.receive("p1", "k-jsonl", "m2", title="JsonlNewer")
        t_done, _, _, _ = core.receive("p1", "k-done", "m3", title="DoneOne")
        core.update_thread("p1", "k-done", status="done")
        t_nolog, _ = core.ensure_thread("p2", "k-nolog", title="NoLog")
        (tmp_path / "p2" / "threads" / f"{t_nolog.id}.jsonl").unlink()
        core.receive("hidden", "kh", "secret", title="Hidden")

        p1_dir = tmp_path / "p1" / "threads"
        p2_dir = tmp_path / "p2" / "threads"
        os.utime(p1_dir / f"{t_json.id}.json", ns=(300_123_456_789, 300_123_456_789))
        os.utime(p1_dir / f"{t_json.id}.jsonl", ns=(100_000_000_000, 100_000_000_000))
        os.utime(p1_dir / f"{t_jsonl.id}.json", ns=(150_000_000_000, 150_000_000_000))
        os.utime(p1_dir / f"{t_jsonl.id}.jsonl", ns=(400_987_654_321, 400_987_654_321))
        os.utime(p1_dir / f"{t_done.id}.json", ns=(500_000_000_000, 500_000_000_000))
        os.utime(p1_dir / f"{t_done.id}.jsonl", ns=(500_000_000_000, 500_000_000_000))
        os.utime(p2_dir / f"{t_nolog.id}.json", ns=(250_555_555_555, 250_555_555_555))

        # Warm the cache, then check exact mtime parity against ThreadStore.thread_mtime.
        _, open_rows = core.list_thread_rows(status="open")
        assert [r.id for r in open_rows] == [t_jsonl.id, t_json.id, t_nolog.id]
        for row in open_rows:
            assert row.active_at == store.thread_mtime(row.channel_id, row.id)

        # Syscall check on warm listing: single list_projects(), one .json stat per
        # thread (validation only), and one .jsonl stat per matching open thread only.
        stat_paths: list[str] = []
        list_proj_calls = 0
        real_stat = os.stat
        real_list_projects = ThreadStore.list_projects

        def spy_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
            stat_paths.append(os.fspath(path))
            return real_stat(path, *args, **kwargs)

        def spy_list_projects(self_store: ThreadStore) -> list[str]:
            nonlocal list_proj_calls
            list_proj_calls += 1
            return real_list_projects(self_store)

        monkeypatch.setattr(os, "stat", spy_stat)
        monkeypatch.setattr(ThreadStore, "list_projects", spy_list_projects)

        _, open_rows_2 = core.list_thread_rows(status="open")
        assert open_rows_2 == open_rows
        assert list_proj_calls == 1
        json_stats = [p for p in stat_paths if p.endswith(".json")]
        jsonl_stats = [p for p in stat_paths if p.endswith(".jsonl")]
        assert len(json_stats) == 4 and len(set(json_stats)) == 4
        assert len(jsonl_stats) == 3 and len(set(jsonl_stats)) == 3
        assert not any(p.endswith(f"{t_done.id}.jsonl") for p in jsonl_stats)

        stat_paths.clear()
        list_proj_calls = 0
        ch_p1, p1_rows = core.list_thread_rows(channel="p1", status="all")
        assert ch_p1 == [Channel("p1", "Main")]
        assert [r.id for r in p1_rows] == [t_done.id, t_jsonl.id, t_json.id]
        assert list_proj_calls == 1
        p1_json_stats = [p for p in stat_paths if p.endswith(".json")]
        p1_jsonl_stats = [p for p in stat_paths if p.endswith(".jsonl")]
        assert len(p1_json_stats) == 3 and len(set(p1_json_stats)) == 3
        assert len(p1_jsonl_stats) == 3 and len(set(p1_jsonl_stats)) == 3

        # Case-alias and overlong-name rejection: never read or scan non-exact dirs.
        stat_paths.clear()
        list_all_calls: list[str] = []
        orig_list_all = ThreadStore.list_all

        def spy_list_all(self: ThreadStore, p: str) -> list[Any]:
            list_all_calls.append(p)
            return orig_list_all(self, p)

        monkeypatch.setattr(ThreadStore, "list_all", spy_list_all)
        assert core.list_all_threads(channel="P1") == []
        assert core.list_all_threads(channel="HIDDEN") == []
        assert core.list_all_threads(channel="x" * 500) == []
        assert list_all_calls == []
        monkeypatch.setattr(ThreadStore, "list_all", orig_list_all)
        ch_alias, alias_rows = core.list_thread_rows(channel="P1", status="all")
        assert ch_alias == [Channel("P1", "UpperAlias")]
        assert alias_rows == []
        assert not any(p.endswith((".json", ".jsonl")) for p in stat_paths)
        with pytest.raises(ValueError, match="Unknown channel: 'HIDDEN'"):
            core.list_thread_rows(channel="HIDDEN")
        with pytest.raises(ValueError, match="Unknown channel: 'hidden'"):
            core.list_thread_rows(channel="hidden")

        # External mtime updates on both .json and .jsonl are immediately reflected.
        os.utime(p1_dir / f"{t_json.id}.json", ns=(600_000_000_000, 600_000_000_000))
        os.utime(p1_dir / f"{t_jsonl.id}.jsonl", ns=(650_000_000_000, 650_000_000_000))
        os.utime(p2_dir / f"{t_nolog.id}.json", ns=(700_000_000_000, 700_000_000_000))
        _, updated_rows = core.list_thread_rows(status="open")
        assert [(r.id, r.active_at) for r in updated_rows] == [
            (t_nolog.id, 700.0),
            (t_jsonl.id, 650.0),
            (t_json.id, 600.0),
        ]
