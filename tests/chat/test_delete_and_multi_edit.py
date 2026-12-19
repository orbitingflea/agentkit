"""Tests for message deletion and multi-message Discord edits."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import discord
import pytest
from support.chat import chat, is_msg_id, last_prompt_id
from support.cli import run_cli, run_t3_cli
from support.discord_harness import HTTPError, running

from agentkit.chat import Core, DeliveryUnknown, MockAdapter, MockRuntime, PostConflict
from agentkit.chat._prompts import DEFAULT_SYSTEM_PROMPT
from agentkit.chat._store import ThreadStore
from agentkit.chat._web_adapter import WebAdapter, stored_name
from agentkit.chat.t3code import T3Bridge, t3_system_prompt


def test_store_delete_tombstones_cursors_and_ext_id_edits(tmp_path: Path) -> None:
    store = ThreadStore(tmp_path)
    m1 = store.append_message("p1", "t1", "user", "hello", ext_id="10")
    m2 = store.append_message("p1", "t1", "agent", "draft", ext_id="20,21")
    m3 = store.append_message("p1", "t1", "agent", "keep", ext_id="30")

    store.append_edit("p1", "t1", m2.id, "short", ext_id="20")
    assert store.get_message_with_ext_id("p1", "t1", m2.id) == (
        store.list_messages("p1", "t1")[1],
        "20",
    )
    assert store.find_by_ext_id("p1", "t1", "20") is not None
    assert store.find_by_ext_id("p1", "t1", "21") is None

    store.append_delete("p1", "t1", m2.id)
    assert [m.id for m in store.list_messages("p1", "t1")] == [m1.id, m3.id]
    assert [m.id for m, _ in store.list_message_records("p1", "t1")] == [m1.id, m3.id]
    assert store.get_message_with_ext_id("p1", "t1", m2.id) is None
    assert store.find_by_ext_id("p1", "t1", "20") is None
    assert store.last_message_id("p1", "t1") == m3.id
    assert [m.id for m in store.list_messages_after("p1", "t1", m2.id)] == [m3.id]

    store.append_delete("p1", "t1", m3.id)
    assert store.last_message_id("p1", "t1") == m1.id
    assert store.list_messages_after("p1", "t1", m3.id) == []
    assert store.list_messages_after("p1", "t1", m2.id) == []

    m4 = store.append_message("p1", "t1", "user", "next", ext_id="40")
    assert is_msg_id(m4.id, 4)
    assert [m.id for m in store.list_messages_after("p1", "t1", m3.id)] == [m4.id]

    with pytest.raises(ValueError, match="already deleted"):
        store.append_edit("p1", "t1", m2.id, "again")
    with pytest.raises(ValueError, match="already deleted"):
        store.append_delete("p1", "t1", m2.id)
    with pytest.raises(ValueError, match="Unknown message id"):
        store.append_delete("p1", "t1", "m-99-abcdef")
    with pytest.raises(ValueError, match="Unknown message id"):
        store.append_edit("p1", "t1", "m-99-abcdef", "nope")


@pytest.mark.parametrize(
    "content",
    [
        (
            '{"op":"add","id":"m-1","role":"agent","text":"a","ts":"t","ext_id":"1"}\n'
            '{"op":"edit","id":"m-1","text":"b","ext_id":null}\n'
        ),
        (
            '{"op":"add","id":"m-1","role":"agent","text":"a","ts":"t","ext_id":"1"}\n'
            '{"op":"edit","id":"m-1","text":"b","ext_id":123}\n'
        ),
        (
            '{"op":"add","id":"m-1","role":"agent","text":"a","ts":"t","ext_id":"1"}\n'
            '{"op":"delete","id":"m-1","extra":"x"}\n'
        ),
        (
            '{"op":"add","id":"m-1","role":"agent","text":"a","ts":"t","ext_id":"1"}\n'
            '{"op":"delete","id":"m-1"}\n'
            '{"op":"delete","id":"m-1"}\n'
        ),
        (
            '{"op":"add","id":"m-1","role":"agent","text":"a","ts":"t","ext_id":"1"}\n'
            '{"op":"delete","id":"m-1"}\n'
            '{"op":"edit","id":"m-1","text":"late"}\n'
        ),
    ],
)
def test_store_rejects_malformed_delete_and_edit_ext_id_records(
    tmp_path: Path, content: str
) -> None:
    threads_dir = tmp_path / "p1" / "threads"
    threads_dir.mkdir(parents=True)
    (threads_dir / "t1.jsonl").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        ThreadStore(tmp_path).list_messages("p1", "t1")


def test_core_delete_and_edit_ext_id_update(tmp_path: Path) -> None:
    changes: list[tuple[str, str]] = []
    deletes: list[tuple[str, str, str]] = []

    class RewritingAdapter:
        next_edit_id: Any = None
        fail_delete = False

        def send(self, project: str, key: str, text: str) -> str:
            return "10,11"

        def edit(self, project: str, key: str, msg_id: str, text: str) -> str | None:
            return self.next_edit_id

        def delete(self, project: str, key: str, msg_id: str) -> None:
            if self.fail_delete:
                raise RuntimeError("platform down")
            deletes.append((project, key, msg_id))

        def on_change(self, project: str, key: str) -> None:
            changes.append((project, key))

    adapter = RewritingAdapter()
    with Core(data_dir=tmp_path, adapter=adapter) as core:
        thread, user_msg, _, _ = core.receive("p1", "k1", "hi")
        m2_id = core.post("p1", "k1", "v1")
        changes.clear()

        adapter.next_edit_id = "10"
        core.edit("p1", "k1", m2_id, "v2")
        assert core.list_message_records("p1", "k1")[-1][1] == "10"
        assert changes == [("p1", "k1")]

        adapter.next_edit_id = 42
        with pytest.raises(TypeError, match="string or None"):
            core.edit("p1", "k1", m2_id, "bad")

        adapter.next_edit_id = "10"
        core.edit("p1", "k1", m2_id, "v3")
        log_path = tmp_path / "p1" / "threads" / f"{thread.id}.jsonl"
        edit_records = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").splitlines()
            if json.loads(line)["op"] == "edit"
        ]
        assert edit_records[0]["ext_id"] == "10"
        assert "ext_id" not in edit_records[1]

        with pytest.raises(ValueError, match="non-agent"):
            core.delete("p1", "k1", user_msg.id)
        with pytest.raises(ValueError, match="Unknown message id"):
            core.delete("p1", "k1", "m-99-abcdef")

        core.on_rename("p1", "k1", "k2")
        changes.clear()
        adapter.fail_delete = True
        with pytest.raises(RuntimeError, match="platform down"):
            core.delete("p1", "k2", m2_id)
        assert changes == []
        assert len(core.list_messages("p1", "k2")) == 2

        adapter.fail_delete = False
        core.delete("p1", "k2", m2_id)
        assert deletes == [("p1", "k2", "10")]
        assert changes == [("p1", "k2")]
        assert [m.id for m in core.list_messages("p1", "k2")] == [user_msg.id]
        with pytest.raises(ValueError, match="Unknown message id"):
            core.delete("p1", "k2", m2_id)


def test_core_delete_rejects_adapter_without_delete(tmp_path: Path) -> None:
    class MinimalAdapter:
        def send(self, project: str, key: str, text: str) -> str:
            return "1"

        def edit(self, project: str, key: str, msg_id: str, text: str) -> None:
            pass

    with Core(data_dir=tmp_path, adapter=MinimalAdapter()) as core:
        core.receive("p1", "k1", "hi")
        msg_id = core.post("p1", "k1", "reply")
        with pytest.raises(ValueError, match="does not support deleting"):
            core.delete("p1", "k1", msg_id)
        assert len(core.list_messages("p1", "k1")) == 2


def test_session_actions_cli_t3bridge_and_cursor_after_delete(tmp_path: Path) -> None:
    adapter = MockAdapter()
    cli_seen: list[str] = []

    def on_turn(_sid: str, prompt: str, env: Mapping[str, str]) -> None:
        if "via-cli" in prompt:
            res = run_cli(["post", "--after", last_prompt_id(prompt), "oops"], env)
            assert res.returncode == 0, res.stderr
            posted_id = res.stdout.strip()
            bad = run_cli(["delete", posted_id, "--channel", "p1"], env)
            assert bad.returncode == 2
            assert "--channel needs --thread" in bad.stderr
            deleted = run_cli(
                ["delete", posted_id, "--thread", "k1", "--channel", "p1"], env
            )
            assert deleted.returncode == 0, deleted.stderr
            assert deleted.stdout == ""
            cli_seen.append(posted_id)

    runtime = MockRuntime(on_turn=on_turn)
    with tempfile.TemporaryDirectory(prefix="ac-del-") as sock_dir:
        sock = Path(sock_dir) / "bridge.sock"
        with (
            chat(tmp_path, adapter, runtime) as (core, router),
            T3Bridge(router, socket_path=sock),
        ):
            router.on_message("p1", "k1", "hello")
            m1_id = core.list_messages("p1", "k1")[0].id

            session = router.session("sess-1")
            assert session is not None
            m2_id = session.post("mistake", after=m1_id)
            assert len(adapter.messages) == 1
            session.delete(m2_id)
            assert adapter.messages == []
            assert [(d.key, d.text) for d in adapter.deletes] == [("k1", "mistake")]

            # Receipt using the deleted ID still works and sees no newer messages.
            m3_id = session.post("clean", after=m2_id)
            t3_del = run_t3_cli(
                ["--socket", str(sock), "delete", m3_id], thread_id="sess-1"
            )
            assert t3_del.returncode == 0, t3_del.stderr
            assert t3_del.stdout == ""
            assert [m.id for m in core.list_messages("p1", "k1")] == [m1_id]

            # Next human turn wakes with only the new message, not old history.
            router.on_message("p1", "k1", "via-cli")
            assert "hello" not in runtime.calls[-1][1]
            assert "via-cli" in runtime.calls[-1][1]
            assert len(cli_seen) == 1

            # Stale receipt against a deleted ID still detects newer messages.
            with pytest.raises(PostConflict):
                session.post("stale", after=m3_id)

    for prompt in (
        DEFAULT_SYSTEM_PROMPT,
        t3_system_prompt(tmp_path / "b.sock"),
        t3_system_prompt(tmp_path / "b.sock", supports_reply=True, supports_files=True),
    ):
        assert "delete <msg_id>" in prompt


def test_web_adapter_delete_unlinks_only_message_attachments(tmp_path: Path) -> None:
    adapter = WebAdapter(tmp_path)
    sub = adapter.subscribe("p1", "k1")
    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "b.txt"
    f1.write_bytes(b"first")
    f2.write_bytes(b"second")

    with Core(data_dir=tmp_path, adapter=adapter) as core:
        core.receive("p1", "k1", "hi")
        m1 = core.post("p1", "k1", "one", files=[str(f1)])
        m2 = core.post("p1", "k1", "two", files=[str(f2)])
        recs = {m.id: ext for m, ext in core.list_message_records("p1", "k1")}
        p1 = adapter.attachment_dir("p1", "k1") / stored_name(recs[m1], 0, "a.txt")
        p2 = adapter.attachment_dir("p1", "k1") / stored_name(recs[m2], 0, "b.txt")
        assert p1.is_file() and p2.is_file()

        while sub.get(0.0) is not None:
            pass
        core.delete("p1", "k1", m1)
        assert not p1.exists()
        assert p2.is_file()
        assert sub.get(0.5) == ("sync", {"project": "p1", "key": "k1"})

    # Empty or unknown ext_id is a safe no-op.
    adapter.delete("p1", "k1", "")
    adapter.delete("p1", "k1", "missingext123456")
    assert p2.is_file()
    adapter.close()


def test_discord_delete_and_multi_message_edit_edge_cases(tmp_path: Path) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)

        # Multi-message edit: 3 chunks -> 3 chunks (same count), then -> 1 chunk (with 404).
        three = ("a" * 1900 + "\n") * 3
        msg_id = h.core.post(project, key, three)
        orig_ids = [m.id for m in thread.sent]
        assert len(orig_ids) == 3

        three_v2 = ("b" * 1900 + "\n") * 3
        h.core.edit(project, key, msg_id, three_v2)
        assert thread.edits[-3:] == [
            (orig_ids[0], "b" * 1900 + "\n"),
            (orig_ids[1], "b" * 1900 + "\n"),
            (orig_ids[2], "b" * 1900 + "\n"),
        ]
        assert h.core.list_message_records(project, key)[-1][1] == ",".join(
            str(mid) for mid in orig_ids
        )

        # Already-deleted dropped chunk (404 / NotFound) is ignored during shrink;
        # chunk 0 (reply anchor) is kept and edited.
        resp = cast(Any, SimpleNamespace(status=404, reason="Not Found"))
        thread.delete_errors[orig_ids[1]] = discord.NotFound(resp, "Unknown Message")
        h.core.edit(project, key, msg_id, "single")
        assert thread.edits[-1] == (orig_ids[0], "single")
        assert thread.deletes == [orig_ids[2]]
        assert h.core.list_message_records(project, key)[-1][1] == str(orig_ids[0])

        # Growing a non-tail message beyond its current chunk count is rejected without mutating Discord.
        thread.messages.append(thread.sent[0])
        newer_id = h.core.post(project, key, "newer message")
        thread.messages.append(thread.sent[-1])
        thread.edits.clear()
        thread.deletes.clear()
        sent_before = len(thread.sent)
        with pytest.raises(ValueError, match="exceeding the original 1"):
            h.core.edit(project, key, msg_id, ("c" * 1900 + "\n") * 2)
        assert thread.edits == []
        assert thread.deletes == []
        assert len(thread.sent) == sent_before
        assert h.core.list_message_records(project, key)[-2][1] == str(orig_ids[0])
        assert h.core.list_messages(project, key)[-2].text == "single"
        h.core.delete(project, key, newer_id)

        # Shrink multi-chunk post with files: preserves chunk 0 (reply) and last chunk (files).
        attachment = tmp_path / "report.txt"
        attachment.write_bytes(b"ok")
        for seq in (thread.sent, thread.edits, thread.deletes):
            seq.clear()
        file_msg = h.core.post(project, key, three, files=[str(attachment)])
        file_ids = [m.id for m in thread.sent]
        assert len(file_ids) == 3 and thread.sent[-1].names == ["report.txt"]
        h.core.edit(project, key, file_msg, "redacted")
        assert thread.edits == [(file_ids[0], "redacted"), (file_ids[2], "")]
        assert thread.deletes == [file_ids[1]]
        records = h.core.list_message_records(project, key)
        assert records[-1][1] == f"{file_ids[0]},{file_ids[2]}"
        assert "report.txt" in h.core.read(project, key)

        # Delete multi-chunk post (ignoring 404 on middle chunk).
        thread.sent.clear()
        thread.deletes.clear()
        multi_del = h.core.post(project, key, three)
        multi_ids = [m.id for m in thread.sent]
        assert len(multi_ids) == 3
        thread.delete_errors[multi_ids[1]] = HTTPError(404)
        h.core.delete(project, key, multi_del)
        assert thread.deletes == [multi_ids[0], multi_ids[2]]

        # Definite non-404 error propagates raw; uncertain 5xx raises DeliveryUnknown; both keep message in Core.
        m_keep = h.core.post(project, key, "keep me")
        keep_ext = int(h.core.list_message_records(project, key)[-1][1])
        thread.delete_errors[keep_ext] = HTTPError(403)
        with pytest.raises(HTTPError):
            h.core.delete(project, key, m_keep)
        assert h.core.list_messages(project, key)[-1].id == m_keep
        thread.delete_errors[keep_ext] = HTTPError(500)
        with pytest.raises(DeliveryUnknown) as exc_del:
            h.core.delete(project, key, m_keep)
        assert exc_del.value.visible_ext_id == str(keep_ext)
        assert h.core.list_messages(project, key)[-1].id == m_keep


def test_router_cursor_does_not_rewind_when_turn_deletes_posted_message(
    tmp_path: Path,
) -> None:
    adapter = MockAdapter()
    core_ref: list[Core] = []
    router_ref: list[Any] = []
    turn_count = 0

    def on_turn(sid: str, _prompt: str, _env: Mapping[str, str]) -> None:
        nonlocal turn_count
        turn_count += 1
        if turn_count != 1:
            return
        core = core_ref[0]
        router = router_ref[0]
        # Mid-turn human message arrives while turn 1 is still running.
        _, m2, _, _ = core.receive("p1", "k1", "mid-turn")
        session = router.session(sid)
        assert session is not None
        # Session reads mid-turn m2, posts m3 after m2 (advancing cursor to m3),
        # then immediately deletes m3 before turn 1 finishes.
        m3 = session.post("oops", after=m2.id)
        session.delete(m3)

    runtime = MockRuntime(on_turn=on_turn)
    with chat(tmp_path, adapter, runtime) as (core, router):
        core_ref.append(core)
        router_ref.append(router)
        router.on_message("p1", "k1", "first")
        router.on_message("p1", "k1", "after-turn")
        assert len(runtime.calls) == 2
        assert "mid-turn" not in runtime.calls[1][1]
        assert "after-turn" in runtime.calls[1][1]
