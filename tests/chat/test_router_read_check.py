"""Behavior tests for causal `--after` read receipts and zero-state cold rebuild."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest
from support.chat import chat, is_msg_id, last_prompt_id
from support.cli import run_cli

from agentkit.chat import (
    Core,
    MockAdapter,
    MockRuntime,
    PostConflict,
    Router,
    SessionInvalidError,
)
from agentkit.chat._external import ExternalBackend
from agentkit.chat._listing import ListStatus
from agentkit.chat._prompts import DEFAULT_SYSTEM_PROMPT
from agentkit.chat._types import Channel, Thread, ThreadPage
from agentkit.chat.t3code import t3_reply_hint, t3_system_prompt
from agentkit.chat.testing import RecordingAdapter


class _StubExternal:
    prefix = "t3"

    def __init__(self) -> None:
        self.posts: list[tuple[str, str, str]] = []

    def list_channels(self) -> list[Channel]:
        return [Channel("t3")]

    def list_threads(
        self,
        channel: str | None = None,
        *,
        status: ListStatus = "open",
        limit: int | None = None,
    ) -> ThreadPage:
        _ = (channel, status, limit)
        return ThreadPage((), complete=True)

    def read_thread(
        self, ref: str, channel: str | None = None, *, limit: int | None = None
    ) -> str:
        _ = (ref, channel, limit)
        return ""

    def open_thread(
        self,
        channel: str,
        *,
        title: str,
        text: str = "",
        request_id: str | None = None,
    ) -> Thread:
        _ = (channel, title, text, request_id)
        return Thread("ext-1", "ext-1", "Ext")

    def post(
        self,
        ref: str,
        channel: str,
        *,
        text: str,
        author: str | None = None,
        request_id: str | None = None,
    ) -> str:
        _ = (author, request_id)
        self.posts.append((ref, channel, text))
        return "ext-msg-1"


def _tid(core: Core, key: str) -> str:
    thread = core.find_thread_by_key("p1", key)
    assert thread is not None
    return thread.id


def _cursor(router: Router, core: Core, key: str, sid: str) -> str | None:
    matches = [
        sub for sub in router.subscribers_of(_tid(core, key)) if sub.session_id == sid
    ]
    assert len(matches) == 1
    return matches[0].cursor_msg_id


def test_missing_empty_whitespace_and_unknown_after_never_leak_tip_id(
    tmp_path: Path,
) -> None:
    adapter = RecordingAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "secret tip", ext_id="u1")
        m1_id = core.list_messages("p1", "k1")[0].id
        assert is_msg_id(m1_id, 1)
        session = router.session("sess-1")
        assert session is not None

        for bad_after in (None, "", "   ", "\t\n"):
            with pytest.raises(ValueError) as exc:
                session.post("blind", after=bad_after)
            err = str(exc.value)
            assert "post requires --after <msg_id>" in err
            assert "run 'read'" in err
            assert "agentkit chat read" not in err
            assert m1_id not in err

        with pytest.raises(ValueError) as unknown_after:
            session.post("guess", after="m-1-000000")
        assert "Unknown --after message id" in str(unknown_after.value)
        assert m1_id not in str(unknown_after.value)

        # Valid --after with invalid --reply-to reports reply_to, not --after.
        with pytest.raises(ValueError) as bad_reply:
            session.post("reply", after=m1_id, reply_to="m-9-ffffff")
        assert "Unknown message id: 'm-9-ffffff'" in str(bad_reply.value)
        assert "Unknown --after" not in str(bad_reply.value)
        assert adapter.messages == []


def test_parallel_stale_posts_fail_statelessly_and_multi_post_is_idempotent(
    tmp_path: Path,
) -> None:
    adapter = MockAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "first")
        m1_id = core.list_messages("p1", "k1")[0].id
        session = router.session("sess-1")
        assert session is not None

        # Multi-post within one turn works with same --after or own returned msg_id.
        m2_id = session.post("reply 1", after=m1_id)
        m3_id = session.post("reply 2", after=m1_id)
        m4_id = session.post("reply 3", after=m3_id)
        assert (is_msg_id(m2_id, 2), is_msg_id(m3_id, 3), is_msg_id(m4_id, 4)) == (
            True,
            True,
            True,
        )
        assert _cursor(router, core, "k1", "sess-1") == m4_id

        # New message arrives while cursor is not yet advanced (e.g. direct core receive).
        _, m5, _, _ = core.receive("p1", "k1", "actually stop")
        assert _cursor(router, core, "k1", "sess-1") == m4_id

        # Two parallel/repeated stale posts BOTH conflict and NEVER advance cursor.
        for attempt in ("stale 1", "stale 2"):
            with pytest.raises(PostConflict) as exc:
                session.post(attempt, after=m1_id)
            assert [(m.id, m.text) for m in exc.value.unread] == [
                (m5.id, "actually stop")
            ]
            assert f"--after {m5.id}" in str(exc.value)
            assert _cursor(router, core, "k1", "sess-1") == m4_id

        assert [m.text for m in adapter.messages] == ["reply 1", "reply 2", "reply 3"]

        # Presenting m5 succeeds and advances cursor.
        m6_id = session.post("revised", after=m5.id)
        assert is_msg_id(m6_id, 6)
        assert _cursor(router, core, "k1", "sess-1") == m6_id


def test_after_none_allows_empty_or_self_only_thread_and_rejects_non_self(
    tmp_path: Path,
) -> None:
    adapter = MockAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.bind_thread("p1", "k1", "ext")
        session = router.session("ext")
        assert session is not None

        m1_id = session.post("proactive 1", after="none")
        m2_id = session.post("proactive 2", after="none")
        assert is_msg_id(m1_id, 1) and is_msg_id(m2_id, 2)

        _, m3, _, _ = core.receive("p1", "k1", "human arrived")
        with pytest.raises(PostConflict) as exc:
            session.post("stale none", after="none")
        assert [m.id for m in exc.value.unread] == [m3.id]
        assert f"--after {m3.id}" in str(exc.value)
        assert is_msg_id(session.post("saw human", after=m3.id), 4)


def test_post_conflict_inline_budget_count_and_byte_caps(tmp_path: Path) -> None:
    adapter = MockAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.bind_thread("p1", "k-count", "s-count")
        for i in range(20):
            core.receive("p1", "k-count", f"msg {i}")
        s_count = router.session("s-count")
        assert s_count is not None
        msgs_20 = core.list_messages("p1", "k-count")

        # Exactly 20 small messages stay within budget and inline all IDs.
        with pytest.raises(PostConflict) as ok_20:
            s_count.post("stale", after="none")
        err_20 = str(ok_20.value)
        assert f"--after {msgs_20[-1].id}" in err_20
        assert f"[{msgs_20[0].id}] user: msg 0" in err_20
        assert f"[{msgs_20[-1].id}] user: msg 19" in err_20
        assert err_20.index(f"[{msgs_20[-1].id}] user: msg 19") < err_20.index(
            f"--after {msgs_20[-1].id}"
        )

        # 21 messages exceed count budget and leak zero message IDs.
        _, m21, _, _ = core.receive("p1", "k-count", "msg 20")
        with pytest.raises(PostConflict) as over_21:
            s_count.post("stale", after="none")
        err_21 = str(over_21.value)
        assert err_21 == (
            "post rejected: 21 unread messages arrived (too large to inline); "
            "your draft is now stale and must NOT be re-sent unchanged. "
            "Run 'read' to read the new messages, then compose a fresh reply "
            "addressing them, or skip posting if no longer needed. "
            "Pass --after <latest_msg_id> when posting."
        )
        for msg in [*msgs_20, m21]:
            assert msg.id not in err_21

        # 1 message exceeding 16 KiB exceeds byte budget and leaks zero IDs.
        router.bind_thread("p1", "k-bytes", "s-bytes")
        _, big_msg, _, _ = core.receive("p1", "k-bytes", "x" * (16 * 1024 + 10))
        s_bytes = router.session("s-bytes")
        assert s_bytes is not None
        with pytest.raises(PostConflict) as over_bytes:
            s_bytes.post("stale", after="none")
        err_bytes = str(over_bytes.value)
        assert err_bytes == (
            "post rejected: 1 unread message arrived (too large to inline); "
            "your draft is now stale and must NOT be re-sent unchanged. "
            "Run 'read' to read the new message, then compose a fresh reply "
            "addressing it, or skip posting if no longer needed. "
            "Pass --after <latest_msg_id> when posting."
        )
        assert big_msg.id not in err_bytes
        assert adapter.messages == []


def test_external_post_rejects_after_including_empty_string_and_allows_omission(
    tmp_path: Path,
) -> None:
    ext: ExternalBackend = _StubExternal()
    with chat(tmp_path, MockAdapter(), MockRuntime(), externals=(ext,)) as (_, router):
        for bad_after in ("m-1-abcdef", "none", ""):
            with pytest.raises(
                ValueError, match="--after is not supported for external threads"
            ):
                router.dispatch_command(
                    "s1",
                    "post",
                    {
                        "channel": "t3",
                        "thread": "t3-1",
                        "text": "hi",
                        "after": bad_after,
                    },
                )
        res = router.dispatch_command(
            "s1",
            "post",
            {"channel": "t3", "thread": "t3-1", "text": "hello ext"},
        )
        assert res == {"msg_id": "ext-msg-1"}
        assert isinstance(ext, _StubExternal) and ext.posts == [
            ("t3-1", "t3", "hello ext")
        ]


def test_legacy_m_seq_id_on_disk_works_as_after_anchor(tmp_path: Path) -> None:
    adapter = MockAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        thread, _ = core.ensure_thread("p1", "k1")
        jsonl = tmp_path / "p1" / "threads" / f"{thread.id}.jsonl"
        jsonl.write_text(
            json.dumps(
                {
                    "op": "add",
                    "id": "m-1",
                    "role": "user",
                    "text": "legacy msg",
                    "ts": "2026-01-01T00:00:00Z",
                    "ext_id": "",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        router.bind_thread("p1", "k1", "s1")
        session = router.session("s1")
        assert session is not None
        m2_id = session.post("new reply", after="m-1")
        assert is_msg_id(m2_id, 2)
        assert [m.text for m in adapter.messages] == ["new reply"]


def test_cold_rebuild_zero_state_cursor_advance_sync_async_and_failed(
    tmp_path: Path,
) -> None:
    # 1. Sync rebuild with inherited-thread post + subsequent human message.
    holder: list[Router] = []
    core_holder: list[Core] = []
    k2_m1: list[str] = []

    def on_turn_sync(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "sess-1" and prompt.endswith("expire"):
            raise SessionInvalidError("gone")
        if sid == "sess-3" and "expire" in prompt:
            session = holder[0].session("sess-3")
            assert session is not None
            session.post("rebuild reply k2", after=k2_m1[0], thread="k2")
            core_holder[0].receive("p1", "k2", "after-post human")
            session.post("rebuild reply k1", after=last_prompt_id(prompt), thread="k1")

    with chat(tmp_path / "sync", MockAdapter(), MockRuntime(on_turn_sync)) as (
        core,
        router,
    ):
        holder.append(router)
        core_holder.append(core)
        router.on_message("p1", "k1", "hi")
        router.on_message("p1", "k2", "other")
        k2_m1.append(core.list_messages("p1", "k2")[0].id)
        router.unsubscribe("sess-2", "k2")
        router.subscribe("sess-1", "k2")

        router.on_message("p1", "k1", "expire")
        k1_msgs = core.list_messages("p1", "k1")
        k2_msgs = core.list_messages("p1", "k2")
        assert _cursor(router, core, "k1", "sess-3") == k1_msgs[-1].id
        # Spec A4: durable author_id (`as_id`) stays "sess-1" across rebuilds.
        assert k2_msgs[1].author_id == "sess-1"
        assert k2_msgs[2].text == "after-post human"
        # k2 had an unread message after post, so drain delivered it too.
        assert _cursor(router, core, "k2", "sess-3") == k2_msgs[-1].id

    # 2. Failed rebuild turn keeps the replacement session (I-A5); any published
    # post uses durable `as_id` and advances its cursor via A4.
    fail_holder: list[Router] = []

    def on_turn_fail(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "sess-1" and prompt.endswith("expire"):
            raise SessionInvalidError("gone")
        if sid == "sess-2" and "expire" in prompt:
            session = fail_holder[0].session("sess-2")
            assert session is not None
            session.post("partial before crash", after=last_prompt_id(prompt))
            raise RuntimeError("rebuild crashed")

    with chat(tmp_path / "fail", MockAdapter(), MockRuntime(on_turn_fail)) as (
        core,
        router,
    ):
        fail_holder.append(router)
        router.on_message("p1", "k1", "hi")
        with pytest.raises(RuntimeError, match="rebuild crashed"):
            router.on_message("p1", "k1", "expire")
        msgs = core.list_messages("p1", "k1")
        assert _cursor(router, core, "k1", "sess-2") == msgs[-1].id
        assert (
            msgs[-1].text == "partial before crash" and msgs[-1].author_id == "sess-1"
        )

    # 3. Async rebuild advances cursor cleanly without any in-flight tracking state.
    class _AsyncRuntime(MockRuntime):
        async_turns = True

    def on_turn_async(sid: str, prompt: str, _env: Mapping[str, str]) -> None:
        if sid == "sess-1" and prompt.endswith("expire"):
            raise SessionInvalidError("gone")

    with chat(tmp_path / "async", MockAdapter(), _AsyncRuntime(on_turn_async)) as (
        core,
        router,
    ):
        router.on_message("p1", "k1", "hi")
        router.on_message("p1", "k1", "expire")
        msgs = core.list_messages("p1", "k1")
        assert _cursor(router, core, "k1", "sess-2") == msgs[-1].id


def test_cli_empty_after_flag_rejected_not_treated_as_none(tmp_path: Path) -> None:
    results: list[tuple[int, str]] = []

    def on_turn(_sid: str, _prompt: str, env: Mapping[str, str]) -> None:
        for argv in (["post", "missing"], ["post", "--after", "", "empty"]):
            res = run_cli(argv, env)
            results.append((res.returncode, res.stderr))

    with chat(tmp_path, MockAdapter(), MockRuntime(on_turn)) as (_, router):
        router.on_message("p1", "k1", "hello")

    for code, stderr in results:
        assert code == 1
        assert "post requires --after <msg_id>" in stderr


def test_prompts_document_after_flag(tmp_path: Path) -> None:
    sock = tmp_path / "bridge.sock"
    for prompt in (
        DEFAULT_SYSTEM_PROMPT,
        t3_system_prompt(sock),
        t3_system_prompt(sock, supports_reply=True, supports_files=True),
        t3_reply_hint(sock),
    ):
        assert "post --after <msg_id|none>" in prompt


def test_corrupt_log_propagates_storage_error_instead_of_unknown_after(
    tmp_path: Path,
) -> None:
    for subdir, raw, exc_type, match in (
        (
            "truncated",
            '{"op":"add","id":"m-2","text":"unterminated\n',
            json.JSONDecodeError,
            None,
        ),
        ("malformed", '{"op":"add","id":"m-2"}\n', ValueError, "Malformed add record"),
    ):
        with chat(tmp_path / subdir, MockAdapter(), MockRuntime()) as (core, router):
            router.on_message("p1", "k1", "hi")
            m1_id = core.list_messages("p1", "k1")[0].id
            session = router.session("sess-1")
            assert session is not None
            log_path = (
                tmp_path / subdir / "p1" / "threads" / f"{session.thread_id}.jsonl"
            )
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(raw)
            with pytest.raises(exc_type, match=match):
                session.post("reply", after=m1_id)
