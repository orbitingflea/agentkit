"""Tests for Core message posting, editing, replies, and file attachments."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO, cast

import pytest
from support.chat import chat, is_msg_id, last_prompt_id

from agentkit.chat import MockAdapter, MockRuntime, SessionInvalidError
from agentkit.chat._ipc import IPCError, send_command
from agentkit.chat._store import ThreadStore
from agentkit.chat._types import ENV_SOCKET, ENV_TOKEN
from agentkit.chat.testing import RecordingAdapter


def _cli(env: Mapping[str, str], cmd: str, **args: object) -> dict[str, object]:
    return send_command(env[ENV_SOCKET], env[ENV_TOKEN], cmd, dict(args))


class _ChunkExtAdapter(RecordingAdapter):
    def __init__(self) -> None:
        super().__init__(supports_reply=True, supports_files=False)
        self.next_ext: list[str] = []

    def send(
        self,
        project: str,
        key: str,
        text: str = "",
        *,
        reply_to: str | None = None,
        files: Sequence[tuple[str, BinaryIO]] = (),
    ) -> str:
        msg_id = super().send(project, key, text, reply_to=reply_to, files=files)
        return self.next_ext.pop(0) if self.next_ext else msg_id


def test_edit_validation_and_empty_ext_id_passthrough(tmp_path: Path) -> None:
    seen_edits: list[tuple[str, str, str, str]] = []
    fail_edit = {"armed": False}

    class WebUIAdapter:
        def send(self, project: str, key: str, text: str) -> str:
            _ = (project, key, text)
            return ""

        def edit(self, project: str, key: str, msg_id: str, text: str) -> None:
            if fail_edit["armed"]:
                raise RuntimeError("adapter rejected edit")
            seen_edits.append((project, key, msg_id, text))

    def on_turn(_sid: str, prompt: str, env: Mapping[str, str]) -> None:
        m1_id = last_prompt_id(prompt)
        with pytest.raises(IPCError, match="Unknown message id"):
            _cli(env, "edit", msg_id="m-99", text="nope")
        with pytest.raises(IPCError, match="non-agent"):
            _cli(env, "edit", msg_id=m1_id, text="tamper")

        posted = _cli(env, "post", text="v1", after=m1_id)
        m2_id = str(posted["msg_id"])
        assert is_msg_id(m2_id, 2)

        fail_edit["armed"] = True
        with pytest.raises(IPCError, match="adapter rejected edit"):
            _cli(env, "edit", msg_id=m2_id, text="ghost")
        fail_edit["armed"] = False

        _cli(env, "edit", msg_id=m2_id, text="v2")

    runtime = MockRuntime(on_turn=on_turn)
    with chat(tmp_path, WebUIAdapter(), runtime) as (core, router):
        router.on_message("p1", "k1", "hello")
        assert seen_edits == [("p1", "k1", "", "v2")]
        assert [m.text for m in core.list_messages("p1", "k1")] == ["hello", "v2"]


@pytest.mark.parametrize("bad_ext", [None, 42])
def test_post_rejects_non_string_ext_id_without_bricking_thread(
    tmp_path: Path, bad_ext: object
) -> None:
    return_bad = {"armed": True}

    class BadExtAdapter:
        def send(self, project: str, key: str, text: str) -> str:
            _ = (project, key, text)
            if return_bad["armed"]:
                return cast(Any, bad_ext)
            return "ok-1"

        def edit(self, project: str, key: str, msg_id: str, text: str) -> None:
            _ = (project, key, msg_id, text)

    def on_turn(_sid: str, prompt: str, env: Mapping[str, str]) -> None:
        m1_id = last_prompt_id(prompt)
        with pytest.raises(IPCError, match="must return a string"):
            _cli(env, "post", text="bad reply", after=m1_id)
        return_bad["armed"] = False
        res = _cli(env, "post", text="good reply", after=m1_id)
        assert is_msg_id(str(res["msg_id"]), 2)

    with chat(tmp_path, BadExtAdapter(), MockRuntime(on_turn=on_turn)) as (
        core,
        router,
    ):
        router.on_message("p1", "k1", "hi")
        assert [m.text for m in core.list_messages("p1", "k1")] == ["hi", "good reply"]


def test_reply_unsupported_keeps_id_tag_and_rejects_reply_post(tmp_path: Path) -> None:
    adapter = MockAdapter()
    runtime = MockRuntime()
    with chat(tmp_path, adapter, runtime) as (core, router):
        router.on_message("p1", "k1", "first", ext_id="u1")
        router.on_message(
            "p1", "k1", "second", ext_id="u2", reply_to_ext_id="u1", reply_fallback="x"
        )
        msgs = core.list_messages("p1", "k1")
        assert [call[1] for call in runtime.calls] == [
            f"[{msgs[0].id}] first",
            f"[{msgs[1].id}] second",
        ]
        assert [m.reply_to for m in msgs] == ["", ""]
        thread = ThreadStore(tmp_path).find_by_key("p1", "k1")
        assert thread is not None
        found = ThreadStore(tmp_path).get_message_with_ext_id(
            "p1", thread.id, msgs[1].id
        )
        assert found is not None and found[1] == "u2"
        with pytest.raises(ValueError, match="does not support replies"):
            core.post("p1", "k1", "nope", reply_to=msgs[0].id)
        # Plain posts still reach a minimal 3-argument adapter.
        core.post("p1", "k1", "plain")
    assert [m.text for m in adapter.messages] == ["plain"]


def test_reply_inbound_prompts_and_reply_posts(tmp_path: Path) -> None:
    adapter = _ChunkExtAdapter()

    def on_turn(_sid: str, prompt: str, env: Mapping[str, str]) -> None:
        if prompt.endswith("start"):
            m1_id = last_prompt_id(prompt)
            adapter.next_ext.append("a1,a2")
            res = _cli(env, "post", text="answer", after=m1_id, reply_to=m1_id)
            assert is_msg_id(str(res["msg_id"]), 2)

    runtime = MockRuntime(on_turn=on_turn)
    long_text = "line one\n" + "word " * 40
    with chat(tmp_path, adapter, runtime) as (core, router):
        router.on_message("p1", "k1", "start", ext_id="u1")
        assert adapter.reply_tos == ["u1"]
        router.on_message("p1", "k1", "re answer", ext_id="u3", reply_to_ext_id="a2")
        router.on_message(
            "p1",
            "k1",
            "re gone",
            ext_id="u4",
            reply_to_ext_id="zz",
            reply_fallback='Bob "hi"',
        )
        router.on_message("p1", "k1", "re unknown", ext_id="u5", reply_to_ext_id="zz")
        # The session's own posts never come back in its next wake-up.
        core.post("p1", "k1", long_text, author_id="sess-1")
        router.on_message(
            "p1", "k1", "re long", reply_to_ext_id=adapter.messages[-1].msg_id
        )
        msgs = core.list_messages("p1", "k1")
        ids = [m.id for m in msgs]
        prompts = [call[1] for call in runtime.calls]
        assert prompts == [
            f"[{ids[0]}] start",
            f'[{ids[2]} -> {ids[1]} "answer"] re answer',
            f'[{ids[3]} reply Bob "hi"] re gone',
            f"[{ids[4]}] re unknown",
            f'[{ids[6]} -> {ids[5]} "{" ".join(long_text.split())[:97].rstrip()}..."] re long',
        ]
        assert [m.text for m in msgs][:5] == [
            "start",
            "answer",
            "re answer",
            "re gone",
            "re unknown",
        ]
        assert [m.reply_to for m in msgs] == [
            "",
            ids[0],
            ids[1],
            "",
            "",
            "",
            ids[5],
        ]
        assert core.read("p1", "k1", limit=2) == (
            f"[{ids[5]}] agent: "
            + long_text.replace("\n", "\n  ")
            + f"\n[{ids[6]} -> {ids[5]}] user: re long"
        )

        # SessionActions.post forwards reply_to and uses the target's ext_id.
        session = router.session("sess-1")
        assert session is not None
        assert is_msg_id(session.post("again", after=ids[6], reply_to=ids[2]), 8)
        assert adapter.reply_tos[-1] == "u3"
        # A target without a stored platform ext_id fails loudly instead of faking a reply.
        with pytest.raises(ValueError, match="cannot be replied to"):
            core.post("p1", "k1", "legacy", reply_to=ids[6])
        assert len(core.list_messages("p1", "k1")) == 8


def test_reply_post_validation(tmp_path: Path) -> None:
    adapter = RecordingAdapter(supports_reply=True, supports_files=False)
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hello")
        with pytest.raises(ValueError, match="Unknown message id"):
            core.post("p1", "k1", "x", reply_to="m-9")
        with pytest.raises(ValueError, match="non-empty"):
            core.post("p1", "k1", "x", reply_to="")
        with pytest.raises(TypeError, match="reply_to must be a string"):
            core.post("p1", "k1", "x", reply_to=cast(Any, 5))
        assert adapter.messages == []
        assert len(core.list_messages("p1", "k1")) == 1


def test_reply_prompt_survives_cold_rebuild(tmp_path: Path) -> None:
    adapter = RecordingAdapter(supports_reply=True, supports_files=False)
    fail = {"armed": False}

    def on_turn(sid: str, _prompt: str, _env: Mapping[str, str]) -> None:
        if fail["armed"] and sid == "sess-1":
            fail["armed"] = False
            raise SessionInvalidError("gone")

    runtime = MockRuntime(on_turn=on_turn)
    with chat(tmp_path, adapter, runtime) as (core, router):
        router.on_message("p1", "k1", "first", ext_id="u1")
        fail["armed"] = True
        router.on_message("p1", "k1", "second", ext_id="u2", reply_to_ext_id="u1")
        msgs = core.list_messages("p1", "k1")
    assert runtime.calls[2][1].endswith(
        f"Recent messages:\n[{msgs[0].id}] user: first\n\n"
        f'[{msgs[1].id} -> {msgs[0].id} "first"] second'
    )


def test_post_files_requires_adapter_support(tmp_path: Path) -> None:
    attachment = tmp_path / "a.txt"
    attachment.write_text("data")
    adapter = MockAdapter()
    with chat(tmp_path, adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hi")
        with pytest.raises(ValueError, match="does not support file attachments"):
            core.post("p1", "k1", "x", files=[str(attachment)])
        # A minimal 3-argument adapter still receives text-only posts.
        assert is_msg_id(core.post("p1", "k1", "text only"), 2)
        assert [m.text for m in adapter.messages] == ["text only"]


def test_post_files_opens_regular_files_and_logs_basenames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files_dir = tmp_path / "files"
    real_sub = tmp_path / "real" / "sub"
    other = files_dir / "other"
    real_sub.mkdir(parents=True)
    other.mkdir(parents=True)
    for name in ("a.txt", "b.png"):
        (files_dir / name).write_text(name)
    (tmp_path / "real" / "target.txt").write_text("real")
    (other / "target.txt").write_text("wrong")
    (other / "link").symlink_to(real_sub)
    monkeypatch.chdir(files_dir)
    adapter = RecordingAdapter(supports_reply=False, supports_files=True)
    with chat(tmp_path / "data", adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hi")
        m1_id = core.list_messages("p1", "k1")[0].id
        m2_id = core.post("p1", "k1", files=["a.txt"], author_id="sess-1")
        assert is_msg_id(m2_id, 2)
        session = router.session("sess-1")
        assert session is not None
        m3_id = session.post("line 1\nline 2", after=m1_id, files=["a.txt", "b.png"])
        assert is_msg_id(m3_id, 3)
        m4_id = core.post("p1", "k1", files=["other/link/../target.txt"])
        assert is_msg_id(m4_id, 4)
        m5_id = core.post("p1", "k1", "no files")
        assert is_msg_id(m5_id, 5)
        core.edit("p1", "k1", m2_id, "caption")

        assert adapter.files == [
            (("a.txt", b"a.txt"),),
            (("a.txt", b"a.txt"), ("b.png", b"b.png")),
            (("target.txt", b"real"),),
            (),
        ]
        assert [m.text for m in adapter.messages] == [
            "caption",
            "line 1\nline 2",
            "",
            "no files",
        ]
        assert [m.files for m in core.list_messages("p1", "k1")] == [
            (),
            ("a.txt",),
            ("a.txt", "b.png"),
            ("target.txt",),
            (),
        ]
        assert core.read("p1", "k1") == (
            f"[{m1_id}] user: hi\n"
            f"[{m2_id}] agent: caption\n  [attachment] a.txt\n"
            f"[{m3_id}] agent: line 1\n  line 2\n  [attachment] a.txt\n"
            "  [attachment] b.png\n"
            f"[{m4_id}] agent: [attachment] target.txt\n"
            f"[{m5_id}] agent: no files"
        )


def test_post_files_rejects_invalid_paths(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    adapter = RecordingAdapter(supports_reply=False, supports_files=True)
    with chat(tmp_path / "data", adapter, MockRuntime()) as (core, router):
        router.on_message("p1", "k1", "hi")
        for path, match in (
            (tmp_path / "missing.txt", "No such file"),
            (tmp_path, "not a regular file"),
            (fifo, "not a regular file"),
        ):
            with pytest.raises(ValueError, match=match):
                core.post("p1", "k1", files=[str(path)])
        with pytest.raises(ValueError, match="non-empty"):
            core.post("p1", "k1", files=[""])
        for bad in ("a.txt", [3], None):
            with pytest.raises(TypeError, match="files must be"):
                core.post("p1", "k1", files=cast(Any, bad))
        assert adapter.messages == []
        assert len(core.list_messages("p1", "k1")) == 1


def test_post_reply_with_files_and_replying_to_file_only_message(
    tmp_path: Path,
) -> None:
    attachment = tmp_path / "plot.png"
    attachment.write_bytes(b"png")
    adapter = RecordingAdapter(supports_reply=True, supports_files=True)
    runtime = MockRuntime()
    with chat(tmp_path / "data", adapter, runtime) as (core, router):
        router.on_message("p1", "k1", "show plot", ext_id="u1")
        m1_id = core.list_messages("p1", "k1")[0].id
        own = {"author_id": "sess-1"}
        m2_id = core.post(
            "p1", "k1", " \n ", reply_to=m1_id, files=[str(attachment)], **own
        )
        assert is_msg_id(m2_id, 2)
        router.on_message(
            "p1",
            "k1",
            "looks good",
            ext_id="u2",
            reply_to_ext_id=adapter.messages[0].msg_id,
        )
        m3_id = core.list_messages("p1", "k1")[-1].id
        m4_id = core.post("p1", "k1", "see chart", files=[str(attachment)], **own)
        assert is_msg_id(m4_id, 4)
        router.on_message(
            "p1",
            "k1",
            "nice",
            ext_id="u3",
            reply_to_ext_id=adapter.messages[1].msg_id,
        )
        m5_id = core.list_messages("p1", "k1")[-1].id
        with attachment.open("rb") as fh:
            with pytest.raises(ValueError, match="more than once"):
                core.post("p1", "k1", files=[("a.png", fh), ("b.png", fh)])
            with pytest.raises(ValueError, match="Invalid attachment name"):
                core.post("p1", "k1", files=[("bad\udc80.png", fh)])
        assert list(zip(adapter.reply_tos, adapter.files, strict=True)) == [
            ("u1", (("plot.png", b"png"),)),
            (None, (("plot.png", b"png"),)),
        ]
        assert (
            runtime.calls[1][1]
            == f'[{m3_id} -> {m2_id} "[attachment] plot.png"] looks good'
        )
        assert (
            runtime.calls[2][1]
            == f'[{m5_id} -> {m4_id} "see chart [attachment] plot.png"] nice'
        )
