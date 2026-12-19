"""Tests for in-place edit prompts, `edit --last`, repost guard, and Discord tail growth."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import discord
import pytest
from support.chat import chat, last_prompt_id
from support.cli import run_cli, run_t3_cli
from support.discord_harness import running

from agentkit.chat import (
    DuplicateRepostError,
    MockAdapter,
    MockRuntime,
    PostConflict,
    SessionInvalidError,
)
from agentkit.chat._cli import build_parser
from agentkit.chat._prompts import (
    DEFAULT_SYSTEM_PROMPT,
    discord_system_prompt,
    t3_reply_hint,
    t3_system_prompt,
)
from agentkit.chat.t3code import T3Bridge
from agentkit.chat.t3code import t3_reply_hint as t3_reexport_reply_hint
from agentkit.chat.t3code import t3_system_prompt as t3_reexport_system_prompt
from agentkit.chat.testing import RecordingAdapter

EN_DRAFT = (
    "Deployment status for the payment service after running the integration suite: "
    "all twelve database migrations applied cleanly, the worker pool drained pending "
    "jobs without timeouts, and the canary node passed every health check."
)
EN_REVISED = (
    "Deployment status for the payment service after running the integration suite: "
    "all twelve database migrations applied cleanly, the worker pool drained pending "
    "jobs without timeouts, and the canary node passed every health check. "
    "Correction: rollout percentage is 25%."
)
ZH_DRAFT = (
    "目前测试结果汇总如下：数据库迁移脚本已经全部执行完成，队列消费进程正常退出且没有遗留任务，"
    "灰度节点的健康检查和延迟指标也都达标，接下来准备切全量流量。"
)
ZH_REVISED = (
    "目前测试结果汇总如下：数据库迁移脚本已经全部执行完成，队列消费进程正常退出且没有遗留任务，"
    "灰度节点的健康检查和延迟指标也都达标，修正一下灰度比例是 25%，接下来准备切全量流量。"
)


def test_prompts_present_edit_beside_post_and_consistent_view_rule(
    tmp_path: Path,
) -> None:
    sock = tmp_path / "b.sock"
    assert t3_reexport_system_prompt is t3_system_prompt
    assert t3_reexport_reply_hint is t3_reply_hint
    discord_prompt = discord_system_prompt(sock)
    for prompt in (
        DEFAULT_SYSTEM_PROMPT,
        t3_system_prompt(sock),
        t3_system_prompt(
            sock, supports_reply=True, supports_files=True, supports_open_thread=True
        ),
        t3_reply_hint(sock),
        discord_prompt,
    ):
        assert "edit <msg_id|--last> - <<'MSG'" in prompt
        assert "consistent, current view" in prompt
        assert "Fix older messages in place too." in prompt
        lower = prompt.lower()
        assert "notif" not in lower
        assert "short new message" not in lower
        assert "only a new message" not in lower
    assert "mention a user with `<@user_id>`" in discord_prompt
    assert "link a thread with `<#thread_key>`" in discord_prompt
    assert (
        "`open-thread` works in text and announcement channels only." in discord_prompt
    )


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["edit", "m-1", "--thread", "k1", "-"], (False, "m-1", "-", "k1", None)),
        (
            ["edit", "m-1", "--thread", "k1", "-", "--channel", "p1"],
            (False, "m-1", "-", "k1", "p1"),
        ),
        (["edit", "--thread", "k1", "m-1", "-"], (False, "m-1", "-", "k1", None)),
        (["edit", "--last", "--thread", "k1", "-"], (True, "-", None, "k1", None)),
        (["edit", "--thread", "k1", "--last", "-"], (True, "-", None, "k1", None)),
        (
            ["edit", "m-1", "--thread", "k1", "--", "--not-a-flag"],
            (False, "m-1", "--not-a-flag", "k1", None),
        ),
        (
            ["edit", "--last", "--", "--not-a-flag"],
            (True, "--not-a-flag", None, None, None),
        ),
    ],
)
def test_cli_edit_parser_allows_interleaved_options(
    argv: list[str],
    expected: tuple[bool, str | None, str | None, str | None, str | None],
) -> None:
    ns = build_parser().parse_args(argv)
    assert (ns.last, ns.msg_id, ns.text, ns.thread, ns.channel) == expected


def test_edit_last_cli_session_isolation_and_cold_rebuild(tmp_path: Path) -> None:
    adapter = MockAdapter()
    stale: set[str] = set()
    rebuild_checks: list[tuple[int, str, int, str]] = []
    sock_ref: list[str] = []

    def wrapped_turn(sid: str, prompt: str, env: Any) -> None:
        if sid in stale:
            stale.remove(sid)
            raise SessionInvalidError("expired")
        if "[Session rebuilt after reset." in prompt:
            repost = run_t3_cli(
                [
                    "--socket",
                    sock_ref[0],
                    "post",
                    "--after",
                    last_prompt_id(prompt),
                    "-",
                ],
                thread_id=sid,
                stdin_text=EN_REVISED,
            )
            edited = run_t3_cli(
                ["--socket", sock_ref[0], "edit", "--last", "-"],
                thread_id=sid,
                stdin_text="rebuilt-in-turn",
            )
            rebuild_checks.append(
                (
                    repost.returncode,
                    repost.stderr,
                    edited.returncode,
                    edited.stdout.strip(),
                )
            )

    runtime = MockRuntime(on_turn=wrapped_turn)
    with tempfile.TemporaryDirectory(prefix="ac-last-") as sock_dir:
        sock = str(Path(sock_dir) / "bridge.sock")
        sock_ref.append(sock)
        with (
            chat(tmp_path, adapter, runtime) as (core, router),
            T3Bridge(router, socket_path=sock),
        ):

            def t3(
                sid: str, *args: str, stdin: str | None = None
            ) -> tuple[int, str, str]:
                res = run_t3_cli(
                    ["--socket", sock, *args], thread_id=sid, stdin_text=stdin
                )
                return res.returncode, res.stdout, res.stderr

            router.on_message("p1", "k1", "hello")
            (hello,) = core.list_messages("p1", "k1")
            assert t3("sess-1", "edit", "--last", "nothing yet")[0] == 1

            me = router.session("sess-1")
            assert me is not None
            mine = me.post("v1", after=hello.id)
            router.subscribe("peer-1", "k1")
            peer = router.session("peer-1")
            assert peer is not None
            theirs = peer.post("peer note", after=mine)

            assert t3("sess-1", "edit", "--last", "-", stdin="v2") == (
                0,
                f"{mine}\n",
                "",
            )
            # Explicit id with interleaved --thread works end-to-end too.
            assert t3(
                "sess-1", "edit", mine, "--thread", "k1", "-", stdin=EN_DRAFT
            ) == (
                0,
                f"{mine}\n",
                "",
            )
            texts = {m.id: m.text for m in core.list_messages("p1", "k1")}
            assert (texts[mine], texts[theirs]) == (EN_DRAFT, "peer note")

            # Usage errors for bad flag/arg combinations return exit 2.
            for bad in (("--last",), (mine, "x", "--last"), (mine,)):
                assert t3("sess-1", "edit", *bad)[0] == 2

            # Multi-subscriber cold rebuild: during the rebuild turn itself (while
            # pending replacement is active), the repost guard catches repeats of
            # old's post and `edit --last` edits old's post, not the peer's post.
            stale.add("sess-1")
            router.on_message("p1", "k1", "follow up")
            assert len(rebuild_checks) == 1
            repost_code, repost_err, edit_code, edited_id = rebuild_checks[0]
            assert repost_code == 1 and "--force-no-edit" in repost_err
            assert (edit_code, edited_id) == (0, mine)
            texts = {m.id: m.text for m in core.list_messages("p1", "k1")}
            assert (texts[mine], texts[theirs]) == ("rebuilt-in-turn", "peer note")

            t1_id = peer.thread_id
            subs = [s.session_id for s in router.subscribers_of(t1_id)]
            rebuilt_id = next(s for s in subs if s != "peer-1")
            assert rebuilt_id != "sess-1"
            rebuilt = router.session(rebuilt_id)
            assert rebuilt is not None
            assert rebuilt.edit(last=True, text="v4") == mine
            texts = {m.id: m.text for m in core.list_messages("p1", "k1")}
            assert (texts[mine], texts[theirs]) == ("v4", "peer note")

            # Sole-subscriber fallback works even without replacement lineage
            # (for example after a process restart).
            router.unsubscribe("peer-1", "k1")
            router.unsubscribe(rebuilt_id, "k1")
            router.subscribe("fresh-after-restart", "k1")
            fresh = router.session("fresh-after-restart")
            assert fresh is not None
            assert fresh.edit(last=True, text="v5") == theirs
            assert core.list_messages("p1", "k1")[-2].text == "v5"


def test_repost_guard_english_chinese_precedence_and_escapes(tmp_path: Path) -> None:
    adapter = RecordingAdapter(supports_reply=True, supports_files=True)
    attachment = tmp_path / "log.txt"
    attachment.write_text("details", encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="ac-guard-") as sock_dir:
        sock = str(Path(sock_dir) / "bridge.sock")
        with (
            chat(tmp_path, adapter, MockRuntime()) as (core, router),
            T3Bridge(router, socket_path=sock),
        ):
            router.on_message("p1", "k1", "status?", ext_id="u-1")
            (question,) = core.list_messages("p1", "k1")
            me = router.session("sess-1")
            assert me is not None
            en_id = me.post(EN_DRAFT, after=question.id)

            # High-overlap English revision is rejected with --last and --force-no-edit hints.
            with pytest.raises(DuplicateRepostError) as exc_info:
                me.post(EN_REVISED, after=en_id)
            err_text = str(exc_info.value)
            assert en_id in err_text
            assert "edit --last" in err_text
            assert "--force-no-edit" in err_text

            # Short notices, attachments, different --reply-to, and unrelated long posts pass.
            note_id = me.post("Updated the rollout percentage above.", after=en_id)
            file_id = me.post(EN_REVISED, after=note_id, files=[str(attachment)])
            reply_id = me.post(EN_REVISED, after=file_id, reply_to=question.id)
            zh_id = me.post(ZH_DRAFT, after=reply_id)

            # High-overlap Chinese revision is also caught.
            with pytest.raises(DuplicateRepostError, match=zh_id):
                me.post(ZH_REVISED, after=zh_id)

            # Matching an older non-latest message omits `--last` and includes `--thread` when multi-thread.
            router.on_message("p1", "k2", "second thread")
            t1_id = me.thread_id
            router.subscribe("sess-1", "k2")
            with pytest.raises(DuplicateRepostError) as older_exc:
                me.post(EN_REVISED, after=zh_id, thread="k1")
            older_text = str(older_exc.value)
            assert f"--thread {t1_id}" in older_text
            assert "edit --last" not in older_text

            # Unread human messages (PostConflict) take precedence over the repost guard.
            router.on_message("p1", "k1", "hold on")
            with pytest.raises(PostConflict):
                me.post(ZH_REVISED, after=zh_id, thread="k1")

            # `--force-no-edit` via CLI and `force_no_edit=True` via API bypass the guard.
            latest_id = core.list_messages("p1", "k1")[-1].id
            res = run_t3_cli(
                [
                    "--socket",
                    sock,
                    "post",
                    "--thread",
                    "k1",
                    "--after",
                    latest_id,
                    "--force-no-edit",
                    "-",
                ],
                thread_id="sess-1",
                stdin_text=ZH_REVISED,
            )
            assert res.returncode == 0, res.stderr
            assert core.list_messages("p1", "k1")[-1].text == ZH_REVISED
            forced = me.post(
                ZH_REVISED,
                after=res.stdout.strip(),
                thread="k1",
                force_no_edit=True,
            )
            assert core.list_messages("p1", "k1")[-1].id == forced


def test_repost_guard_runs_through_standard_cli(tmp_path: Path) -> None:
    adapter = MockAdapter()
    seen: list[tuple[int, str, str]] = []

    def on_turn(_sid: str, prompt: str, env: Any) -> None:
        res1 = run_cli(["post", "--after", last_prompt_id(prompt), EN_DRAFT], env)
        assert res1.returncode == 0, res1.stderr
        first_id = res1.stdout.strip()
        res2 = run_cli(["post", "--after", first_id, EN_REVISED], env)
        res3 = run_cli(["edit", "--last", EN_REVISED], env)
        assert res3.returncode == 0, res3.stderr
        seen.append((res2.returncode, res2.stderr, res3.stdout.strip()))

    with chat(tmp_path, adapter, MockRuntime(on_turn=on_turn)) as (core, router):
        router.on_message("p1", "k1", "go")
        assert len(seen) == 1
        code, stderr, edited_id = seen[0]
        assert code == 1 and "--force-no-edit" in stderr
        msgs = core.list_messages("p1", "k1")
        assert len(msgs) == 2
        assert (msgs[-1].id, msgs[-1].text) == (edited_id, EN_REVISED)


def test_discord_tail_append_ignores_system_rename_and_guards_files_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)

        msg_id = h.core.post(project, key, "short")
        (first,) = thread.sent
        thread.messages.append(first)
        # Status/title rename system messages must not block tail growth.
        thread.messages.append(
            h.message(
                "renamed", channel=thread, kind=discord.MessageType.channel_name_change
            )
        )

        long_text = ("a" * 1900 + "\n") * 2
        h.core.edit(project, key, msg_id, long_text)
        assert thread.edits == [(first.id, "a" * 1900 + "\n")]
        _, extra = thread.sent
        assert extra.content == "a" * 1900 + "\n"
        record, ext_id = h.core.list_message_records(project, key)[-1]
        assert (record.text, ext_id) == (long_text, f"{first.id},{extra.id}")
        thread.messages.append(extra)

        # Rollback: if editing an existing chunk fails after sending an overflow chunk,
        # the newly sent overflow chunk is deleted and Core stays unchanged.
        orig_partial = thread.get_partial_message

        def fail_first_edit(mid: int) -> Any:
            partial = orig_partial(mid)
            if mid == first.id:

                async def boom(*, content: str) -> None:
                    raise RuntimeError("edit failed")

                partial.edit = boom
            return partial

        monkeypatch.setattr(thread, "get_partial_message", fail_first_edit)
        sent_before = len(thread.sent)
        thread.deletes.clear()
        with pytest.raises(RuntimeError, match="edit failed"):
            h.core.edit(project, key, msg_id, ("b" * 1900 + "\n") * 3)
        assert len(thread.sent) == sent_before + 1
        assert thread.deletes == [thread.sent[-1].id]
        assert h.core.list_message_records(project, key)[-1][1] == ext_id
        monkeypatch.setattr(thread, "get_partial_message", orig_partial)

        # A newer human message in Discord blocks tail growth without mutating Discord.
        thread.messages.append(h.message("human reply", channel=thread))
        thread.edits.clear()
        sent_before = len(thread.sent)
        with pytest.raises(ValueError, match="only the thread's newest message"):
            h.core.edit(project, key, msg_id, ("c" * 1900 + "\n") * 3)
        assert thread.edits == [] and len(thread.sent) == sent_before

        # File-bearing tail posts refuse growth so attachments on the last chunk stay intact.
        attachment = tmp_path / "f.txt"
        attachment.write_bytes(b"ok")
        file_msg = h.core.post(project, key, "caption", files=[str(attachment)])
        thread.messages.append(thread.sent[-1])
        with pytest.raises(ValueError, match="newest text message"):
            h.core.edit(project, key, file_msg, ("d" * 1900 + "\n") * 2)


def test_discord_repost_guard_skips_non_growable_older_message(tmp_path: Path) -> None:
    with running(tmp_path) as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)
        session = h.router.session("sess-1")
        assert session is not None
        first_user = h.core.list_messages(project, key)[0].id

        m1 = session.post(EN_DRAFT, after=first_user)
        m2 = session.post("short follow-up", after=m1)
        # Long (>2000 char) draft overlapping non-tail single-chunk m1 cannot be edited
        # into m1 on Discord, so the guard lets the new post through instead of trapping.
        overflow = EN_DRAFT + "\n" + ("x" * 2100)
        m3 = session.post(overflow, after=m2)
        assert h.core.list_messages(project, key)[-1].id == m3
