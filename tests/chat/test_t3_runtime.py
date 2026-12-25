"""Tests for `T3Runtime` session creation, prompt delivery, tags, and cold rebuild."""

from __future__ import annotations

import contextlib
import logging
import shutil
import tempfile
import urllib.parse
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from support.chat import chat, wait_until
from support.t3_server import (
    DISPATCH_TAG,
    PROJECTION_TAG,
    TICKET_PATH,
    FakeT3,
    make_t3_runtime,
)

from agentkit.chat import Core, MockAdapter, Router, SessionInvalidError
from agentkit.chat.t3code import T3Runtime, t3_system_prompt


@pytest.fixture
def fake() -> Iterator[FakeT3]:
    server = FakeT3()
    yield server
    server.close()


@pytest.fixture
def sock_dir() -> Iterator[Path]:
    # Short path under TMPDIR keeps AF_UNIX socket paths below the OS limit.
    path = Path(tempfile.mkdtemp(prefix="act3-"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def test_core_turns_create_t3_thread_and_dispatch_and_return(
    fake: FakeT3, tmp_path: Path
) -> None:
    runtime = make_t3_runtime(fake)
    with chat(tmp_path, MockAdapter(), runtime, system_prompt="SYS") as (core, router):
        router.on_message("p1", "k1", "hello")
        router.on_message("p1", "k1", "again")
        msgs = core.list_messages("p1", "k1")

        (create,) = fake.commands("thread.create")
        thread_id = create["threadId"]
        assert router.session(thread_id) is not None

    assert create == {
        "type": "thread.create",
        "commandId": create["commandId"],
        "threadId": thread_id,
        "projectId": "proj-1",
        "title": f"agentkit-chat {thread_id[:8]}",
        "modelSelection": {
            "instanceId": "codex",
            "model": "gpt-5-codex",
            "options": [
                {"id": "reasoningEffort", "value": "high"},
                {"id": "fastMode", "value": False},
            ],
        },
        "runtimeMode": "full-access",
        "interactionMode": "default",
        "branch": None,
        "worktreePath": None,
        "createdBy": "user",
        "creationSource": "web",
    }
    dispatches = fake.commands("message.dispatch")
    assert [item["text"] for item in dispatches] == [
        f"SYS\n\n[{msgs[0].id}] hello",
        f"[{msgs[1].id}] again",
    ]
    for item in dispatches:
        assert item["threadId"] == thread_id
        assert item["deliveryIntent"] == "auto"
        assert item["dispatchMode"] == {"type": "start_immediately"}
        assert item["attachments"] == []
        assert (item["createdBy"], item["creationSource"]) == ("user", "web")
    assert [tag for tag, _ in fake.requests] == [
        DISPATCH_TAG,
        PROJECTION_TAG,
        DISPATCH_TAG,
        PROJECTION_TAG,
        DISPATCH_TAG,
    ]
    assert fake.pongs == [{"_tag": "Pong"}] * 5
    ticket = urllib.parse.quote(fake.ticket, safe="")
    assert fake.ws_paths == [f"/ws?orchestrationProtocol=2&wsTicket={ticket}"] * 3
    assert fake.http_requests == [(TICKET_PATH, "Bearer secret")] * 3


def test_base_url_path_prefix_reaches_ticket_and_ws_routes(fake: FakeT3) -> None:
    make_t3_runtime(fake, base_path="/t3").start("")

    assert fake.http_requests == [(f"/t3{TICKET_PATH}", "Bearer secret")]
    assert fake.ws_paths[0].startswith("/t3/ws?orchestrationProtocol=2&")


def test_failed_first_dispatch_keeps_system_prompt_for_retry(fake: FakeT3) -> None:
    runtime = make_t3_runtime(fake)
    thread_id = runtime.start("SYS")
    fake.failures[DISPATCH_TAG] = [
        {
            "_tag": "OrchestrationV2DispatchCommandError",
            "commandId": "c-1",
            "commandType": "message.dispatch",
            "message": "Provider is busy",
        }
    ]

    with pytest.raises(RuntimeError, match="Provider is busy") as excinfo:
        runtime.turn(thread_id, "first", {})
    assert not isinstance(excinfo.value, SessionInvalidError)
    runtime.turn(thread_id, "first", {})
    runtime.turn(thread_id, "second", {})

    assert [item["text"] for item in fake.commands("message.dispatch")] == [
        "SYS\n\nfirst",
        "SYS\n\nfirst",
        "second",
    ]


def test_restarted_runtime_delivers_system_prompt_until_t3_has_messages(
    fake: FakeT3, tmp_path: Path
) -> None:
    def host() -> contextlib.AbstractContextManager[tuple[Core, Router]]:
        runtime = make_t3_runtime(fake, system_prompt="SYS")
        return chat(tmp_path, MockAdapter(), runtime, system_prompt="SYS")

    fake.failures[PROJECTION_TAG] = [
        {"_tag": "EnvironmentAuthorizationError", "message": "Not allowed"}
    ]
    with host() as (_, router), pytest.raises(RuntimeError, match="Not allowed"):
        router.on_message("p1", "k1", "hello")
    assert fake.commands("message.dispatch") == []

    with host() as (core, router):
        # Spec A6 restart recovery delivers the undelivered first message with SYS.
        wait_until(
            lambda: (
                len(fake.commands("message.dispatch")) == 1
                and not router.snapshot().active_sessions
            )
        )
        router.on_message("p1", "k1", "hello again")
        router.on_message("p1", "k1", "more")
        msgs = core.list_messages("p1", "k1")

    assert len(fake.commands("thread.create")) == 1
    assert [item["text"] for item in fake.commands("message.dispatch")] == [
        f"SYS\n\n[{msgs[0].id}] hello",
        f"[{msgs[1].id}] hello again",
        f"[{msgs[2].id}] more",
    ]


def test_pending_prompt_is_skipped_when_t3_thread_has_messages(fake: FakeT3) -> None:
    runtime = make_t3_runtime(fake, system_prompt="RUNTIME")
    thread_id = runtime.start("SYS")
    fake.messages[thread_id] = [{"id": "m-0", "text": "typed in T3"}]

    runtime.turn(thread_id, "hi", {})

    assert [item["text"] for item in fake.commands("message.dispatch")] == ["hi"]


@pytest.mark.parametrize(
    "invalidate",
    ["missing", "not-found-tag", "deleted", "archived", "deleted-at-dispatch"],
)
def test_invalid_t3_thread_triggers_core_cold_rebuild(
    fake: FakeT3, tmp_path: Path, invalidate: str
) -> None:
    runtime = make_t3_runtime(fake)
    with chat(tmp_path, MockAdapter(), runtime, system_prompt="SYS") as (core, router):
        router.on_message("p1", "k1", "hello")
        old_id = fake.commands("thread.create")[0]["threadId"]
        if invalidate == "missing":
            del fake.threads[old_id]
        elif invalidate == "not-found-tag":
            fake.failures[PROJECTION_TAG] = [
                {
                    "_tag": "OrchestrationV2GetThreadProjectionError",
                    "threadId": old_id,
                    "message": f"Failed to load orchestration V2 thread {old_id}",
                    "cause": {
                        "name": "ThreadManagementThreadNotFoundError",
                        "message": f"Thread {old_id} was not found in project p.",
                    },
                }
            ]
        elif invalidate == "deleted":
            fake.threads[old_id]["deletedAt"] = "2026-11-29T00:00:00.000Z"
        elif invalidate == "archived":
            fake.threads[old_id]["archivedAt"] = "2026-11-29T00:00:00.000Z"
        else:
            fake.failures[DISPATCH_TAG] = [
                {
                    "_tag": "OrchestrationV2DispatchCommandError",
                    "commandId": "c-1",
                    "commandType": "message.dispatch",
                    "message": "Failed to dispatch orchestration V2 command",
                    "cause": {
                        "name": "OrchestratorCommandRejectedError",
                        "message": "Command rejected",
                        "cause": f"Thread {old_id} is deleted.",
                    },
                }
            ]

        router.on_message("p1", "k1", "after reset")
        msgs = core.list_messages("p1", "k1")

        creates = fake.commands("thread.create")
        assert len(creates) == 2
        new_id = creates[1]["threadId"]
        rebuild = fake.commands("message.dispatch")[-1]
        assert rebuild["threadId"] == new_id
        assert rebuild["text"].startswith("SYS\n\n[Session rebuilt after reset.")
        assert f"Recent messages:\n[{msgs[0].id}] user: hello" in rebuild["text"]
        assert rebuild["text"].endswith(f"\n\n[{msgs[1].id}] after reset")
        assert router.session(new_id) is not None
        assert router.session(old_id) is None


def test_start_tags_new_thread_on_create_connection(fake: FakeT3) -> None:
    thread_id = make_t3_runtime(fake, tags=(" alpha ", "beta", "alpha")).start("")

    assert [payload["type"] for _, payload in fake.requests] == [
        "thread.create",
        "thread.tag.set",
        "thread.tag.set",
    ]
    tag_sets = fake.commands("thread.tag.set")
    assert [(item["threadId"], item["tag"], item["tagged"]) for item in tag_sets] == [
        (thread_id, "alpha", True),
        (thread_id, "beta", True),
    ]
    assert len({item["commandId"] for item in tag_sets}) == 2
    assert len(fake.ws_paths) == 1


def test_start_retries_tagging_with_same_ids(fake: FakeT3) -> None:
    runtime = make_t3_runtime(fake, tags=("alpha", "beta"))
    fake.actions[DISPATCH_TAG] = ["ok", "ok", "drop"]

    thread_id = runtime.start("")

    creates = fake.commands("thread.create")
    tag_sets = fake.commands("thread.tag.set")
    assert len(creates) == 1
    assert [item["tag"] for item in tag_sets] == ["alpha", "beta", "beta"]
    assert tag_sets[1] == tag_sets[2]
    assert creates[0]["threadId"] == tag_sets[1]["threadId"] == thread_id
    assert list(fake.threads) == [thread_id]
    assert len(fake.ws_paths) == 2


def test_start_keeps_created_thread_when_tagging_fails(
    fake: FakeT3, caplog: pytest.LogCaptureFixture
) -> None:
    runtime = make_t3_runtime(fake, tags=("alpha",))
    fake.actions[DISPATCH_TAG] = ["ok", "defect"]

    with caplog.at_level(logging.WARNING, logger="agentkit.chat.t3code"):
        thread_id = runtime.start("SYS")

    assert list(fake.threads) == [thread_id]
    assert f"T3 thread {thread_id} created, but setting tags failed" in caplog.text
    runtime.turn(thread_id, "hi", {})
    assert fake.messages[thread_id][0]["text"] == "SYS\n\nhi"


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"base_url": "ftp://127.0.0.1"}, ValueError),
        ({"base_url": "http://"}, ValueError),
        ({"base_url": "http://127.0.0.1/?x=1"}, ValueError),
        ({"base_url": 5}, TypeError),
        ({"project_id": ""}, ValueError),
        ({"provider": ""}, ValueError),
        ({"model": None}, TypeError),
        ({"token": 5}, TypeError),
        ({"runtime_mode": None}, TypeError),
        ({"timeout": 0}, ValueError),
        ({"timeout": float("nan")}, ValueError),
        ({"timeout": float("inf")}, ValueError),
        ({"timeout": True}, ValueError),
        ({"retry_delays": (1.0, -1.0)}, ValueError),
        ({"retry_delays": (float("nan"),)}, ValueError),
        ({"retry_delays": (float("inf"),)}, ValueError),
        ({"retry_delays": (True,)}, ValueError),
        ({"tags": "alpha"}, TypeError),
        ({"tags": {"alpha"}}, TypeError),
        ({"tags": ("alpha", 5)}, TypeError),
        ({"tags": ("",)}, ValueError),
        ({"tags": ("   ",)}, ValueError),
        ({"tags": ("\ufeff",)}, ValueError),
        ({"tags": ("x" * 65,)}, ValueError),
        ({"tags": ("😀" * 33,)}, ValueError),
        ({"tags": ("a\nb",)}, ValueError),
        ({"tags": ("a\x00b",)}, ValueError),
        ({"tags": ("\u0085a",)}, ValueError),
    ],
)
def test_runtime_rejects_invalid_config(
    overrides: dict[str, Any], error: type[Exception]
) -> None:
    kwargs: dict[str, Any] = {
        "base_url": "http://127.0.0.1:1",
        "project_id": "proj-1",
        "provider": "codex",
        "model": "gpt-5-codex",
    }
    kwargs.update(overrides)
    with pytest.raises(error):
        T3Runtime(**kwargs)


def test_runtime_system_prompt_overrides_core_default_on_first_turn(
    fake: FakeT3, tmp_path: Path, sock_dir: Path
) -> None:
    sock = sock_dir / "bridge.sock"
    prompt = t3_system_prompt(sock)
    with chat(tmp_path, MockAdapter(), make_t3_runtime(fake, system_prompt=prompt)) as (
        core,
        router,
    ):
        router.on_message("p1", "k1", "hello")
        router.on_message("p1", "k1", "next")
        msgs = core.list_messages("p1", "k1")

    dispatches = fake.commands("message.dispatch")
    assert dispatches[0]["text"] == f"{prompt}\n\n[{msgs[0].id}] hello"
    assert dispatches[1]["text"] == f"[{msgs[1].id}] next"


def test_attach_only_runtime_turns_bound_threads_and_refuses_start(
    fake: FakeT3, tmp_path: Path
) -> None:
    fake.threads["t3-a"] = {"id": "t3-a", "deletedAt": None, "archivedAt": None}
    runtime = T3Runtime(base_url=fake.base_url, token="secret", retry_delays=())
    with chat(tmp_path, MockAdapter(), runtime) as (core, router):
        router.bind_thread("p1", "k1", "t3-a")
        router.on_message("p1", "k1", "hello")
        m1_id = core.list_messages("p1", "k1")[0].id
        with pytest.raises(RuntimeError, match="cannot start new threads"):
            router.on_message("p1", "k2", "new")

    assert fake.commands("thread.create") == []
    dispatches = fake.commands("message.dispatch")
    assert [(item["threadId"], item["text"]) for item in dispatches] == [
        ("t3-a", f"[{m1_id}] hello")
    ]
    with pytest.raises(TypeError):
        T3Runtime(base_url=fake.base_url, model=cast(Any, None))
