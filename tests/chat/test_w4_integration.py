"""Cross-lane W4 integration tests: Discord->Core PartialDelivery and open_t3_stack barrier."""

from __future__ import annotations

import shutil
import tempfile
import threading
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from support.cli import run_t3_cli
from support.discord_harness import HTTPError, running
from support.t3_server import (
    FAILED_NOTICE,
    SYNCED,
    FakeT3,
    make_t3_runtime,
    shell_snapshot,
    shell_thread,
    shell_updated,
)

from agentkit.chat import DeliveryUnknown, PartialDelivery, t3code
from agentkit.chat._app import open_t3_stack
from agentkit.chat.t3code import T3FailureWatcher
from agentkit.chat.testing import RecordingAdapter


def test_discord_to_core_partial_delivery_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DiscordAdapter chunk failures persist exact surviving ext_ids in Core and recover on retry."""
    three = ("a" * 1900 + "\n") * 3
    with running(tmp_path) as h:
        h.deliver(h.message("topic", mention=True))
        (thread,) = h.client.created
        project, key = h.project(), str(thread.id)

        # 1. Partial send (chunk 2 definite 403): Core records surviving chunks 0..1; edit shrinks cleanly.
        thread.send_errors = [None, None, HTTPError(403)]
        with pytest.raises(PartialDelivery) as send_exc:
            h.core.post(project, key, three)
        sent_ids = [m.id for m in thread.sent]
        assert len(sent_ids) == 2
        assert send_exc.value.ext_id == f"{sent_ids[0]},{sent_ids[1]}"
        rec_msg, rec_ext = h.core.list_message_records(project, key)[-1]
        assert rec_ext == f"{sent_ids[0]},{sent_ids[1]}"

        thread.edits.clear()
        thread.deletes.clear()
        h.core.edit(project, key, rec_msg.id, "shortened")
        assert thread.edits == [(sent_ids[0], "shortened")]
        assert thread.deletes == [sent_ids[1]]
        assert h.core.list_message_records(project, key)[-1][1] == str(sent_ids[0])

        # 2. Partial shrink edit (drop chunk 2 definite 403): Core persists surviving IDs; retry finishes.
        thread.sent.clear()
        multi_id = h.core.post(project, key, three)
        m_ids = [m.id for m in thread.sent]
        assert len(m_ids) == 3
        thread.edits.clear()
        thread.deletes.clear()
        thread.delete_errors[m_ids[2]] = HTTPError(403)
        with pytest.raises(PartialDelivery) as shrink_exc:
            h.core.edit(project, key, multi_id, "compact")
        assert shrink_exc.value.ext_id == f"{m_ids[0]},{m_ids[2]}"
        assert (
            h.core.list_message_records(project, key)[-1][1] == f"{m_ids[0]},{m_ids[2]}"
        )

        thread.delete_errors.clear()
        thread.edits.clear()
        thread.deletes.clear()
        h.core.edit(project, key, multi_id, "compact")
        assert thread.edits == [(m_ids[0], "compact")]
        assert thread.deletes == [m_ids[2]]
        assert h.core.list_message_records(project, key)[-1][1] == str(m_ids[0])

        # 3. Partial tail-append with rollback failure persists original + overflow IDs in Core.
        thread.sent.clear()
        tail_id = h.core.post(project, key, "initial")
        (orig_id,) = [m.id for m in thread.sent]
        thread.messages.append(SimpleNamespace(id=orig_id, is_system=lambda: False))
        thread.sent.clear()
        thread.edits.clear()
        thread.deletes.clear()
        orig_partial = thread.get_partial_message

        def fail_edit_and_rollback(mid: int) -> Any:
            if mid != orig_id:
                thread.delete_errors[mid] = HTTPError(403)
            return orig_partial(mid)

        thread.edit_errors[orig_id] = HTTPError(400)
        monkeypatch.setattr(thread, "get_partial_message", fail_edit_and_rollback)
        stored = h.core.find_thread_by_key(project, key)
        assert stored is not None
        with pytest.raises(PartialDelivery) as append_exc:
            h.core.edit_last_by_id(project, stored.id, three)
        extra_ids = [m.id for m in thread.sent]
        expected_ext = f"{orig_id},{extra_ids[0]},{extra_ids[1]}"
        assert append_exc.value.ext_id == expected_ext
        assert h.core.list_message_records(project, key)[-1][1] == expected_ext

        # 4. Uncertain 500 on delete keeps remaining chunk live in Core; retry deletes & tombstones.
        monkeypatch.setattr(thread, "get_partial_message", orig_partial)
        thread.edit_errors.clear()
        thread.delete_errors.clear()
        thread.deletes.clear()
        thread.delete_errors[extra_ids[0]] = HTTPError(404)
        thread.delete_errors[extra_ids[1]] = HTTPError(500)
        with pytest.raises(DeliveryUnknown) as del_exc:
            h.core.delete(project, key, tail_id)
        assert del_exc.value.visible_ext_id == str(extra_ids[1])
        assert thread.deletes == [orig_id]
        assert h.core.list_message_records(project, key)[-1][1] == str(extra_ids[1])

        thread.delete_errors.clear()
        thread.deletes.clear()
        h.core.delete(project, key, tail_id)
        assert thread.deletes == [extra_ids[1]]
        assert tail_id not in {m.id for m in h.core.list_messages(project, key)}


def test_open_t3_stack_end_to_end_close_barrier_and_unwind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """open_t3_stack coordinates Core, Router, T3Bridge, and T3FailureWatcher through close."""
    in_notify = threading.Event()
    release_notify = threading.Event()
    fake = FakeT3()
    sock_dir = Path(tempfile.mkdtemp(prefix="acw4-"))
    sock_path = sock_dir / "bridge.sock"

    def slow_notify(_project: str, _key: str, _text: str) -> None:
        in_notify.set()
        assert release_notify.wait(timeout=10.0)

    adapter = RecordingAdapter(on_notify=slow_notify)
    try:
        monkeypatch.setattr(
            t3code,
            "T3FailureWatcher",
            partial(T3FailureWatcher, settle_delay=0.05, reconnect_delays=(0.0,)),
        )
        runtime = make_t3_runtime(fake, system_prompt="Use post --after <msg_id>.")
        stack_cm = open_t3_stack(
            data_dir=tmp_path / "data",
            adapter=adapter,
            runtime=runtime,
            socket_path=sock_path,
            system_prompt="Use post --after <msg_id>.",
        )
        handles = stack_cm.__enter__()
        closed = False
        try:
            handles.router.on_message("p1", "k1", "hello")
            sid = fake.commands("thread.create")[0]["threadId"]
            assert sock_path.is_socket()

            listed = run_t3_cli(["--socket", str(sock_path), "list"], thread_id=sid)
            assert listed.returncode == 0, listed.stderr
            assert "key=k1" in listed.stdout

            # Wait for T3FailureWatcher shell connection, then trigger a failure notice.
            fake.wait_for(lambda: len(fake.shell_payloads) == 1)
            fake.shell_send(shell_snapshot(1), SYNCED)
            fake.shell_send(
                shell_updated(shell_thread(sid, run="r1", lastError="boom"), 2)
            )
            assert in_notify.wait(timeout=10.0)

            # Exiting open_t3_stack must block until the in-flight notify completes.
            close_done = threading.Event()
            close_ok = threading.Event()

            def close_stack() -> None:
                try:
                    stack_cm.__exit__(None, None, None)
                    close_ok.set()
                finally:
                    close_done.set()

            closer = threading.Thread(target=close_stack)
            closer.start()
            assert not close_done.wait(timeout=0.1)

            release_notify.set()
            closer.join(timeout=10.0)
            assert close_done.is_set()
            assert close_ok.is_set()
            closed = True

            assert adapter.notices == [("p1", "k1", FAILED_NOTICE)]
            assert not sock_path.exists()
            with pytest.raises(RuntimeError, match="Router is closed"):
                handles.router.notify_session(sid, "late")
            with pytest.raises(RuntimeError, match="Core is closed"):
                handles.core.list_threads("p1")
            assert len(adapter.notices) == 1
        finally:
            release_notify.set()
            if not closed:
                stack_cm.__exit__(None, None, None)
    finally:
        fake.close()
        shutil.rmtree(sock_dir, ignore_errors=True)
