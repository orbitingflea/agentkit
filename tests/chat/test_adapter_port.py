"""Unit tests for AdapterPort capability resolution, leak guard, and forwarding."""

from __future__ import annotations

import contextlib
import io
from collections.abc import Generator
from pathlib import Path
from typing import Any, cast

import pytest

from agentkit.chat import Channel, MockAdapter, OutboundLeakError, PartialDelivery
from agentkit.chat._adapter_port import AdapterPort
from agentkit.chat._web_adapter import WebAdapter
from agentkit.chat.testing import RecordingAdapter

_CANARY_TOKEN = "ghp_" + "k9mPqR2vWx7nZb4cDf8hJk3sTy6uLp5qMn0r"
_CANARY_ENV = "HOME=/home/ubuntu\nPATH=/usr/bin:/bin\nUSER=ubuntu\nSHELL=/bin/bash"


class _MinimalAdapter:
    """Bare 2-method Adapter with no optional attributes or kwargs."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, str, str]] = []
        self.edited: list[tuple[str, str, str, str]] = []

    def send(self, project: str, key: str, text: str) -> str:
        self.sent.append((project, key, text))
        return f"ext-{len(self.sent)}"

    def edit(self, project: str, key: str, msg_id: str, text: str) -> str | None:
        self.edited.append((project, key, msg_id, text))
        return None


class _KwargsEditAdapter(_MinimalAdapter):
    """Adapter whose edit accepts arbitrary keyword arguments."""

    def __init__(self) -> None:
        super().__init__()
        self.edit_kwargs: list[dict[str, Any]] = []

    def edit(
        self, project: str, key: str, msg_id: str, text: str, **kwargs: Any
    ) -> str | None:
        self.edit_kwargs.append(kwargs)
        return super().edit(project, key, msg_id, text)


class _PositionalOnlyEditAdapter:
    def send(self, project: str, key: str, text: str) -> str:
        return f"{project}:{key}:{text}"

    def edit(
        self,
        project: str,
        key: str,
        msg_id: str,
        text: str,
        has_files: bool = False,
        /,
    ) -> str | None:
        _ = (project, key, msg_id, text, has_files)
        return None


def test_capability_resolution_runs_once_at_init(tmp_path: Path) -> None:
    minimal = _MinimalAdapter()
    min_port = AdapterPort(minimal)
    assert not min_port.supports_reply
    assert not min_port.supports_files
    assert not min_port.supports_edit_has_files
    assert not min_port.supports_delete
    assert not min_port.supports_open
    assert not min_port.supports_status

    # Mutating adapter attributes after construction must not alter resolved capabilities.
    cast(Any, minimal).supports_reply = True
    cast(Any, minimal).supports_files = True
    cast(Any, minimal).delete = lambda _p, _k, _m: None
    assert not min_port.supports_reply
    assert not min_port.supports_files
    assert not min_port.supports_delete
    with pytest.raises(ValueError, match="does not support replies"):
        min_port.send("p1", "k1", "hi", reply_to="ext-1")
    with pytest.raises(ValueError, match="does not support deleting"):
        min_port.delete("p1", "k1", "ext-1")

    mock_port = AdapterPort(MockAdapter())
    assert not mock_port.supports_reply
    assert not mock_port.supports_files
    assert not mock_port.supports_edit_has_files
    assert mock_port.supports_delete
    assert not mock_port.supports_open

    rec_port = AdapterPort(RecordingAdapter())
    assert rec_port.supports_reply
    assert rec_port.supports_files
    assert rec_port.supports_edit_has_files
    assert rec_port.supports_delete
    assert rec_port.supports_open
    assert rec_port.supports_status

    web_port = AdapterPort(WebAdapter(tmp_path))
    assert not web_port.supports_reply
    assert web_port.supports_files
    assert web_port.supports_edit_has_files
    assert web_port.supports_delete
    assert not web_port.supports_open

    assert AdapterPort(_KwargsEditAdapter()).supports_edit_has_files
    assert not AdapterPort(
        cast(Any, _PositionalOnlyEditAdapter())
    ).supports_edit_has_files


def test_send_edit_delete_notify_open_and_hooks(tmp_path: Path) -> None:
    minimal = _MinimalAdapter()
    min_port = AdapterPort(minimal)
    ext_id = min_port.send("p1", "k1", "hello")
    assert ext_id == "ext-1"
    assert min_port.edit("p1", "k1", ext_id, "updated", has_files=True) is None
    assert minimal.edited == [("p1", "k1", "ext-1", "updated")]
    # notify falls back to send on minimal adapter.
    min_port.notify("p1", "k1", "system notice")
    assert minimal.sent == [("p1", "k1", "hello"), ("p1", "k1", "system notice")]
    # Optional hooks are safe no-ops / defaults.
    min_port.set_busy("p1", "k1", True)
    min_port.set_status("p1", "k1", "blocked")
    min_port.changed("p1", "k1")
    min_port.title_changed("p1", "k1")
    assert min_port.owns("p1") is True
    assert min_port.channels() == []
    with pytest.raises(ValueError, match="does not support opening threads"):
        min_port.open("p1", "Topic")

    rec = RecordingAdapter(
        channels=(Channel("p1", "Main"),),
        hidden_projects=("hidden",),
        on_edit=lambda _p, _k, mid, _t: f"{mid}-v2",
    )
    port = AdapterPort(rec)
    with port.open("p1", "Launch") as key:
        assert key == "t-1"
    assert rec.opened == [("p1", "Launch", "t-1")]

    buf = io.BufferedReader(io.BytesIO(b"abc"))
    sent_id = port.send("p1", "k1", "body", reply_to="u-1", files=[("a.txt", buf)])
    assert rec.reply_tos == ["u-1"]
    assert rec.files == [(("a.txt", b"abc"),)]

    rewritten = port.edit("p1", "k1", sent_id, "edited", has_files=True)
    assert rewritten == "m-1-v2"
    assert rec.edit_has_files == [True]
    rewritten2 = port.edit("p1", "k1", "m-1-v2", "edited-2")
    assert rewritten2 == "m-1-v2-v2"
    assert rec.edit_has_files == [True, False]

    port.delete("p1", "k1", "m-1-v2-v2")
    assert len(rec.deletes) == 1
    port.notify("p1", "k1", "heads up")
    assert rec.notices == [("p1", "k1", "heads up")]
    port.set_busy("p1", "k1", True)
    assert rec.busy == [("p1", "k1", True)]
    port.set_status("p1", "k1", "done")
    assert rec.statuses == [("p1", "k1", "done")]
    assert port.owns("p1") is True
    assert port.owns("hidden") is False
    assert port.channels() == [Channel("p1", "Main")]
    port.changed("p1", "k1")
    port.title_changed("p1", "k1", title="Clean title")
    assert rec.changes == [("p1", "k1")]
    assert rec.title_changes == [("p1", "k1")]

    # WebAdapter accepts has_files keyword via AdapterPort and directly.
    web = WebAdapter(tmp_path)
    web_port = AdapterPort(web)
    web_ext = web_port.send("p1", "k1", "hi")
    assert web_port.edit("p1", "k1", web_ext, "hi2", has_files=True) is None
    with pytest.raises(TypeError, match="has_files must be a bool"):
        web.edit("p1", "k1", web_ext, "hi2", has_files=cast(Any, 1))


def test_has_files_forwarding_and_type_validation() -> None:
    kw_adapter = _KwargsEditAdapter()
    kw_port = AdapterPort(kw_adapter)
    ext_id = kw_port.send("p1", "k1", "a")
    kw_port.edit("p1", "k1", ext_id, "b", has_files=True)
    kw_port.edit("p1", "k1", ext_id, "c")
    assert kw_adapter.edit_kwargs == [{"has_files": True}, {"has_files": False}]

    with pytest.raises(TypeError, match="has_files must be a bool"):
        kw_port.edit("p1", "k1", ext_id, "d", has_files=cast(Any, "yes"))

    rec = RecordingAdapter()
    rec_id = rec.send("p1", "k1", "a")
    with pytest.raises(TypeError, match="has_files must be a bool"):
        rec.edit("p1", "k1", rec_id, "b", has_files=cast(Any, 1))

    no_files = RecordingAdapter(supports_files=False)
    no_files_port = AdapterPort(no_files)
    buf = io.BufferedReader(io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="does not support file attachments"):
        no_files_port.send("p1", "k1", "a", files=[("a.txt", buf)])


@pytest.mark.parametrize("canary", [_CANARY_TOKEN, _CANARY_ENV])
def test_outbound_leak_guard_enforced_on_all_text_and_titles(canary: str) -> None:
    rec = RecordingAdapter()
    port = AdapterPort(rec)
    clean_id = port.send("p1", "k1", "safe")

    with pytest.raises(OutboundLeakError):
        port.send("p1", "k1", f"leak: {canary}")
    with pytest.raises(OutboundLeakError):
        port.edit("p1", "k1", clean_id, f"leak: {canary}", has_files=True)
    with pytest.raises(OutboundLeakError):
        port.notify("p1", "k1", f"leak: {canary}")
    with pytest.raises(OutboundLeakError):
        port.open("p1", f"title {canary}")
    with pytest.raises(OutboundLeakError):
        port.title_changed("p1", "k1", title=f"title {canary}")
    with pytest.raises(OutboundLeakError):
        port.check_title(f"title {canary}")

    # No adapter calls occurred after the initial safe send.
    assert len(rec.messages) == 1
    assert rec.edits == []
    assert rec.notices == []
    assert rec.opened == []
    assert rec.title_changes == []

    # Title leak guard still blocks even when adapter has no title_changed hook.
    min_port = AdapterPort(_MinimalAdapter())
    with pytest.raises(OutboundLeakError):
        min_port.title_changed("p1", "k1", title=canary)


def test_partial_delivery_propagates_from_send_edit_and_delete() -> None:
    cause = RuntimeError("discord chunk 2 failed")

    class _PartialAdapter:
        def send(self, project: str, key: str, text: str) -> str:
            raise PartialDelivery("100", cause) from cause

        def edit(self, project: str, key: str, msg_id: str, text: str) -> str | None:
            raise PartialDelivery("100,101", cause) from cause

        def delete(self, project: str, key: str, msg_id: str) -> None:
            raise PartialDelivery("101", cause) from cause

    port = AdapterPort(_PartialAdapter())

    with pytest.raises(PartialDelivery) as send_exc:
        port.send("p1", "k1", "hello")
    assert send_exc.value.ext_id == "100"
    assert send_exc.value.cause is cause

    with pytest.raises(PartialDelivery) as edit_exc:
        port.edit("p1", "k1", "100,101,102", "shorter")
    assert edit_exc.value.ext_id == "100,101"
    assert edit_exc.value.cause is cause

    with pytest.raises(PartialDelivery) as del_exc:
        port.delete("p1", "k1", "100,101")
    assert del_exc.value.ext_id == "101"
    assert del_exc.value.cause is cause


def test_hook_errors_logged_and_bad_adapter_returns_rejected() -> None:
    class _FailingHooksAdapter(_MinimalAdapter):
        def send(self, project: str, key: str, text: str) -> str:
            return cast(Any, 42)

        def edit(self, project: str, key: str, msg_id: str, text: str) -> str | None:
            return cast(Any, 99)

        @contextlib.contextmanager
        def create_thread(self, project: str, title: str) -> Generator[str]:
            yield ""

        def list_channels(self) -> list[Any]:
            return ["not-a-channel"]

        def on_change(self, project: str, key: str) -> None:
            raise RuntimeError("boom change")

        def title_changed(self, project: str, key: str) -> None:
            raise RuntimeError("boom title")

    port = AdapterPort(_FailingHooksAdapter())
    with pytest.raises(TypeError, match="adapter.send must return a string"):
        port.send("p1", "k1", "hi")
    with pytest.raises(TypeError, match="adapter.edit must return a string or None"):
        port.edit("p1", "k1", "e-1", "hi")
    with pytest.raises(ValueError, match="non-empty key"), port.open("p1", "Topic"):
        pass
    with pytest.raises(TypeError, match="must return Channel items"):
        port.channels()

    # Non-fatal hooks suppress adapter exceptions.
    port.changed("p1", "k1")
    port.title_changed("p1", "k1")


def test_edit_append_and_can_edit_capabilities() -> None:
    class _AppendAdapter(_MinimalAdapter):
        supports_edit_append = True

        def __init__(self) -> None:
            super().__init__()
            self.edit_calls: list[tuple[str, bool, bool]] = []
            self.can_edit_calls: list[tuple[str, str, bool]] = []

        def edit(
            self,
            project: str,
            key: str,
            msg_id: str,
            text: str,
            *,
            has_files: bool = False,
            allow_append: bool = False,
        ) -> str | None:
            _ = (project, key)
            self.edit_calls.append((msg_id, has_files, allow_append))
            return f"{msg_id},extra" if allow_append else msg_id

        def can_edit(
            self, msg_id: str, text: str, *, allow_append: bool = False
        ) -> bool:
            self.can_edit_calls.append((msg_id, text, allow_append))
            return allow_append

    minimal = AdapterPort(_MinimalAdapter())
    assert not minimal.supports_edit_append
    assert minimal.can_edit("m-1", "text") is True
    assert minimal.can_edit("m-1", "text", allow_append=True) is True
    with pytest.raises(TypeError, match="allow_append must be a bool"):
        minimal.edit("p1", "k1", "m-1", "hi", allow_append=cast(Any, 1))
    with pytest.raises(TypeError, match="allow_append must be a bool"):
        minimal.can_edit("m-1", "hi", allow_append=cast(Any, 1))

    adapter = _AppendAdapter()
    port = AdapterPort(adapter)
    assert port.supports_edit_append
    assert port.supports_edit_has_files
    assert (
        port.edit("p1", "k1", "10", "longer", has_files=False, allow_append=True)
        == "10,extra"
    )
    assert adapter.edit_calls == [("10", False, True)]
    assert port.can_edit("10", "longer", allow_append=False) is False
    assert port.can_edit("10", "longer", allow_append=True) is True
    assert adapter.can_edit_calls == [("10", "longer", False), ("10", "longer", True)]
