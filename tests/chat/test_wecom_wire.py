"""Unit tests for WeCom wire parsing, markdown splitting, crypto, and config."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import tempfile
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from support.cli import bridge_config, write_config
from support.t3_server import FakeT3
from support.wecom import FakeWeComGateway, encrypt_wecom

from agentkit.chat._app import ENV_T3_TOKEN
from agentkit.chat._prompts import (
    t3_reply_hint,
    t3_system_prompt,
    wecom_system_prompt,
)
from agentkit.chat._wecom_cli import load_config
from agentkit.chat._wecom_wire import (
    ENV_WECOM_BOT_ID,
    ENV_WECOM_CONFIG,
    ENV_WECOM_MSG_MCP_URL,
    ENV_WECOM_SECRET,
    classify_media_type,
    decrypt_wecom_media,
    format_inbound_text,
    parse_callback_message,
    sanitize_filename,
    split_markdown,
)
from agentkit.chat._wecom_ws import CMD_EVENT_CALLBACK, WeComWSClient
from agentkit.chat.wecom import WeComAdapter, cli_entrypoint


def test_wire_parse_and_format() -> None:
    arrived = int(time.time())
    single = parse_callback_message(
        {
            "msgid": "m1",
            "chattype": "single",
            "from": {"userid": "alice"},
            "msgtype": "voice",
            "voice": {"content": "hello by voice"},
            "quote": {"msgtype": "text", "text": {"content": "earlier note"}},
        }
    )
    assert single is not None
    assert single.chatid == "alice"
    assert arrived <= single.create_time <= time.time()
    assert single.text == "[voice] hello by voice"
    assert single.quote_text == "earlier note"
    formatted = format_inbound_text(single)
    assert formatted == '[alice] [replying to: "earlier note"]\n[voice] hello by voice'

    group = parse_callback_message(
        {
            "msgid": "m2",
            "chattype": "group",
            "chatid": "wr-group-1",
            "from": {"userid": "bob"},
            "msgtype": "mixed",
            "mixed": {
                "msg_item": [
                    {"msgtype": "text", "text": {"content": "check this image"}},
                    {
                        "msgtype": "image",
                        "image": {
                            "url": "https://example.invalid/pic.png",
                            "aeskey": "abc",
                        },
                    },
                ]
            },
        }
    )
    assert group is not None
    assert group.chatid == "wr-group-1"
    assert group.text == "check this image"
    assert len(group.media) == 1
    assert group.media[0].kind == "image"
    assert group.media[0].aeskey == "abc"


def test_wire_split_and_crypto(monkeypatch: pytest.MonkeyPatch) -> None:
    text = ("你好世界\n\n" * 600).strip()
    chunks = split_markdown(text, max_bytes=300)
    assert len(chunks) > 5
    assert all(len(c.encode("utf-8")) <= 300 for c in chunks)

    indented = "header line\n    indented_code()\n    second_line()"
    code_chunks = split_markdown(indented, max_bytes=20)
    assert any(chunk.startswith("    indented_code()") for chunk in code_chunks)
    assert split_markdown("abcd", max_bytes=2) == ["ab", "cd"]
    for bad_limit in (0, -5):
        with pytest.raises(ValueError, match="max_bytes"):
            split_markdown("hello", max_bytes=bad_limit)
    with pytest.raises(ValueError, match="UTF-8"):
        split_markdown("你好", max_bytes=2)

    assert classify_media_type("photo.JPG") == "image"
    assert classify_media_type("report.pdf") == "file"
    assert sanitize_filename("图片.png", fallback="image.bin") == "image.png"
    assert classify_media_type(sanitize_filename("图片.png")) == "image"

    key = bytes(range(32))
    payload = b"hello wecom media \x00\xff" * 7
    encrypted, aeskey = encrypt_wecom(payload, key)
    assert decrypt_wecom_media(encrypted, aeskey) == payload

    with pytest.raises(ValueError, match="padding"):
        decrypt_wecom_media(encrypted[:-1] + bytes([encrypted[-1] ^ 0xFF]), aeskey)

    def _timeout(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=["openssl", "-K", key.hex()], timeout=30)

    monkeypatch.setattr(subprocess, "run", _timeout)
    with pytest.raises(ValueError, match="timed out") as exc_info:
        decrypt_wecom_media(encrypted, aeskey)
    assert key.hex() not in str(exc_info.value)


def test_wecom_prompts_omit_edit_and_delete(tmp_path: Path) -> None:
    sock = tmp_path / "t3.sock"
    sys_prompt = wecom_system_prompt(sock)
    reply_hint = t3_reply_hint(sock, supports_edit=False)
    assert "edit --last" not in sys_prompt
    assert "edit <msg_id" not in sys_prompt
    assert "delete <msg_id>" not in sys_prompt
    assert "edit --last" not in reply_hint
    assert "edit <msg_id" not in reply_hint

    default_sys = t3_system_prompt(sock)
    default_reply = t3_reply_hint(sock)
    assert "edit --last" in default_sys
    assert "edit <msg_id|--last> - <<'MSG'" in default_sys
    assert "delete <msg_id>" in default_sys
    assert "edit --last" in default_reply
    assert "or update an existing message in place with" in default_reply


def test_config_validation_and_secret_rejection(tmp_path: Path) -> None:
    base = bridge_config(tmp_path, socket_name="t3.sock")
    cfg = write_config(tmp_path, {**base, "secret": "nope"}, "wecom.json")
    with pytest.raises(ValueError, match="must not hold secrets"):
        load_config(cfg)

    write_config(tmp_path, {**base, "allowed_user_ids": ["alice", "bob"]}, "wecom.json")
    loaded = load_config(cfg)
    assert loaded.project == "wecom"
    assert loaded.allowed_user_ids == frozenset({"alice", "bob"})


def test_wecom_cli_errors(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.delenv(ENV_WECOM_CONFIG, raising=False)
    monkeypatch.delenv(ENV_WECOM_BOT_ID, raising=False)
    monkeypatch.delenv(ENV_WECOM_SECRET, raising=False)
    assert cli_entrypoint([]) == 2
    assert "pass --config" in capsys.readouterr().err

    cfg = tmp_path / "cfg.json"
    cfg.write_text("{}", encoding="utf-8")
    assert cli_entrypoint(["--config", str(cfg)]) == 2
    assert ENV_WECOM_BOT_ID in capsys.readouterr().err


def test_wecom_cli_boots_t3_stack_and_stops_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gw = FakeWeComGateway()
    gw.start()
    sock_dir = Path(tempfile.mkdtemp(prefix="acwc-"))
    sock_path = sock_dir / "t3bridge.sock"
    cfg = tmp_path / "wecom.json"
    monkeypatch.delenv(ENV_WECOM_CONFIG, raising=False)
    monkeypatch.delenv(ENV_WECOM_MSG_MCP_URL, raising=False)
    monkeypatch.setenv(ENV_T3_TOKEN, "test-t3-token")
    monkeypatch.setenv(ENV_WECOM_BOT_ID, "aib-test")
    monkeypatch.setenv(ENV_WECOM_SECRET, "sec-test")

    adapters: list[WeComAdapter] = []
    orig_run = WeComAdapter.run

    def _tracked_run(self: WeComAdapter) -> None:
        adapters.append(self)
        orig_run(self)

    monkeypatch.setattr(WeComAdapter, "run", _tracked_run)

    saw_ready = threading.Event()
    finished = threading.Event()

    def _stop_after_ready() -> None:
        deadline = time.monotonic() + 15.0
        while (
            not finished.is_set()
            and (gw.connections < 1 or not sock_path.exists())
            and time.monotonic() < deadline
        ):
            finished.wait(0.05)
        if finished.is_set():
            return
        if gw.connections >= 1 and sock_path.exists():
            saw_ready.set()
            gw.push_frame(
                {
                    "cmd": CMD_EVENT_CALLBACK,
                    "headers": {"req_id": "ev-stop"},
                    "body": {
                        "msgtype": "event",
                        "event": {"eventtype": "disconnected_event"},
                    },
                }
            )
        if not finished.wait(15.0):
            for adapter in tuple(adapters):
                adapter.stop()

    stopper = threading.Thread(target=_stop_after_ready, daemon=True)
    try:
        with closing(FakeT3(token="test-t3-token")) as t3:
            cfg.write_text(
                json.dumps(
                    {
                        "data_dir": str(tmp_path / "data"),
                        "socket_path": str(sock_path),
                        "ws_url": gw.url,
                        "t3code": {
                            "base_url": t3.base_url,
                            "project_id": "proj-1",
                            "provider": "codex",
                            "model": "gpt-5-codex",
                        },
                    }
                ),
                encoding="utf-8",
            )
            stopper.start()
            assert cli_entrypoint(["--config", str(cfg)]) == 0
            finished.set()
            stopper.join(timeout=5.0)
            assert saw_ready.is_set()
    finally:
        finished.set()
        for adapter in tuple(adapters):
            adapter.stop()
        if stopper.is_alive():
            stopper.join(timeout=5.0)
        gw.stop()
        shutil.rmtree(sock_dir, ignore_errors=True)


def test_wecom_ws_stop_suppresses_runtime_error_when_loop_closes_mid_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gw = FakeWeComGateway()
    gw.start()
    client = WeComWSClient(bot_id="aib-test", secret="sec-test", ws_url=gw.url)
    worker = threading.Thread(target=client.run_forever, daemon=True)
    worker.start()
    try:
        assert client.wait_ready(timeout=5.0)
        real_call = asyncio.BaseEventLoop.call_soon_threadsafe
        raised = False

        def flaky_call_soon(self: Any, *args: Any, **kwargs: Any) -> Any:
            nonlocal raised
            if not raised:
                raised = True
                raise RuntimeError("Event loop is closed")
            return real_call(self, *args, **kwargs)

        monkeypatch.setattr(
            asyncio.BaseEventLoop, "call_soon_threadsafe", flaky_call_soon
        )
        client.stop()
        assert raised
    finally:
        monkeypatch.undo()
        client.stop()
        worker.join(timeout=5.0)
        gw.stop()
