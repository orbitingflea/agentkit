"""Unit tests for WeCom wire parsing, markdown splitting, crypto, and config."""

from __future__ import annotations

import base64
import json
import os
import subprocess
from pathlib import Path

import pytest

from agentkit.chat._wecom_wire import (
    classify_media_type,
    decrypt_wecom_media,
    format_inbound_text,
    load_config,
    parse_callback_message,
    split_markdown,
)


def encrypt_wecom(plaintext: bytes, key_bytes: bytes) -> tuple[bytes, str]:
    pad_len = 32 - (len(plaintext) % 32)
    padded = plaintext + bytes([pad_len]) * pad_len
    proc = subprocess.run(
        [
            "openssl",
            "enc",
            "-e",
            "-aes-256-cbc",
            "-nopad",
            "-K",
            key_bytes.hex(),
            "-iv",
            key_bytes[:16].hex(),
        ],
        input=padded,
        capture_output=True,
        check=True,
        timeout=15,
    )
    return proc.stdout, base64.b64encode(key_bytes).decode("ascii").rstrip("=")


def test_wire_parse_and_format() -> None:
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


def test_wire_split_and_crypto() -> None:
    text = ("你好世界\n\n" * 600).strip()
    chunks = split_markdown(text, max_bytes=300)
    assert len(chunks) > 5
    assert all(len(c.encode("utf-8")) <= 300 for c in chunks)
    assert classify_media_type("photo.JPG") == "image"
    assert classify_media_type("report.pdf") == "file"

    key = os.urandom(32)
    payload = b"hello wecom media \x00\xff" * 7
    encrypted, aeskey = encrypt_wecom(payload, key)
    assert decrypt_wecom_media(encrypted, aeskey) == payload

    with pytest.raises(ValueError, match="padding"):
        decrypt_wecom_media(encrypted[:-1] + bytes([encrypted[-1] ^ 0xFF]), aeskey)


def test_config_validation_and_secret_rejection(tmp_path: Path) -> None:
    cfg = tmp_path / "wecom.json"
    base = {
        "data_dir": str(tmp_path / "data"),
        "socket_path": str(tmp_path / "t3.sock"),
        "t3code": {
            "base_url": "http://127.0.0.1:1",
            "project_id": "proj-1",
            "provider": "codex",
            "model": "gpt-5-codex",
        },
    }
    cfg.write_text(json.dumps({**base, "secret": "nope"}), encoding="utf-8")
    with pytest.raises(ValueError, match="must not hold secrets"):
        load_config(cfg)

    cfg.write_text(
        json.dumps({**base, "allowed_user_ids": ["alice", "bob"]}), encoding="utf-8"
    )
    loaded = load_config(cfg)
    assert loaded.project == "wecom"
    assert loaded.allowed_user_ids == frozenset({"alice", "bob"})
