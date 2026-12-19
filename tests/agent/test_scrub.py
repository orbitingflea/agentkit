from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from agentkit.agent import SecretScrubber

SECRET = 'tok"en\\é-12345'


def test_masks_literal_and_json_escaped_forms_in_text() -> None:
    scrubber = SecretScrubber([SECRET])
    ascii_form = json.dumps(SECRET)[1:-1]
    unicode_form = json.dumps(SECRET, ensure_ascii=False)[1:-1]
    text = f"a {SECRET} b {ascii_form} c {unicode_form} d"
    masked = scrubber.scrub_text(text)
    assert SECRET not in masked and ascii_form not in masked
    assert unicode_form not in masked
    assert masked.startswith("a ") and masked.endswith(" d")
    assert len(masked) == len(text)


def test_masks_utf8_bytes_including_json_escapes() -> None:
    scrubber = SecretScrubber([SECRET])
    line = json.dumps({"text": SECRET}).encode() + b"\n" + SECRET.encode()
    line += json.dumps({"text": SECRET}, ensure_ascii=False).encode()
    masked = scrubber.scrub_bytes(line)
    assert SECRET.encode() not in masked
    assert json.dumps(SECRET)[1:-1].encode() not in masked
    assert len(masked) == len(line)


def test_ignores_short_values_and_non_strings() -> None:
    values: list[Any] = ["short", 12345678]
    scrubber = SecretScrubber(values)
    assert scrubber.scrub_text("short 12345678") == "short 12345678"


def test_longest_secret_is_masked_whole() -> None:
    scrubber = SecretScrubber(["abcdefgh", "abcdefgh-ijklmn"])
    assert scrubber.scrub_text("x abcdefgh-ijklmn y") == "x " + "*" * 15 + " y"


def test_add_rejects_a_bare_string() -> None:
    with pytest.raises(TypeError):
        SecretScrubber().add("abcdefghijk")


def test_concurrent_add_and_scrub() -> None:
    scrubber = SecretScrubber()

    def work(index: int) -> None:
        for step in range(200):
            scrubber.add([f"secret-{index}-{step:04d}"])
            scrubber.scrub_text(f"secret-{index}-{step:04d}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in [pool.submit(work, index) for index in range(4)]:
            future.result()
    assert scrubber.scrub_text("secret-3-0199") == "*" * 13


def test_add_reentrant_generator_does_not_deadlock() -> None:
    scrubber = SecretScrubber(["initial-secret-1"])

    def gen():
        assert scrubber.scrub_text("initial-secret-1") == "*" * 16
        yield "second-secret-22"

    scrubber.add(gen())
    assert scrubber.scrub_text("second-secret-22") == "*" * 16
