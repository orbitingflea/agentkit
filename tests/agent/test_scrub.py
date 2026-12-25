from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

import agentkit.agent._scrub as scrub_mod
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


def test_add_rejects_bare_bytes() -> None:
    raw: Any = b"abcdefghijk"
    with pytest.raises(TypeError):
        SecretScrubber().add(raw)


def test_empty_and_short_inputs_update_min_length_when_shorter_secret_added() -> None:
    scrubber = SecretScrubber()
    assert scrubber._forms() == set()
    assert scrubber.scrub_text("plain text") == "plain text"
    assert scrubber.scrub_bytes(b"plain bytes") == b"plain bytes"

    scrubber.add(["long-secret-012345"])
    assert scrubber.scrub_text("12345678") == "12345678"
    assert scrubber.scrub_bytes(b"12345678") == b"12345678"

    scrubber.add(["12345678"])
    assert scrubber.scrub_text("12345678") == "*" * 8
    assert scrubber.scrub_bytes(b"12345678") == b"*" * 8


def test_duplicate_add_and_scrub_reuse_precomputed_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    real_secret_forms = scrub_mod._secret_forms

    def counting_forms(secret: str) -> set[str]:
        nonlocal calls
        calls += 1
        return real_secret_forms(secret)

    monkeypatch.setattr(scrub_mod, "_secret_forms", counting_forms)
    scrubber = SecretScrubber([SECRET, SECRET])
    assert calls == 1
    cached = scrubber._cache

    scrubber.add([])
    scrubber.add([SECRET, "short"])
    assert calls == 1
    assert scrubber._cache is cached

    for _ in range(50):
        assert SECRET not in scrubber.scrub_text(f"v={SECRET}")
        assert SECRET.encode() not in scrubber.scrub_bytes(f"v={SECRET}".encode())
    assert calls == 1

    scrubber.add(["another-secret-9999"])
    assert calls == 2
    assert scrubber._cache is not cached
    assert scrubber.scrub_text("another-secret-9999") == "*" * 19
    assert scrubber.scrub_bytes(b"another-secret-9999") == b"*" * 19


def test_utf8_byte_length_ordering_and_surrogatepass() -> None:
    multibyte = "é" * 8
    ascii_longer = "a" * 10
    surrogate = "\ud800secret12"
    scrubber = SecretScrubber([multibyte, ascii_longer, surrogate])

    assert scrubber.scrub_text(f"{multibyte} {ascii_longer}") == (
        f"{'*' * 8} {'*' * 10}"
    )
    raw_pair = f"{multibyte} {ascii_longer}".encode()
    assert scrubber.scrub_bytes(raw_pair) == b"*" * 16 + b" " + b"*" * 10

    ascii_surrogate = json.dumps(surrogate, ensure_ascii=True)[1:-1]
    assert scrubber.scrub_text(f"x {surrogate} {ascii_surrogate} y") == (
        f"x {'*' * len(surrogate)} {'*' * len(ascii_surrogate)} y"
    )
    surrogate_bytes = surrogate.encode("utf-8", "surrogatepass")
    assert scrubber.scrub_bytes(b"x " + surrogate_bytes + b" y") == (
        b"x " + b"*" * len(surrogate_bytes) + b" y"
    )


def test_forms_returns_isolated_copy() -> None:
    scrubber = SecretScrubber([SECRET])
    forms = scrubber._forms()
    assert SECRET in forms
    assert json.dumps(SECRET, ensure_ascii=True)[1:-1] in forms
    assert json.dumps(SECRET, ensure_ascii=False)[1:-1] in forms
    forms.clear()
    assert scrubber._forms()
    assert scrubber.scrub_text(SECRET) == "*" * len(SECRET)


def test_concurrent_scrub_text_bytes_and_add() -> None:
    scrubber = SecretScrubber(["seed-secret-0000"])
    expected = [
        f"worker-secret-{idx}-{step:03d}" for idx in range(4) for step in range(40)
    ]

    def writer(idx: int) -> None:
        for step in range(40):
            s = f"worker-secret-{idx}-{step:03d}"
            scrubber.add([s, "seed-secret-0000"])

    def reader(idx: int) -> None:
        for step in range(200):
            text = f"line {idx}-{step} seed-secret-0000 payload"
            assert "seed-secret-0000" not in scrubber.scrub_text(text)
            assert b"seed-secret-0000" not in scrubber.scrub_bytes(text.encode())

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(writer, i) for i in range(4)] + [
            pool.submit(reader, i) for i in range(4)
        ]
        for fut in futures:
            fut.result()

    for secret in expected:
        assert scrubber.scrub_text(secret) == "*" * len(secret)
        assert scrubber.scrub_bytes(secret.encode()) == b"*" * len(secret)
