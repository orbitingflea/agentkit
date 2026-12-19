from __future__ import annotations

from typing import Any

import pytest

from agentkit.task import ValidationError
from agentkit.task._format import format_task, parse_task
from agentkit.task._types import make_task


def test_round_trip_minimal_task() -> None:
    task = make_task(
        task_id="t-1",
        title="Ship MVP",
        state="todo",
        created_at="2026-11-28T22:00:00.000001Z",
        updated_at="2026-11-28T22:00:00.000001Z",
    )
    rendered = format_task(task)
    assert "projects:" not in rendered
    assert "thread_key:" not in rendered
    assert "status:" not in rendered
    assert "ask:" not in rendered
    assert parse_task(rendered, expected_id="t-1") == task


def test_round_trip_full_special_chars_and_body() -> None:
    body = "---\nleading separator\n\n- [x] done\r\n- [ ] next\nno trailing newline"
    task = make_task(
        task_id="t-42",
        title='Fix: "quoted" & #hash — true / null / 123',
        state="blocked",
        projects=("true", "alpha:beta", "中文项目"),
        thread_key="discord:guild/chan:999",
        status="step '1' of 2: waiting",
        ask="Use 30s or 60s?",
        created_at="2026-11-28T22:00:00Z",
        updated_at="2026-11-28T22:05:00.654321Z",
        body=body,
    )
    rendered = format_task(task)
    parsed = parse_task(rendered, expected_id="t-42")
    assert parsed == task


def test_parse_hand_edited_plain_and_single_quoted_scalars() -> None:
    raw = (
        "---\r\n"
        "id: t-3\r\n"
        "title: 'Can''t stop: won''t stop'\r\n"
        "state: blocked\r\n"
        "projects: []\r\n"
        "ask: Approve this change?\r\n"
        "created_at: 2026-11-28T22:00:00Z\r\n"
        "updated_at: 2026-11-28T22:00:01Z\r\n"
        "---\r\n"
        "Hello body\n"
    )
    parsed = parse_task(raw, expected_id="t-3")
    assert parsed.title == "Can't stop: won't stop"
    assert parsed.projects == ()
    assert parsed.ask == "Approve this change?"
    assert parsed.body == "Hello body\n"


def test_parse_closing_delimiter_without_trailing_newline() -> None:
    raw = (
        "---\n"
        "id: t-1\n"
        "title: Bare end\n"
        "state: done\n"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00Z\n"
        "---"
    )
    parsed = parse_task(raw, expected_id="t-1")
    assert parsed.body == ""


@pytest.mark.parametrize(
    "bad_raw",
    [
        "no frontmatter\n",
        "---\nid: t-1\n",
        "---\nid: t-1\n\ntitle: x\nstate: todo\ncreated_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n",
        "---\nid: t-1\ntitle: x\nstate: todo\nextra: nope\ncreated_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n",
        "---\nid: t-1\nid: t-1\ntitle: x\nstate: todo\ncreated_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n",
        "---\nid: t-1\ntitle: x\nstate: todo\nprojects:\ncreated_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n",
        "---\nid: t-1\ntitle: x\nstate: todo\nprojects: inline\ncreated_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n",
        "---\nid: t-1\ntitle: x\nstate: blocked\ncreated_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n",
        "---\nid: t-1\ntitle: x\nstate: todo\nask: stray\ncreated_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n",
        "---\nid: t-1\ntitle: 'a'''b'\nstate: todo\ncreated_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n",
        '---\nid: t-1\ntitle: "unterminated\nstate: todo\ncreated_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n',
        "---\nid: t-1\ntitle: a\rb\nstate: todo\ncreated_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n",
        "---\nid: t-1\ntitle:x\nstate: todo\ncreated_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n",
        "---\nid: t-1\ntitle: x\nstate: todo\ncreated_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\nprojects:\n---\n",
        "---\nid: t-1\ntitle: x\nstate: todo\nprojects:\n  bad\ncreated_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n",
        "---\nid: t-1\ntitle: x\nstate: invalid\ncreated_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n",
        "---\nid: t-0\ntitle: x\nstate: todo\ncreated_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n",
        "---\nid: t-1\ntitle: x\nstate: todo\ncreated_at: not-a-time\nupdated_at: 2026-11-28T22:00:00Z\n---\n",
    ],
)
def test_parse_rejects_malformed_frontmatter(bad_raw: str) -> None:
    with pytest.raises(ValidationError):
        parse_task(bad_raw)


def test_parse_rejects_expected_id_mismatch() -> None:
    raw = (
        "---\n"
        "id: t-2\n"
        "title: Mismatch\n"
        "state: todo\n"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00Z\n"
        "---\n"
    )
    with pytest.raises(ValidationError, match="does not match filename stem"):
        parse_task(raw, expected_id="t-1")


@pytest.mark.parametrize(
    "bad_char",
    [
        "\n",
        "\r",
        "\t",
        "\x00",
        "\x0b",
        "\x0c",
        "\x1b",
        "\x1c",
        "\x7f",
        "\x80",
        "\x85",
        "\x90",
        "\x9b",
        "\x9d",
        "\x9f",
        chr(0xD800),
        chr(0xDFFF),
        "\u2028",
        "\u2029",
    ],
)
def test_rejects_control_linebreak_and_surrogate_chars(bad_char: str) -> None:
    with pytest.raises(ValidationError):
        make_task(
            task_id="t-1",
            title=f"a{bad_char}b",
            state="todo",
            created_at="2026-11-28T22:00:00Z",
            updated_at="2026-11-28T22:00:00Z",
        )


def test_rejects_lone_surrogates_in_body_and_json_escape() -> None:
    with pytest.raises(ValidationError, match="surrogate"):
        make_task(
            task_id="t-1",
            title="ok",
            state="todo",
            body="bad\ud800body",
            created_at="2026-11-28T22:00:00Z",
            updated_at="2026-11-28T22:00:00Z",
        )
    raw = (
        "---\n"
        "id: t-1\n"
        'title: "a\\ud800b"\n'
        "state: todo\n"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00Z\n"
        "---\n"
    )
    with pytest.raises(ValidationError, match="surrogate"):
        parse_task(raw, expected_id="t-1")


def test_rejects_unquoted_yaml_nulls_but_allows_quoted() -> None:
    for token in ("null", "Null", "NULL", "~"):
        blocked_raw = (
            "---\n"
            "id: t-1\n"
            "title: Check null\n"
            "state: blocked\n"
            f"ask: {token}\n"
            "created_at: 2026-11-28T22:00:00Z\n"
            "updated_at: 2026-11-28T22:00:00Z\n"
            "---\n"
        )
        with pytest.raises(ValidationError, match="unquoted null"):
            parse_task(blocked_raw, expected_id="t-1")

        status_raw = (
            "---\n"
            "id: t-1\n"
            "title: Check null\n"
            "state: todo\n"
            f"status: {token}\n"
            "created_at: 2026-11-28T22:00:00Z\n"
            "updated_at: 2026-11-28T22:00:00Z\n"
            "---\n"
        )
        with pytest.raises(ValidationError, match="unquoted null"):
            parse_task(status_raw, expected_id="t-1")

    quoted = make_task(
        task_id="t-1",
        title="null",
        state="blocked",
        status="~",
        ask="NULL",
        created_at="2026-11-28T22:00:00Z",
        updated_at="2026-11-28T22:00:00Z",
    )
    assert parse_task(format_task(quoted), expected_id="t-1") == quoted


@pytest.mark.parametrize(
    "bad_line",
    [
        "title:\thello",
        "title: \thello",
        "title: hello\t",
        'title: "hello"\t',
        'title: "hello"\x0b',
        "title: \u2028hello",
        "title: hello\u2029",
        "title: 'hello'\x0c",
    ],
)
def test_rejects_control_and_unicode_breaks_around_scalars(bad_line: str) -> None:
    raw = (
        "---\n"
        "id: t-1\n"
        f"{bad_line}\n"
        "state: todo\n"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00Z\n"
        "---\n"
    )
    with pytest.raises(ValidationError):
        parse_task(raw, expected_id="t-1")


@pytest.mark.parametrize(
    "proj_block",
    [
        "projects: []\x0b\n",
        "projects: []\t\n",
        "projects:\n\t- alpha\n",
        "projects:\n  - alpha\t\n",
        "projects:\n  -\talpha\n",
    ],
)
def test_rejects_control_chars_in_projects_header(proj_block: str) -> None:
    raw = (
        "---\n"
        "id: t-1\n"
        "title: ok\n"
        "state: todo\n"
        f"{proj_block}"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00Z\n"
        "---\n"
    )
    with pytest.raises(ValidationError):
        parse_task(raw, expected_id="t-1")


def test_rejects_huge_task_id_as_validation_error() -> None:
    huge_id = "t-" + "9" * 5000
    raw = (
        "---\n"
        f"id: {huge_id}\n"
        "title: Huge\n"
        "state: todo\n"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00Z\n"
        "---\n"
    )
    with pytest.raises(ValidationError, match="invalid task id"):
        parse_task(raw, expected_id="t-1")


def _frontmatter(*lines: str) -> str:
    fields = "".join(f"{line}\n" for line in lines)
    return (
        f"---\nid: t-1\n{fields}"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00Z\n"
        "---\n"
    )


@pytest.mark.parametrize(
    "bad_line",
    [
        "ask: \u00a0null",
        "ask: null\u00a0",
        "ask: \u3000null",
        "ask: \u00a0~",
        'title: \u00a0"hello"',
        'title: "hello"\u00a0',
        "projects:[]",
    ],
)
def test_rejects_non_ascii_ws_around_scalars_and_compact_projects(
    bad_line: str,
) -> None:
    if bad_line.startswith("ask:"):
        raw = _frontmatter("title: ok", "state: blocked", bad_line)
    elif bad_line.startswith("title:"):
        raw = _frontmatter(bad_line, "state: todo")
    else:
        raw = _frontmatter("title: ok", "state: todo", bad_line)
    with pytest.raises(ValidationError):
        parse_task(raw, expected_id="t-1")


def test_rejects_trailing_bare_cr_on_eof_closing_delimiter() -> None:
    raw = (
        "---\n"
        "id: t-1\n"
        "title: Bare cr eof\n"
        "state: todo\n"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00Z\n"
        "---\r"
    )
    with pytest.raises(ValidationError, match="bare carriage return"):
        parse_task(raw, expected_id="t-1")


@pytest.mark.parametrize(
    "bad_projects",
    [123, "alpha", b"alpha", bytearray(), memoryview(b""), {"alpha": 1}],
)
def test_rejects_invalid_projects_container_types(bad_projects: Any) -> None:
    with pytest.raises(ValidationError, match="sequence of strings"):
        make_task(
            task_id="t-1",
            title="ok",
            state="todo",
            projects=bad_projects,
            created_at="2026-11-28T22:00:00Z",
            updated_at="2026-11-28T22:00:00Z",
        )


def test_parse_accepts_legacy_oversized_fields() -> None:
    raw = (
        "---\n"
        "id: t-1\n"
        f"title: {'t' * 220}\n"
        "state: blocked\n"
        f"status: {'s' * 220}\n"
        f"ask: {'a' * 220}\n"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00Z\n"
        "---\n"
        f"{'b' * 7_000}"
    )
    parsed = parse_task(raw, expected_id="t-1")
    assert len(parsed.title) == 220
    assert parsed.status is not None and len(parsed.status) == 220
    assert parsed.ask is not None and len(parsed.ask) == 220
    assert len(parsed.body) == 7_000


def test_overview_written_after_title_and_round_trips() -> None:
    task = make_task(
        task_id="t-5",
        title="Ship MVP",
        overview='Make the first release usable: covers "core" flows only.',
        state="todo",
        created_at="2026-11-28T22:00:00Z",
        updated_at="2026-11-28T22:00:00Z",
    )
    rendered = format_task(task)
    lines = rendered.splitlines()
    assert lines[2] == 'title: "Ship MVP"'
    assert lines[3].startswith("overview: ")
    assert parse_task(rendered, expected_id="t-5") == task
    assert task.to_dict()["overview"] == task.overview


def test_legacy_task_without_overview_parses() -> None:
    raw = (
        "---\n"
        "id: t-6\n"
        "title: Legacy\n"
        "state: todo\n"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00Z\n"
        "---\n"
    )
    parsed = parse_task(raw, expected_id="t-6")
    assert parsed.overview is None
    assert "overview:" not in format_task(parsed)


def test_parse_rejects_blank_or_multiline_overview() -> None:
    base = "---\nid: t-7\ntitle: T\n{}\nstate: todo\n"
    base += "created_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n"
    with pytest.raises(ValidationError):
        parse_task(base.format('overview: "  "'), expected_id="t-7")
    with pytest.raises(ValidationError):
        parse_task(base.format('overview: "a\\nb"'), expected_id="t-7")


def test_revision_round_trip_legacy_default_and_validation() -> None:
    legacy = (
        "---\n"
        "id: t-8\n"
        "title: Legacy\n"
        "state: todo\n"
        "created_at: 2026-11-28T22:00:00Z\n"
        "updated_at: 2026-11-28T22:00:00Z\n"
        "---\n"
    )
    parsed_legacy = parse_task(legacy, expected_id="t-8")
    assert parsed_legacy.revision == 0
    assert parsed_legacy.to_dict()["revision"] == 0
    assert "revision: 0\n" in format_task(parsed_legacy)
    assert parse_task(format_task(parsed_legacy), expected_id="t-8") == parsed_legacy

    modern = make_task(
        task_id="t-9",
        title="Modern",
        state="todo",
        created_at="2026-11-28T22:00:00Z",
        updated_at="2026-11-28T22:00:00Z",
        revision=42,
    )
    rendered = format_task(modern)
    assert "revision: 42\n" in rendered
    assert parse_task(rendered, expected_id="t-9") == modern

    for bad_rev in (
        "revision: -1",
        "revision: 01",
        'revision: "1"',
        "revision: '1'",
        "revision: 1.0",
        "revision: true",
        "revision: ",
        "revision: 1\t",
        "revision: \u00a01",
        f"revision: {'9' * 5000}",
        "revision: 1\nrevision: 2",
    ):
        raw = _frontmatter("title: Bad", "state: todo", bad_rev)
        with pytest.raises(ValidationError):
            parse_task(raw, expected_id="t-1")
