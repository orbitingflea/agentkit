"""Tests for `agentkit memory write`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from agentkit.agent import FileSessionTarget, SessionEvent
from agentkit.memory import (
    HostConfig,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    extract_session,
    lint_store,
    list_catalog,
    load_host_config,
    load_item,
    load_routing,
    replay_session,
    show_source,
)
from agentkit.memory._bookmarks import iter_bookmarks
from agentkit.memory._cli import main as cli_main
from agentkit.memory._ops import append_item
from agentkit.memory._session_state import _locked_session
from agentkit.memory._write import NewItem, _event_holds_quote, write_item
from tests.memory._support import git, init_git_pool
from tests.memory.conftest import record_injected

if TYPE_CHECKING:
    from tests.memory.test_shared_pool import Machines

_SESSION = "0a8d7c52-6b1f-4e0e-9f0a-2d6b1f4e0e9f"
_CHOICE = "We ship on Tuesday because the support team is away on Friday."
_TEXT = {
    "--keywords": "release, day, support",
    "--summary": "Ship on Tuesday",
    "--body": "Releases go out on Tuesday because the support team is away on Friday.",
}


class _Host:
    def __init__(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        self.capsys = capsys
        self.pool = init_git_pool(tmp_path / "local", Pool.LOCAL)
        self.state = tmp_path / "state"
        self.toml = tmp_path / "host.toml"
        self.toml.write_text(
            '[host]\nid = "a"\ntag = "a1"\n'
            f'[paths]\nlocal = "{self.pool}"\nstate_dir = "{self.state}"\n'
            '[profiles.x]\nrunner = "claude"\nmodel = "m"\n'
            '[extractor]\nprofile = "x"\n',
            encoding="utf-8",
        )
        self.transcript = tmp_path / "projects" / "p" / f"{_SESSION}.jsonl"
        self.transcript.parent.mkdir(parents=True)
        self.say("user", "When do we ship?")
        self.say("user", _CHOICE)
        record_injected(self.state, _SESSION, [], transcript=self.transcript)

    @property
    def config(self) -> HostConfig:
        return load_host_config(self.toml)

    def say(self, role: str, content: Any) -> None:
        row = {
            "type": role,
            "sessionId": _SESSION,
            "timestamp": "2026-12-20T10:00:00Z",
            "message": {"role": role, "content": content},
        }
        with self.transcript.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def write(self, *options: str, **text: str) -> tuple[int, dict[str, Any], str]:
        fields = _TEXT | {f"--{name}": value for name, value in text.items()}
        argv = ["write", "--host", str(self.toml), "--session", _SESSION, "--json"]
        argv += ["--pool", "local", *(part for kv in fields.items() for part in kv)]
        code = cli_main([*argv, *options])
        out, err = self.capsys.readouterr()
        return code, json.loads(out) if out else {}, err

    def items(self) -> list[Path]:
        return sorted((self.pool / "v3" / "items").glob("*.md"))


@pytest.fixture
def host(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> _Host:
    return _Host(tmp_path, capsys)


def test_written_item_equals_an_extracted_one(host: _Host) -> None:
    code, out, err = host.write("--quote", _CHOICE)
    assert (code, err, out["warnings"]) == (0, "", [])
    written = load_item(host.pool / "v3" / "items" / f"{out['id']}.md", pool=Pool.LOCAL)
    assert written.as_of == "2026-12-20"
    shown = show_source(
        None,
        host.pool,
        out["id"],
        transcript_roots=[host.transcript.parent],
        state_dir=host.state,
    )
    assert [r.verified for r in shown] == [True] and _CHOICE in shown[0].excerpt
    routing = load_routing(None, host.pool, state_dir=host.state)
    assert out["id"] in routing.pools[Pool.LOCAL].buffer_ids
    assert lint_store(None, host.pool, state_dir=host.state).ok
    assert git(host.pool, "status", "--porcelain") == ""

    def extract(_request: OrganizerRequest) -> OrganizerResult:
        evidence = [{"line_start": 2, "line_end": 2, "quote": _CHOICE}]
        draft = {name[2:]: value for name, value in _TEXT.items()}
        draft["summary"] = "Release weekday"
        return OrganizerResult(reply=json.dumps([draft | {"evidence": evidence}]))

    result = extract_session(
        None,
        host.pool,
        targets=[FileSessionTarget.from_input(host.transcript)],
        session=_SESSION,
        config=host.config,
        state_dir=host.state,
        runner_override={"claude": extract},
    )
    (extracted_id,) = result.created_ids
    extracted = load_item(
        host.pool / "v3" / "items" / f"{extracted_id}.md", pool=Pool.LOCAL
    )
    assert (extracted.sources, extracted.as_of) == (written.sources, written.as_of)


def test_extractor_is_told_about_the_written_item(host: _Host) -> None:
    _, out, _ = host.write("--quote", _CHOICE)
    ((_, _, bookmark),) = iter_bookmarks(host.state)
    assert bookmark.is_quiet()
    prompts: list[str] = []

    def extract(request: OrganizerRequest) -> OrganizerResult:
        prompts.append(request.prompt)
        return OrganizerResult(reply="[]")

    extract_session(
        None,
        host.pool,
        targets=[FileSessionTarget.from_input(host.transcript)],
        session=_SESSION,
        config=host.config,
        state_dir=host.state,
        runner_override={"claude": extract},
    )
    assert f"{out['id']}: {_TEXT['--summary']}" in prompts[0]


def test_quote_must_be_in_the_conversation(host: _Host) -> None:
    false_quote = "We ship on Friday."
    call = {
        "type": "tool_use",
        "id": "t1",
        "name": "Bash",
        "input": {"command": f"agentkit memory write --quote '{false_quote}'"},
    }
    host.say("assistant", [call])
    for quotes in ([false_quote], [false_quote], [_CHOICE, false_quote], [" "]):
        options = [part for quote in quotes for part in ("--quote", quote)]
        code, _, err = host.write(*options)
        assert code == 2 and "quote" in err
        result = {"tool_use_id": "t1", "is_error": True, "content": err}
        host.say("user", [{"type": "tool_result"} | result])
    assert host.items() == []


def test_source_is_the_latest_user_message_with_the_quote(host: _Host) -> None:
    host.say("user", f"Now it is final: {_CHOICE}")
    host.say("assistant", f"Noted: {_CHOICE}")
    _, out, _ = host.write("--quote", _CHOICE)
    shown = show_source(
        None,
        host.pool,
        out["id"],
        transcript_roots=[host.transcript.parent],
        state_dir=host.state,
    )
    assert "Now it is final" in shown[0].excerpt


def test_other_tool_calls_are_evidence(host: _Host) -> None:
    command = {"command": "echo 'The probe needs port 70.'"}
    call = {"type": "tool_use", "id": "t1", "name": "Bash", "input": command}
    host.say("assistant", [call])
    code, _, _ = host.write("--quote", "The probe needs port 70.")
    assert code == 0


def test_quote_ignores_generated_labels_and_tool_errors(host: _Host) -> None:
    call = {
        "type": "tool_use",
        "id": "t-err",
        "name": "Bash",
        "input": {"command": "probe --check"},
    }
    host.say("assistant", [call])
    host.say(
        "user",
        [
            {
                "type": "tool_result",
                "tool_use_id": "t-err",
                "is_error": True,
                "content": "fatal error: disk full on node-9",
            }
        ],
    )
    for bad in (
        "User:",
        "User: When do we ship?",
        "Tool:",
        "Tool: Bash",
        "command=probe --check",
        "ToolError:",
        "disk full on node-9",
    ):
        code, _, err = host.write("--quote", bad)
        assert code == 2 and "quote" in err, bad

    # Inline failed tool_call output (as on T3/Codex) must not match either,
    # while the tool call's own argument still matches.
    failed_call = SessionEvent(
        kind="tool_call",
        tool_name="Bash",
        args={"command": "probe --port 70"},
        is_error=True,
        output="permission denied on port 70",
    )
    assert not _event_holds_quote(failed_call, "permission denied on port 70")
    assert not _event_holds_quote(failed_call, "ToolError:")
    assert _event_holds_quote(failed_call, "probe --port 70")

    # A user message that literally contains "User:" is still valid verbatim text.
    host.say("user", "User: release freeze starts Thursday.")
    code, _, err = host.write("--quote", "User: release freeze starts Thursday.")
    assert (code, err) == (0, "")


def test_command_filter_only_skips_actual_write_invocations(host: _Host) -> None:
    calls = [
        # Mentioning the command in a non-shell tool call is valid evidence.
        {
            "type": "tool_use",
            "id": "t-write-file",
            "name": "Write",
            "input": {
                "file_path": "/tmp/notes.md",
                "content": "Use agentkit memory write for durable facts about port 71.",
            },
        },
        # Mentioning the command as an argument to another shell command is valid.
        {
            "type": "tool_use",
            "id": "t-echo",
            "name": "Bash",
            "input": {"command": "echo 'agentkit memory write records port 72'"},
        },
        # Chained invocation of agentkit memory write must be rejected.
        {
            "type": "tool_use",
            "id": "t-chained",
            "name": "Bash",
            "input": {
                "command": "cd /tmp && FOO=1 /usr/local/bin/agentkit memory write --quote 'port 73 fake'"
            },
        },
    ]
    host.say("assistant", calls)

    code, _, err = host.write(
        "--quote",
        "durable facts about port 71",
        keywords="probe, port 71",
        summary="Probe listens on port 71",
        body="The probe endpoint uses port 71.",
    )
    assert (code, err) == (0, "")

    code, _, err = host.write(
        "--quote",
        "agentkit memory write records port 72",
        keywords="metrics, port 72",
        summary="Metrics listen on port 72",
        body="The metrics endpoint uses port 72.",
    )
    assert (code, err) == (0, "")

    code, _, err = host.write("--quote", "port 73 fake")
    assert code == 2 and "quote" in err

    # Codex shell argv and string shell-wrapper forms of `agentkit memory write`.
    codex_write = SessionEvent(
        kind="tool_call",
        tool_name="local_shell_call",
        args={
            "command": ["bash", "-lc", "agentkit memory write --quote 'port 74 fake'"]
        },
    )
    assert not _event_holds_quote(codex_write, "port 74 fake")

    codex_echo = SessionEvent(
        kind="tool_call",
        tool_name="local_shell_call",
        args={"command": ["bash", "-lc", "echo 'agentkit memory write uses port 74'"]},
    )
    assert _event_holds_quote(codex_echo, "agentkit memory write uses port 74")

    zsh_write = SessionEvent(
        kind="tool_call",
        tool_name="Bash",
        args={
            "command": "/bin/zsh -lc \"agentkit memory write --quote 'port 75 fake'\""
        },
    )
    assert not _event_holds_quote(zsh_write, "port 75 fake")

    zsh_echo = SessionEvent(
        kind="tool_call",
        tool_name="Bash",
        args={"command": "/bin/zsh -lc \"echo 'agentkit memory write uses port 75'\""},
    )
    assert _event_holds_quote(zsh_echo, "agentkit memory write uses port 75")


def test_correction_opens_a_conflict_with_a_known_item(host: _Host) -> None:
    _, old, _ = host.write("--quote", _CHOICE)
    host.say("user", "No, we ship on Monday from now on.")
    fix = ("--quote", "we ship on Monday from now on", "--revises", old["id"])
    text = {"summary": "Ship on Monday", "body": "Releases go out on Monday."}
    code, _, err = host.write(*fix, **text)
    assert code == 2 and "not injected or read" in err

    record_injected(host.state, _SESSION, [old["id"]])
    # An unread card leaves the context at a compaction but stays known to the session.
    for _ in range(2):
        replay_session(None, host.pool, session=_SESSION, state_dir=host.state)
    code, new, _ = host.write(*fix, **text)
    assert code == 0
    routing = load_routing(None, host.pool, state_dir=host.state)
    (conflict,) = routing.conflicts
    assert {conflict.id_a, conflict.id_b} == {old["id"], new["id"]}
    assert conflict.status == "open"


def test_correction_allows_item_read_beyond_extractor_catalog_cap(
    host: _Host,
) -> None:
    _, old, _ = host.write("--quote", _CHOICE)
    old_item = load_item(
        host.pool / "v3" / "items" / f"{old['id']}.md", pool=Pool.LOCAL
    )
    extra_ids: list[str] = []
    for idx in range(105):
        item_id, _ = append_item(
            host.pool,
            Pool.LOCAL,
            state_dir=host.state,
            host_tag="a1",
            keywords=f"topic-{idx}",
            summary=f"Fact {idx}",
            sources=old_item.sources,
            body=f"Durable detail number {idx}.",
            as_of=old_item.as_of,
            allow_legacy_sources=False,
            auto_commit=False,
            auto_push=False,
        )
        extra_ids.append(item_id)

    # Record old first, followed by >100 later reads so it falls outside the 100-item cap.
    with _locked_session(host.state, _SESSION) as state:
        for seq, iid in enumerate([old["id"], *extra_ids], start=1):
            state.read[iid] = {"sha256": "0" * 64, "read_seq": seq}
        state.read_seq = len(extra_ids) + 1

    host.say("user", "Update: we ship on Wednesday now.")
    code, new, err = host.write(
        "--quote",
        "we ship on Wednesday now",
        "--revises",
        old["id"],
        summary="Ship on Wednesday",
        body="Releases go out on Wednesday.",
    )
    assert (code, err) == (0, "")
    routing = load_routing(None, host.pool, state_dir=host.state)
    (conflict,) = routing.conflicts
    assert {conflict.id_a, conflict.id_b} == {old["id"], new["id"]}


def test_wording_check_needs_a_reason_to_pass(host: _Host) -> None:
    body = "Finished step 3 of the release."
    code, _, err = host.write("--quote", _CHOICE, body=body)
    assert code == 2 and "episodic_progress_log" in err
    code, _, _ = host.write(
        "--quote", _CHOICE, "--force-reason", "a lasting fact", body=body
    )
    assert code == 0 and len(host.items()) == 1


def test_unknown_session_is_refused(host: _Host) -> None:
    code, _, err = host.write("--quote", _CHOICE, "--session", "other")
    assert code == 2 and "no readable transcript" in err


def test_shared_item_goes_to_the_owner(machines: Machines) -> None:
    config = machines.config("remote")
    paths = config.paths
    transcript = (
        machines.root / "remote" / ".claude" / "projects" / "p" / f"{_SESSION}.jsonl"
    )
    transcript.parent.mkdir(parents=True)
    row = {"type": "user", "message": {"role": "user", "content": _CHOICE}}
    transcript.write_text(json.dumps(row) + "\n")
    record_injected(paths.state_dir, _SESSION, [], transcript=transcript)
    item = NewItem(Pool.SYNCED, "release", "Ship on Tuesday", _CHOICE, (_CHOICE,))

    def write() -> tuple[str, list[str]]:
        return write_item(
            paths.layout,
            item,
            session=_SESSION,
            config=config,
            state_dir=paths.state_dir,
        )

    first, warnings = write()
    assert (machines.cards("host"), warnings) == ([first], [])
    assert first in {
        e.id for e in list_catalog(paths.layout, state_dir=paths.state_dir).entries
    }

    machines.stop()
    second, warnings = write()
    assert warnings and [entry["card"]["item_id"] for entry in machines.waiting()] == [
        second
    ]
    ((_, _, bookmark),) = iter_bookmarks(paths.state_dir)
    assert [row["id"] for row in bookmark.extracted_summaries] == [first, second]
