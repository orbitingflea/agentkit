from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from agentkit.task import (
    TaskEvent,
    TaskStore,
    TaskWatcher,
    ValidationError,
    default_root,
)
from agentkit.task._cli import main


def _create_full(root: Path, monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.delenv("AGENTKIT_TASK_PROJECT", raising=False)
    monkeypatch.setattr("sys.stdin", io.StringIO("body line 1\nbody line 2\n"))
    return main(
        [
            "create",
            "--root",
            str(root),
            "--title",
            "Write tests",
            "--overview",
            "Exercise the CLI end to end.",
            "--project",
            "core",
            "--thread",
            "slack:1",
            "--status",
            "starting",
            "--body",
            "-",
            "--json",
        ]
    )


def _block(root: Path) -> int:
    return main(
        [
            "update",
            "t-1",
            "--root",
            str(root),
            "--state",
            "blocked",
            "--ask",
            "Ship now?",
            "--json",
        ]
    )


def test_cli_root_flag_before_or_after_subcommand(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _create_full(tmp_path, monkeypatch) == 0
    created = json.loads(capsys.readouterr().out)
    assert created["task_id"] == "t-1"
    assert created["old"] is None
    assert created["notify"] is False
    assert created["new"]["body"] == "body line 1\nbody line 2\n"
    assert created["new"]["projects"] == ["core"]
    assert created["new"]["overview"] == "Exercise the CLI end to end."

    assert main(["--root", str(tmp_path), "list"]) == 0
    out = capsys.readouterr().out.strip()
    assert out == "t-1  todo  Write tests  [core]  thread:slack:1  status: starting"


def test_cli_block_notifies_and_show_prints_text(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _create_full(tmp_path, monkeypatch) == 0
    capsys.readouterr()

    assert _block(tmp_path) == 0
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["notify"] is True
    assert blocked["new"]["ask"] == "Ship now?"

    assert main(["show", "t-1", "--root", str(tmp_path)]) == 0
    shown = capsys.readouterr().out
    assert "ask: Ship now?" in shown
    assert "title: Write tests\noverview: Exercise the CLI end to end.\n" in shown
    assert "body line 1\nbody line 2\n" in shown


def test_cli_clear_flags_and_done_hidden_from_default_list(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _create_full(tmp_path, monkeypatch) == 0
    assert _block(tmp_path) == 0
    capsys.readouterr()

    rc = main(
        [
            "update",
            "t-1",
            "--root",
            str(tmp_path),
            "--state",
            "done",
            "--clear-status",
            "--clear-thread",
            "--clear-projects",
            "--json",
        ]
    )
    assert rc == 0
    done = json.loads(capsys.readouterr().out)
    assert done["notify"] is False
    assert done["new"]["ask"] is None
    assert done["new"]["status"] is None
    assert done["new"]["thread_key"] is None
    assert done["new"]["projects"] == []

    assert main(["list", "--root", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == []
    assert main(["list", "--root", str(tmp_path), "--all", "--json"]) == 0
    assert [t["id"] for t in json.loads(capsys.readouterr().out)] == ["t-1"]


def test_cli_delete_emits_task_event_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _create_full(tmp_path, monkeypatch) == 0
    capsys.readouterr()

    assert main(["delete", "t-1", "--root", str(tmp_path), "--json"]) == 0
    deleted = json.loads(capsys.readouterr().out)
    assert deleted["task_id"] == "t-1"
    assert deleted["new"] is None
    assert deleted["notify"] is False


def test_cli_env_project_default_and_no_project(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGENTKIT_TASK_ROOT", str(tmp_path))
    monkeypatch.setenv("AGENTKIT_TASK_PROJECT", "alpha, beta")

    assert (
        main(["create", "--overview", "Overview.", "--title", "Uses env", "--json"])
        == 0
    )
    ev1 = json.loads(capsys.readouterr().out)
    assert ev1["new"]["projects"] == ["alpha", "beta"]

    assert (
        main(
            [
                "create",
                "--overview",
                "Overview.",
                "--title",
                "Explicit",
                "--project",
                "gamma",
                "--json",
            ]
        )
        == 0
    )
    ev2 = json.loads(capsys.readouterr().out)
    assert ev2["new"]["projects"] == ["gamma"]

    assert (
        main(
            [
                "create",
                "--overview",
                "Overview.",
                "--title",
                "None",
                "--no-project",
                "--json",
            ]
        )
        == 0
    )
    ev3 = json.loads(capsys.readouterr().out)
    assert ev3["new"]["projects"] == []


def test_cli_errors_return_nonzero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["show", "t-99", "--root", str(tmp_path)]) == 1
    assert "task not found" in capsys.readouterr().err

    assert (
        main(
            [
                "create",
                "--root",
                str(tmp_path),
                "--overview",
                "Overview.",
                "--title",
                "One",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.strip() == "t-1"

    assert main(["update", "t-1", "--root", str(tmp_path)]) == 1
    assert "at least one field flag" in capsys.readouterr().err

    assert main(["update", "t-1", "--root", str(tmp_path), "--state", "blocked"]) == 1
    assert "requires a non-empty ask" in capsys.readouterr().err


def test_default_root_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AGENTKIT_TASK_ROOT", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", "relative/dir")
    assert default_root() == Path.home() / ".local" / "share" / "agentkit-task"

    monkeypatch.setenv("XDG_DATA_HOME", f" {tmp_path / 'xdg'}")
    assert default_root() == Path.home() / ".local" / "share" / "agentkit-task"

    spaced_xdg = f"{tmp_path / 'xdg'} "
    monkeypatch.setenv("XDG_DATA_HOME", spaced_xdg)
    assert default_root() == Path(spaced_xdg) / "agentkit-task"

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert default_root() == tmp_path / "xdg" / "agentkit-task"

    spaced_root = f"{tmp_path / 'explicit'} "
    monkeypatch.setenv("AGENTKIT_TASK_ROOT", spaced_root)
    assert default_root() == Path(spaced_root)

    monkeypatch.setenv("AGENTKIT_TASK_ROOT", "   ")
    with pytest.raises(ValidationError, match="AGENTKIT_TASK_ROOT"):
        default_root()


def test_cli_watch_exits_zero_on_keyboard_interrupt(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert (
        main(
            [
                "create",
                "--root",
                str(tmp_path),
                "--overview",
                "Overview.",
                "--title",
                "Seed",
            ]
        )
        == 0
    )
    capsys.readouterr()

    original_poll = TaskWatcher.poll
    calls = 0

    def _poll_once(self: TaskWatcher) -> list[TaskEvent]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return original_poll(self)
        raise KeyboardInterrupt

    monkeypatch.setattr(TaskWatcher, "poll", _poll_once)
    rc = main(
        ["watch", "--root", str(tmp_path), "--emit-initial", "--interval", "0.01"]
    )
    assert rc == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["task_id"] == "t-1"


def test_cli_non_watch_propagates_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _InterruptStdin:
        def read(self) -> str:
            raise KeyboardInterrupt

    monkeypatch.setattr("sys.stdin", _InterruptStdin())
    with pytest.raises(KeyboardInterrupt):
        main(
            [
                "create",
                "--root",
                str(tmp_path),
                "--overview",
                "Overview.",
                "--title",
                "Abort",
                "--body",
                "-",
            ]
        )


def test_cli_invalid_utf8_stdin_returns_one(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BadUtf8Stdin:
        def read(self) -> str:
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    monkeypatch.setattr("sys.stdin", _BadUtf8Stdin())
    rc = main(
        [
            "create",
            "--root",
            str(tmp_path),
            "--overview",
            "Overview.",
            "--title",
            "Bad",
            "--body",
            "-",
        ]
    )
    assert rc == 1
    assert "not valid UTF-8" in capsys.readouterr().err


@pytest.mark.parametrize("env_val", ["\t", "\n", "alpha\t", "alpha,\x0b,beta"])
def test_cli_env_project_rejects_control_chars(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    env_val: str,
) -> None:
    monkeypatch.setenv("AGENTKIT_TASK_PROJECT", env_val)
    rc = main(
        [
            "create",
            "--root",
            str(tmp_path),
            "--overview",
            "Overview.",
            "--title",
            "Env bad",
        ]
    )
    assert rc == 1
    assert "control characters" in capsys.readouterr().err


def test_cli_watch_rejects_huge_interval_before_scanning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "t-1.md").write_text("corrupt", encoding="utf-8")
    rc = main(["watch", "--root", str(tmp_path), "--interval", "1e20"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "interval" in err
    assert "t-1.md" not in err


def _create_titled(root: Path, title: str) -> int:
    return main(
        ["create", "--root", str(root), "--overview", "Overview.", "--title", title]
    )


def test_cli_rejects_oversized_title_without_creating_root(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing_root = tmp_path / "missing"
    rc = _create_titled(missing_root, "t" * 73)
    assert rc == 1
    assert "title exceeds 60 characters (got 73). Raise the abstraction level" in (
        capsys.readouterr().err
    )
    assert not missing_root.exists()

    rc = _create_titled(tmp_path, "t" * 72)
    assert rc == 0
    assert capsys.readouterr().out.strip() == "t-1"


@pytest.mark.parametrize(
    ("flags", "stdin", "message"),
    [
        (
            ["--overview", "o" * 481],
            "",
            "overview exceeds 400 characters (got 481). Raise the abstraction",
        ),
        (
            ["--status", "s" * 181],
            "",
            "status exceeds 150 characters (got 181). Keep wording natural",
        ),
        (
            ["--state", "blocked", "--ask", "a" * 181],
            "",
            "ask exceeds 150 characters (got 181). Keep wording natural",
        ),
        (
            ["--body", "-"],
            "b" * 6_001,
            "body exceeds maximum length of 5000 characters (got 6001)",
        ),
    ],
    ids=["overview", "status", "ask", "body"],
)
def test_cli_update_rejects_oversized_field_without_modifying_store(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
    stdin: str,
    message: str,
) -> None:
    rc = _create_titled(tmp_path, "t" * 72)
    assert rc == 0
    capsys.readouterr()
    before = (tmp_path / "t-1.md").read_text(encoding="utf-8")

    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    assert main(["update", "t-1", "--root", str(tmp_path), *flags]) == 1
    assert message in capsys.readouterr().err
    assert (tmp_path / "t-1.md").read_text(encoding="utf-8") == before


def test_cli_create_requires_overview_and_update_replaces_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["create", "--root", str(tmp_path), "--title", "No overview"])
    assert exc_info.value.code == 2
    assert "--overview" in capsys.readouterr().err
    assert not tmp_path.joinpath("t-1.md").exists()

    assert (
        main(["create", "--root", str(tmp_path), "--title", "T", "--overview", " "])
        == 1
    )
    assert "overview must be non-empty" in capsys.readouterr().err

    assert (
        main(["create", "--root", str(tmp_path), "--title", "T", "--overview", "A."])
        == 0
    )
    capsys.readouterr()
    assert main(["update", "t-1", "--root", str(tmp_path), "--overview", "B."]) == 0
    capsys.readouterr()
    assert main(["show", "t-1", "--root", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["overview"] == "B."


def test_cli_show_legacy_task_omits_overview(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "t-1.md").write_text(
        "---\nid: t-1\ntitle: Legacy\nstate: todo\n"
        "created_at: 2026-11-28T22:00:00Z\nupdated_at: 2026-11-28T22:00:00Z\n---\n",
        encoding="utf-8",
    )
    assert main(["show", "t-1", "--root", str(tmp_path)]) == 0
    assert "overview" not in capsys.readouterr().out


def test_cli_watch_rollup_thread_initial_batch_and_updates(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for flags in (
        ["--title", "Z done", "--state", "done", "--thread", "z"],
        ["--title", "A prog", "--state", "in_progress", "--thread", "a"],
        ["--title", "A blk", "--state", "blocked", "--ask", "Ok?", "--thread", "a"],
        ["--title", "Unlinked", "--state", "todo"],
    ):
        assert (
            main(["create", "--root", str(tmp_path), "--overview", "O.", *flags]) == 0
        )
    capsys.readouterr()

    original_poll = TaskWatcher.poll_thread_rollup
    calls = 0

    def _scripted_poll(self: TaskWatcher) -> dict[str, str] | None:
        nonlocal calls
        calls += 1
        if calls == 1:
            return original_poll(self)
        if calls == 2:
            (tmp_path / "t-1.md").write_text("corrupt", encoding="utf-8")
            return original_poll(self)
        if calls == 3:
            (tmp_path / "t-1.md").unlink()
            TaskStore(tmp_path).delete("t-3")
            return original_poll(self)
        raise KeyboardInterrupt

    monkeypatch.setattr(TaskWatcher, "poll_thread_rollup", _scripted_poll)
    rc = main(
        [
            "watch",
            "--root",
            str(tmp_path),
            "--rollup",
            "thread",
            "--require-root",
            "--interval",
            "0.01",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out.splitlines() == [
        '{"a": "blocked", "z": "done"}',
        '{"a": "in_progress"}',
    ]
    assert "t-1.md" in captured.err


def test_cli_watch_rollup_empty_existing_root_emits_empty_object(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_poll = TaskWatcher.poll_thread_rollup
    calls = 0

    def _poll_once(self: TaskWatcher) -> dict[str, str] | None:
        nonlocal calls
        calls += 1
        if calls == 1:
            return original_poll(self)
        raise KeyboardInterrupt

    monkeypatch.setattr(TaskWatcher, "poll_thread_rollup", _poll_once)
    rc = main(
        [
            "watch",
            "--root",
            str(tmp_path),
            "--rollup",
            "thread",
            "--require-root",
            "--interval",
            "0.01",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out == "{}\n"
    assert captured.err == ""


def test_cli_watch_require_root_failures_exit_nonzero_with_empty_stdout(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = tmp_path / "missing"
    for extra in (["--rollup", "thread"], []):
        rc = main(["watch", "--root", str(missing), "--require-root", *extra])
        assert rc == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "does not exist" in captured.err

    not_a_dir = tmp_path / "plain.txt"
    not_a_dir.write_text("hi", encoding="utf-8")
    rc = main(
        ["watch", "--root", str(not_a_dir), "--rollup", "thread", "--require-root"]
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "not a directory" in captured.err

    bad_root = tmp_path / "bad_initial"
    assert (
        main(
            [
                "create",
                "--root",
                str(bad_root),
                "--overview",
                "O.",
                "--title",
                "Valid",
                "--thread",
                "th-1",
            ]
        )
        == 0
    )
    capsys.readouterr()
    (bad_root / "t-2.md").write_text("corrupt", encoding="utf-8")
    rc = main(
        ["watch", "--root", str(bad_root), "--rollup", "thread", "--require-root"]
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "t-2.md" in captured.err

    vanishing = tmp_path / "vanishing"
    vanishing.mkdir()
    original_poll = TaskWatcher.poll_thread_rollup
    calls = 0

    def _vanish_on_second(self: TaskWatcher) -> dict[str, str] | None:
        nonlocal calls
        calls += 1
        if calls == 2:
            vanishing.rmdir()
        return original_poll(self)

    monkeypatch.setattr(TaskWatcher, "poll_thread_rollup", _vanish_on_second)
    rc = main(
        [
            "watch",
            "--root",
            str(vanishing),
            "--rollup",
            "thread",
            "--require-root",
            "--interval",
            "0.01",
        ]
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert captured.out == "{}\n"
    assert "does not exist" in captured.err


def test_cli_update_expected_revision(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = str(tmp_path)
    assert (
        main(["create", "--root", root, "--overview", "O.", "--title", "CAS", "--json"])
        == 0
    )
    rev1 = json.loads(capsys.readouterr().out)["new"]["revision"]
    assert rev1 == 1

    assert (
        main(["update", "t-1", "--root", root, "--expected-revision", str(rev1)]) == 1
    )
    assert "at least one field flag" in capsys.readouterr().err

    assert (
        main(
            [
                "update",
                "t-1",
                "--root",
                root,
                "--status",
                "fresh",
                "--expected-revision",
                str(rev1),
                "--json",
            ]
        )
        == 0
    )
    rev2 = json.loads(capsys.readouterr().out)["new"]["revision"]
    assert rev2 == 2
    before = (tmp_path / "t-1.md").read_text(encoding="utf-8")

    rc = main(
        [
            "update",
            "t-1",
            "--root",
            root,
            "--status",
            "stale",
            "--expected-revision",
            str(rev1),
        ]
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "1" in err and "2" in err
    assert (tmp_path / "t-1.md").read_text(encoding="utf-8") == before

    assert main(["show", "t-1", "--root", root]) == 0
    assert "revision: 2\n" in capsys.readouterr().out
