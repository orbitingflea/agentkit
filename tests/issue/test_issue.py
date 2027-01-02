"""Tests for the issue tracker on its owner, over HTTP, and on the command line."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from agentkit import cli
from agentkit._issue_tracker import (
    IssueError,
    IssueFolder,
    IssueNotFoundError,
    IssueServer,
    IssueTracker,
    ValidationError,
    default_root,
    open_tracker,
    tracker_key,
)
from agentkit._issue_tracker._client import RemoteTracker
from agentkit._store_access._tokens import issue_token, write_client_config

_SRC = Path(__file__).resolve().parents[2] / "src"


@pytest.fixture(autouse=True)
def _home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("AGENTKIT_STORE_CONFIG", str(tmp_path / "store.json"))


def _config_path() -> Path:
    return Path(os.environ["XDG_CONFIG_HOME"]) / "agentkit-issue/config.toml"


def _use_owner(url: str) -> None:
    config = _config_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    escaped = url.replace("\x7f", "\\u007f")
    config.write_text(f'url = "{escaped}"\n', encoding="utf-8")


@pytest.fixture
def owner_folder(tmp_path: Path) -> Iterator[Path]:
    """Serve a folder of another machine, and make this machine its client."""
    root = tmp_path / "owner/issues"
    tokens = tmp_path / "tokens.json"
    write_client_config(
        tmp_path / "store.json", "http://store.invalid", issue_token(tokens, "laptop")
    )
    server = IssueServer(("127.0.0.1", 0), root=root, tokens_path=tokens)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        _use_owner(f"http://127.0.0.1:{server.server_address[1]}")
        yield root
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture(params=["owner", "client"])
def tracker(request: pytest.FixtureRequest) -> IssueTracker:
    if request.param == "client":
        request.getfixturevalue("owner_folder")
    return open_tracker()


def test_issue_life(tracker: IssueTracker) -> None:
    assert tracker.find() == []
    body = "\nLine “1”\r\n---\n\nid: x\n\u2028\n"
    first = tracker.create(repo="Acme/App", title=" Bad\n cast ", body=body)
    assert (first.id, first.repo, first.title) == ("i-1", "acme/app", "Bad cast")
    assert (first.state, first.labels) == ("open", ())
    assert first.body == "Line “1”\n---\n\nid: x\n\u2028"
    assert tracker.get("i-1") == first

    second = tracker.create(repo="acme/web", title="Slow", labels=["nit", "nit"])
    assert (second.id, second.labels, second.body) == ("i-2", ("nit",), "")
    assert tracker.find() == [first, second]
    assert tracker.find(repo="ACME/app") == [first]
    assert tracker.find(label="nit") == [second]
    assert tracker.find(label="") == []

    closed = tracker.update("i-1", state="closed")
    assert (closed.state, closed.title, closed.body) == (
        "closed",
        "Bad cast",
        first.body,
    )
    assert tracker.find() == [second]
    assert tracker.find(state="closed") == [closed]
    assert tracker.find(state=None) == [closed, second]

    changed = tracker.update("i-2", title="Slower", body="Why", labels=[])
    assert (changed.title, changed.body, changed.labels) == ("Slower", "Why", ())
    assert changed.created_at == second.created_at


def test_same_text_is_one_issue(tracker: IssueTracker) -> None:
    first = tracker.create(repo="acme/app", title="Bad", body="Text\n")
    closed = tracker.update(first.id, state="closed")
    assert tracker.create(repo="acme/app", title="Bad", body="Text") == closed
    assert tracker.create(repo="acme/app", title="Bad", body="Other").id == "i-2"


def test_bad_requests_change_nothing(tracker: IssueTracker) -> None:
    fields: dict[str, Any]
    for fields in (
        {"repo": "app", "title": "Bad"},
        {"repo": "acme/app", "title": " \n"},
        {"repo": "acme/app", "title": "Bad", "labels": [""]},
        {"repo": "acme/app", "title": "Bad", "labels": "nit"},
        {"repo": "acme/app", "title": "Bad", "body": "\ud800"},
    ):
        with pytest.raises(ValidationError):
            tracker.create(**fields)
    issue = tracker.create(repo="acme/app", title="Bad")
    state: Any = "done"
    with pytest.raises(ValidationError):
        tracker.update("i-1", state=state)
    bad_labels: Any = "nit"
    with pytest.raises(ValidationError):
        tracker.update("i-1", labels=bad_labels)
    for bad in ("1", "i-01", "../i-1", ""):
        with pytest.raises(IssueError):
            tracker.get(bad)
    for call in (tracker.get, tracker.update):
        with pytest.raises(IssueNotFoundError, match="no issue i-9"):
            call("i-9")
    assert tracker.find(state=None) == [issue]


def test_bad_local_mutations_do_not_create_root() -> None:
    tracker = open_tracker()
    with pytest.raises(ValidationError):
        tracker.create(repo="bad", title="Nope")
    with pytest.raises(ValidationError):
        tracker.update("../bad", title="Nope")
    with pytest.raises(IssueNotFoundError, match="no issue i-9"):
        tracker.update("i-9", title="Nope")
    assert not default_root().exists()


def test_one_document_per_issue() -> None:
    open_tracker().create(repo="acme/app", title='Say "é"', body="Text", labels=["nit"])
    document = (default_root() / "i-1.md").read_text(encoding="utf-8")
    created = document.split("created_at: ")[1].split("\n")[0]
    assert document == (
        '---\nid: "i-1"\nrepo: "acme/app"\ntitle: "Say \\"é\\""\nstate: "open"\n'
        f'labels: ["nit"]\ncreated_at: {created}\nupdated_at: {created}\n---\nText\n'
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('state: "open"', "state: open"),
        ('state: "open"', 'state: "done"'),
        ('state: "open"', 'state: "open"\nstate: "closed"'),
        ('state: "open"', 'state: "open"\nbody: "override"'),
        ('state: "open"\n', ""),
        ('id: "i-1"', 'id: "i-2"'),
        ("---\n", ""),
        ("Bad", "\udcff"),
    ],
)
def test_a_damaged_document_is_named(old: str, new: str) -> None:
    tracker = open_tracker()
    tracker.create(repo="acme/app", title="Bad")
    path = default_root() / "i-1.md"
    text = path.read_text(encoding="utf-8").replace(old, new)
    path.write_bytes(text.encode(errors="surrogateescape"))
    for call in (tracker.find, lambda: tracker.create(repo="acme/app", title="New")):
        with pytest.raises(IssueError, match=r"i-1\.md: "):
            call()


def test_a_document_saved_with_windows_line_ends_is_the_same() -> None:
    issue = open_tracker().create(repo="acme/app", title="Bad", body="One\nTwo")
    path = default_root() / "i-1.md"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert open_tracker().find() == [issue]


def test_parallel_writers_get_their_own_ids(owner_folder: Path) -> None:
    trackers = [open_tracker(), IssueFolder(owner_folder)] * 10

    def _create(job: tuple[int, IssueTracker]) -> str:
        number, tracker = job
        return tracker.create(repo="acme/app", title=f"Bug {number}").id

    with ThreadPoolExecutor(8) as pool:
        ids = set(pool.map(_create, enumerate(trackers)))
    assert ids == {f"i-{number}" for number in range(1, 21)}


def test_a_client_keeps_no_copy_and_reports_its_owner(
    owner_folder: Path, tmp_path: Path
) -> None:
    open_tracker().create(repo="acme/app", title="Bad")
    assert (owner_folder / "i-1.md").is_file()
    assert not default_root().exists()

    write_client_config(tmp_path / "store.json", "http://store.invalid", "wrong")
    with pytest.raises(IssueError, match="invalid bearer token"):
        open_tracker().find()
    _use_owner("http://127.0.0.1:1")
    with pytest.raises(IssueError, match=r"issue owner http://127\.0\.0\.1:1: "):
        open_tracker().find()


def test_only_the_owner_serves(capsys: pytest.CaptureFixture[str]) -> None:
    _use_owner("http://owner.invalid")
    assert cli.main(["issue", "serve", "--tokens", "tokens.json"]) == 1
    assert "http://owner.invalid" in capsys.readouterr().err


@pytest.mark.parametrize(
    "url",
    [
        "",
        "issue-host:8767",
        "http://",
        "http://user:s3cr3t@owner.invalid:8767",
        "https://token@owner.invalid:8767",
        "http://@owner.invalid:8767",
        "http://user:s3cr3t@[::1",
        "http://owner.invalid:8767?",
        "http://owner.invalid:8767#",
        "http://owner.invalid:8767?token=s3cr3t",
        "http://owner.invalid:8767#frag",
        "http://owner.invalid:notaport",
        "http://owner.invalid:0",
        "http://owner..invalid:8767",
        "http://owner.invalid/café",
        "http://owner.invalid\x7f",
    ],
)
def test_config_mistakes_are_errors(url: str) -> None:
    _use_owner(url)
    with pytest.raises(IssueError, match=r"config\.toml: expected only `url`") as info:
        open_tracker()
    assert "s3cr3t" not in str(info.value)
    with pytest.raises(IssueError) as client_info:
        RemoteTracker(url)
    assert "s3cr3t" not in str(client_info.value)


def test_invalid_utf8_config_is_an_issue_error() -> None:
    config = _config_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_bytes(b"\xff\xfe")
    with pytest.raises(IssueError, match=r"config\.toml: "):
        open_tracker()


def test_a_config_link_to_nothing_does_not_make_an_owner() -> None:
    config = _config_path()
    config.parent.mkdir(parents=True)
    config.symlink_to("missing.toml")
    with pytest.raises(IssueError, match=r"config\.toml: "):
        open_tracker()


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="POSIX non-root chmod test",
)
def test_inaccessible_config_dir_does_not_make_an_owner() -> None:
    _use_owner("http://owner.invalid:8767")
    config_dir = _config_path().parent
    config_dir.chmod(0o000)
    try:
        with pytest.raises(IssueError, match=r"config\.toml: "):
            open_tracker()
    finally:
        config_dir.chmod(0o700)


def test_windows_can_load_the_tracker() -> None:
    script = (
        "import ctypes, os, socket, subprocess, sys, tempfile, types, urllib.request\n"
        "os.O_BINARY = os.O_NOINHERIT = 0\n"
        "sys.modules.update(fcntl=None, msvcrt=types.ModuleType('msvcrt'))\n"
        "sys.platform = 'win32'\n"
        "import agentkit._issue_tracker as tracker\n"
        "import agentkit._issue_tracker._client\n"
        "import agentkit._store_access._client\n"
        "import agentkit._store_access._tokens\n"
        "import agentkit.agent._file_lock\n"
        "import agentkit.issue._cli\n"
        "for name in tracker.__all__:\n"
        "    getattr(tracker, name)\n"
    )
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            filter(None, [str(_SRC), os.environ.get("PYTHONPATH")])
        ),
    }
    env.pop("AGENT_LAUNCH_HOOK", None)
    env.pop("AGENTKIT_LAUNCH_HOOK", None)
    subprocess.run([sys.executable, "-c", script], env=env, check=True)


def test_command_line(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def _run(*args: str) -> str:
        assert cli.main(["issue", *args]) == 0
        return capsys.readouterr().out

    text = tmp_path / "body.md"
    text.write_text("From a file\n", encoding="utf-8")
    created = _run(
        *("create", "--repo", "acme/app", "--title", "Bad"),
        *("--label", "nit", "--body-file", str(text)),
    )
    assert created == "i-1 open acme/app [nit] Bad\n"
    monkeypatch.setattr("sys.stdin", io.StringIO("From stdin"))
    _run("create", "--repo", "acme/web", "--title", "Slow", "--body-file", "-")
    assert _run("list", "--repo", "acme/web") == "i-2 open acme/web Slow\n"
    assert _run("show", "i-2").endswith("\n---\nFrom stdin\n")
    assert _run("close", "i-1", "i-2").count(" closed ") == 2
    assert _run("list") == ""
    assert _run("reopen", "i-1") == created
    assert _run("update", "i-1", "--title", "Worse", "--label", "important") == (
        "i-1 open acme/app [important] Worse\n"
    )
    issues = json.loads(_run("list", "--state", "all", "--json"))
    assert [(i["id"], i["body"]) for i in issues] == [
        ("i-1", "From a file"),
        ("i-2", "From stdin"),
    ]
    assert cli.main(["issue", "show", "i-9"]) == 1
    assert capsys.readouterr().err == "agentkit issue: no issue i-9\n"


def test_tracker_key_normalizes_local_and_remote_trackers(tmp_path: Path) -> None:
    folder = tmp_path / "issues"
    assert tracker_key(IssueFolder(folder)) == folder.resolve().as_uri()
    assert tracker_key(RemoteTracker("HTTP://Issue-Host:80/")) == "http://issue-host"
    assert (
        tracker_key(RemoteTracker("https://ISSUE-HOST:443/Api/"))
        == "https://issue-host/Api"
    )
    assert tracker_key(RemoteTracker("http://[::1]:8767/")) == "http://[::1]:8767"

    class _Custom:
        def create(self, **_: Any) -> Any: ...
        def get(self, issue_id: str) -> Any: ...
        def find(self, **_: Any) -> list[Any]: ...
        def update(self, issue_id: str, **_: Any) -> Any: ...

    assert tracker_key(_Custom()) is None
