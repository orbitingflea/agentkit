from __future__ import annotations

import contextlib
import json
import shutil
import threading
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest

from agentkit.agent import FileSessionTarget
from agentkit.memory import (
    CompactorConfig,
    ConfigError,
    ExtractorConfig,
    HostConfig,
    HostIdentity,
    HostPaths,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    SeatProfile,
    StoreLayout,
    ValidationError,
    WriteLintConfig,
    _extract,
    append_item,
    extract_session,
    init_v3_pool,
    lint_store,
    load_host_paths,
    show_source,
)
from agentkit.memory._bookmarks import REVIEW_NEEDED_FILENAME, iter_bookmarks
from agentkit.memory._cli import main as cli_main
from agentkit.memory._compactor_due import spawn_due_compactors
from agentkit.memory._compactor_tool_state import verify_requested_sources
from agentkit.memory._drain import drain_all
from agentkit.memory._pool_server import PoolServer
from agentkit.memory._pool_sync import PoolSnapshot, sync_shared_pool
from agentkit.store import (
    StoreClient,
    StoreHttpError,
    issue_token,
    serve,
    write_client_config,
)

_SHARED = "The shared fact is that water boils at one hundred degrees."
_LOCAL = "The local fact is that this machine keeps its cache on disk."


@dataclass
class Machines:
    root: Path
    token: str
    store_url: str
    pool_url: str = ""
    server: PoolServer | None = None
    threads: list[threading.Thread] = field(default_factory=list)

    def paths(self, name: str) -> HostPaths:
        return HostPaths(
            layout=StoreLayout(
                synced=self.root / name / "shared", local=self.root / name / "local"
            ),
            state_dir=self.root / name / "state",
            synced_url=self.pool_url if name != "host" else None,
        )

    def config(self, name: str) -> HostConfig:
        seat = SeatProfile(name="fake", runner="fake", model="fake")
        return HostConfig(
            host=HostIdentity(id=name, tag="b2"),
            paths=self.paths(name),
            extractor=ExtractorConfig(profile=seat, idle_fallback_seconds=0.0),
            write_lint=WriteLintConfig(enabled=False),
            compactor=CompactorConfig(),
            custom_runners={},
        )

    def start(self) -> None:
        port = int(self.pool_url.rpartition(":")[2]) if self.pool_url else 0
        self.server = PoolServer(
            ("127.0.0.1", port),
            paths=self.paths("host"),
            tokens_path=self.root / "tokens.json",
        )
        self.pool_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        _start(self.server, self.threads)

    def stop(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None

    def cards(self, name: str, pool: str = "shared") -> list[str]:
        folder = self.root / name / pool / "v3" / "items"
        return sorted(path.stem for path in folder.glob("*.md"))

    def waiting(self) -> list[dict[str, Any]]:
        folder = self.root / "remote" / "state" / "outbox"
        return [json.loads(path.read_bytes()) for path in sorted(folder.glob("*"))]

    def sync(self) -> list[str]:
        paths = self.paths("remote")
        return sync_shared_pool(paths, paths.state_dir).warnings

    def extract(self, session: str, *drafts: tuple[str, str]) -> Any:
        path = self.root / "remote" / ".claude" / "projects" / "p" / f"{session}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {"type": "user", "message": {"role": "user", "content": text}}
            for _, text in drafts
        ]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

        def run(_request: OrganizerRequest) -> OrganizerResult:
            reply = [
                {
                    "pool": pool,
                    "keywords": "fact",
                    "summary": text,
                    "body": text,
                    "evidence": [{"line_start": n, "line_end": n, "quote": text}],
                    "revises": [],
                }
                for n, (pool, text) in enumerate(drafts, 1)
            ]
            return OrganizerResult(reply=json.dumps(reply))

        config = self.config("remote")
        return extract_session(
            config.paths.layout.synced,
            config.paths.layout.local,
            targets=[FileSessionTarget.from_input(path)],
            config=config,
            state_dir=config.paths.state_dir,
            runner_override={"fake": run},
            auto_commit=False,
        )


def _start(server: Any, threads: list[threading.Thread]) -> None:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    threads.append(thread)


def _session(number: int) -> str:
    return f"00000000-0000-4000-8000-{number:012d}"


@contextlib.contextmanager
def running_machines(tmp_path: Path) -> Generator[Machines]:
    tokens = tmp_path / "tokens.json"
    token = issue_token(tokens, "remote")
    store = serve(data_dir=tmp_path / "data", tokens_path=tokens, port=0)
    store_url = f"http://127.0.0.1:{store.server_address[1]}"
    write_client_config(tmp_path / "_store.json", store_url, token)
    made = Machines(tmp_path, token, store_url)
    _start(store, made.threads)
    init_v3_pool(tmp_path / "host" / "shared", Pool.SYNCED)
    init_v3_pool(tmp_path / "host" / "local", Pool.LOCAL)
    init_v3_pool(tmp_path / "remote" / "local", Pool.LOCAL)
    made.start()
    assert made.sync() == []
    try:
        yield made
    finally:
        made.stop()
        store.shutdown()
        store.server_close()
        for thread in made.threads:
            thread.join()


@pytest.fixture
def machines(tmp_path: Path) -> Iterator[Machines]:
    with running_machines(tmp_path) as made:
        yield made


def test_shared_card_reaches_the_host_and_local_card_stays(machines: Machines) -> None:
    out = machines.extract(_session(1), ("synced", _SHARED), ("local", _LOCAL))
    assert out.status == "applied"
    assert len(out.created_ids) == 2
    assert len(machines.cards("host")) == 1
    assert machines.cards("remote") == machines.cards("host")
    assert len(machines.cards("remote", "local")) == 1
    assert machines.cards("host", "local") == []
    assert machines.waiting() == []
    for name in ("host", "remote"):
        paths = machines.paths(name)
        layout = paths.layout
        assert lint_store(layout.synced, layout.local, state_dir=paths.state_dir).ok


def test_host_verifies_a_card_from_the_store(machines: Machines) -> None:
    machines.extract(_session(1), ("synced", _SHARED))
    host = machines.paths("host")
    empty = machines.root / "no-transcripts"
    empty.mkdir()
    (source,) = show_source(
        host.layout.synced,
        None,
        machines.cards("host")[0],
        transcript_roots=[empty],
        state_dir=host.state_dir,
    )
    assert source.verified
    assert _SHARED in source.excerpt


def test_compactor_deletes_only_received_cards_without_a_stored_source(
    machines: Machines,
) -> None:
    host = machines.paths("host")
    assert host.layout.synced is not None
    lost = f"session:{_session(9)}@00000000#L1#sha:0123456789ab"
    card = {
        "keywords": "fact",
        "summary": _SHARED,
        "sources": [lost],
        "body": _SHARED,
        "as_of": "2026-01-01",
        "recorded_at": "2026-01-01T00:00:00Z",
        "revises": [],
    }
    other = {**card, "sources": [lost, "repo:facts.md#L1#sha:0123456789ab"]}
    client = StoreClient(machines.pool_url, machines.token)
    ids = ["s-3g0xjr20001", "s-3g0xjr20002", "s-3g0xjr20003"]
    for item_id, sent in zip(ids, (card, other, card), strict=True):
        client.request_json("POST", "/v1/pool/items", {**sent, "item_id": item_id})
    edited = host.layout.synced / "v3" / "items" / f"{ids[2]}.md"
    text = edited.read_text(encoding="utf-8")
    assert lost in text
    edited.write_text(text.replace(_session(9), _session(8)), encoding="utf-8")
    own = append_item(
        host.layout.synced,
        Pool.SYNCED,
        state_dir=host.state_dir,
        host_tag="a1",
        auto_commit=False,
        **card,
    )
    ids.append(own[0])
    text, unverified = verify_requested_sources(
        ids,
        pool=Pool.SYNCED,
        synced=host.layout.synced,
        local=None,
        transcript_roots=[machines.root / "none"],
        repo_root=None,
        receipt_log=machines.root / "receipts.jsonl",
        state_dir=host.state_dir,
    )
    assert unverified == len(ids) == 4
    lines = dict(zip(ids, text.splitlines(), strict=True))
    assert all(item_id in line for item_id, line in lines.items())
    assert [i for i, line in lines.items() if "delete this card" in line] == ids[:1]


def test_transcript_is_stored_before_the_card_is_sent(
    machines: Machines, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = StoreClient(machines.store_url, machines.token)
    seen: list[bytes] = []
    add_card = PoolServer.add_card

    def record(server: PoolServer, card: dict[str, Any]) -> None:
        seen.append(client.download_bytes_by_alias(f"native-trace:{_session(1)}"))
        add_card(server, card)

    monkeypatch.setattr(PoolServer, "add_card", record)
    machines.extract(_session(1), ("synced", _SHARED))
    assert len(seen) == 1
    assert _SHARED.encode() in seen[0]


def test_card_waits_for_the_host_and_drain_delivers_it(machines: Machines) -> None:
    machines.stop()
    out = machines.extract(_session(1), ("synced", _SHARED))
    assert out.status == "applied"
    assert any("shared pool not updated" in text for text in out.warnings)
    assert machines.cards("host") == []
    assert len(machines.waiting()) == 1

    machines.start()
    config = machines.root / "remote" / "host.toml"
    paths = machines.paths("remote")
    config.write_text(
        '[host]\nid = "remote"\ntag = "b2"\n[paths]\n'
        f'synced = "{paths.layout.synced}"\n'
        f'synced_url = "{paths.synced_url}"\n'
        f'local = "{paths.layout.local}"\n'
        f'state_dir = "{paths.state_dir}"\n'
        "[compactor]\nenabled = false\n"
    )
    drain_all(state_dir=paths.state_dir, host_config=config)
    assert machines.waiting() == []
    assert len(machines.cards("host")) == 1
    assert machines.cards("remote") == machines.cards("host")


@pytest.mark.parametrize("status", [404, 429, 503])
def test_card_waits_while_the_store_does_not_take_it(
    machines: Machines, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    def fail(_target: object) -> None:
        raise StoreHttpError(status, "try again")

    monkeypatch.setattr("agentkit.memory._pool_sync.upload_session", fail)
    machines.extract(_session(1), ("synced", _SHARED))
    assert machines.cards("host") == []
    assert len(machines.waiting()) == 1


def test_an_unreadable_waiting_card_does_not_stop_the_others(
    machines: Machines,
) -> None:
    machines.stop()
    machines.extract(_session(1), ("synced", _SHARED))
    bad = machines.root / "remote" / "state" / "outbox" / "a.json"
    bad.write_text("{")
    machines.start()
    (warning,) = machines.sync()
    assert "shared card a is waiting" in warning
    assert len(machines.cards("host")) == 1 and bad.exists()


def test_repeated_card_is_added_once(machines: Machines) -> None:
    machines.stop()
    machines.extract(_session(1), ("synced", _SHARED))
    card = machines.waiting()[0]["card"]
    machines.start()
    client = StoreClient(machines.pool_url, machines.token)
    for _ in range(2):
        client.request_json("POST", "/v1/pool/items", card)
    assert machines.sync() == []
    assert machines.cards("host") == [card["item_id"]]
    (machines.root / "host/shared/v3/items" / f"{card['item_id']}.md").unlink()
    client.request_json("POST", "/v1/pool/items", card)
    assert machines.cards("host") == []

    other = {**card, "recorded_at": "2020-01-01T00:00:00Z"}
    with pytest.raises(StoreHttpError, match="needs its own host tag") as refused:
        client.request_json("POST", "/v1/pool/items", other)
    assert refused.value.status == 422


def test_refused_card_is_kept_for_review(
    machines: Machines, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_server: PoolServer, _card: object) -> None:
        raise ValidationError("bad card")

    monkeypatch.setattr(PoolServer, "add_card", refuse)
    out = machines.extract(_session(1), ("synced", _SHARED))
    assert any("was refused" in text for text in out.warnings)
    assert machines.waiting() == []
    assert (out.created_ids, out.review_needed_count) == ((), 1)
    review = machines.root / "remote" / "state" / REVIEW_NEEDED_FILENAME
    assert _SHARED in review.read_text()

    # A run that stops after the refusal must not leave the card marked as saved.
    def full_disk(*_args: object, **_options: object) -> None:
        raise OSError("no space left on device")

    monkeypatch.setattr(_extract, "append_window_review_needed", full_disk)
    out = machines.extract(_session(2), ("synced", _SHARED), ("nowhere", "Bad."))
    assert out.error_kind == "store_error"
    marks = iter_bookmarks(machines.root / "remote" / "state")
    assert all(mark.extracted_summaries == [] for *_, mark in marks)


def test_copy_follows_changes_and_deletions(machines: Machines) -> None:
    host = machines.paths("host")
    assert host.layout.synced is not None
    ids = [
        append_item(
            host.layout.synced,
            Pool.SYNCED,
            state_dir=host.state_dir,
            host_tag="a1",
            keywords="fact",
            summary=text,
            sources=["repo:facts.md#L1#sha:0123456789ab"],
            body=text,
            auto_commit=False,
        )[0]
        for text in (_SHARED, "Ice melts at zero degrees.")
    ]
    assert machines.sync() == []
    assert machines.cards("remote") == sorted(ids)
    (host.layout.synced / "v3" / "items" / f"{ids[0]}.md").unlink()
    assert machines.sync() == []
    assert machines.cards("remote") == [ids[1]]


def test_copy_is_read_only(machines: Machines) -> None:
    remote = machines.paths("remote")
    assert remote.layout.synced is not None
    with pytest.raises(ValidationError, match="read-only copy"):
        append_item(
            remote.layout.synced,
            Pool.SYNCED,
            state_dir=remote.state_dir,
            host_tag="b2",
            keywords="fact",
            summary=_SHARED,
            sources=["repo:facts.md#L1#sha:0123456789ab"],
            body=_SHARED,
            auto_commit=False,
        )
    assert machines.cards("remote") == []
    with pytest.raises(ValidationError, match="read-only copy"):
        PoolServer(
            ("127.0.0.1", 0),
            paths=replace(remote, synced_url=None),
            tokens_path=machines.root / "tokens.json",
        )


def test_extraction_into_another_pool_stays_there(machines: Machines) -> None:
    own = machines.root / "remote" / "shared"
    shutil.rmtree(own)
    init_v3_pool(own, Pool.SYNCED)
    machines.extract(_session(1), ("synced", _SHARED))
    assert len(machines.cards("remote")) == 1
    assert machines.waiting() == []
    assert machines.cards("host") == []


def test_local_draft_is_never_shared(machines: Machines) -> None:
    shutil.rmtree(machines.root / "remote" / "local")
    shutil.copytree(
        machines.root / "remote" / "shared", machines.root / "remote" / "local"
    )
    machines.extract(_session(1), ("local", _LOCAL))
    assert machines.waiting() == []
    assert machines.cards("host") == []


def test_copy_survives_the_loss_of_the_owner_pool(machines: Machines) -> None:
    machines.extract(_session(1), ("synced", _SHARED))
    cards = machines.cards("remote")
    shutil.rmtree(machines.root / "host" / "shared")
    (warning,) = machines.sync()
    assert "missing v3 version fence" in warning
    assert machines.cards("remote") == cards != []


def test_copy_takes_only_pool_files(
    machines: Machines, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = machines.root / "host" / "shared" / "v3" / "store.toml"
    files = {"v3/store.toml": host.read_bytes(), "v3/../.git/config": b"x"}
    monkeypatch.setattr(PoolServer, "snapshot", lambda _self: PoolSnapshot(files))
    (warning,) = machines.sync()
    assert "inside v3/" in warning
    assert not (machines.root / "remote" / "shared" / ".git").exists()


def test_copy_never_replaces_an_existing_pool(machines: Machines) -> None:
    own = machines.root / "other" / "shared"
    init_v3_pool(own, Pool.SYNCED)
    paths = machines.paths("other")
    before = sorted(path for path in own.rglob("*") if path.is_file())
    (warning,) = sync_shared_pool(paths, paths.state_dir).warnings
    assert "already holds a pool of its own" in warning
    assert sorted(path for path in own.rglob("*") if path.is_file()) == before


def test_only_the_owner_compacts_the_shared_pool(
    machines: Machines, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "agentkit.memory._compactor_due.load_host_config",
        lambda *_args, **_kwargs: machines.config("remote"),
    )
    state = machines.paths("remote").state_dir
    due = spawn_due_compactors(state_dir=state, host_config=tmp_path / "host.toml")
    assert Pool.SYNCED.value not in due


@pytest.mark.parametrize(
    "change",
    [
        lambda card: card.pop("body"),
        lambda card: card.update(extra="x"),
        lambda card: card.update(sources=[1]),
        lambda card: card.update(item_id="l-aaaaaaaaaaa"),
        lambda card: card.update(item_id="../../escape"),
    ],
)
def test_service_refuses_a_malformed_card(
    machines: Machines, change: Callable[[dict[str, Any]], object]
) -> None:
    machines.stop()
    machines.extract(_session(1), ("synced", _SHARED))
    card = machines.waiting()[0]["card"]
    machines.start()
    change(card)
    client = StoreClient(machines.pool_url, machines.token)
    with pytest.raises(StoreHttpError) as refused:
        client.request_json("POST", "/v1/pool/items", card)
    assert refused.value.status == 422
    assert machines.cards("host") == []


@pytest.mark.parametrize(
    ("method", "path"),
    [("GET", "/v1/pool"), ("POST", "/v1/pool/changes"), ("POST", "/v1/pool/items")],
)
def test_service_needs_a_token(machines: Machines, method: str, path: str) -> None:
    client = StoreClient(machines.pool_url, "wrong")
    with pytest.raises(StoreHttpError) as refused:
        client.request_json(method, path, {} if method == "POST" else None)
    assert refused.value.status == 401


def test_init_on_a_remote_machine_fetches_the_copy(
    machines: Machines, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = machines.root / "new"
    folder.mkdir()
    config = folder / "host.toml"
    config.write_text(
        f'[host]\nid = "new"\ntag = "c3"\n[paths]\nsynced = "{folder}/shared"\n'
        f'synced_url = "{machines.pool_url}"\nlocal = "{folder}/local"\n'
        f'state_dir = "{folder}/state"\n'
        '[profiles.p]\nrunner = "claude"\nmodel = "m"\n'
        '[extractor]\nprofile = "p"\n[compactor]\nprofile = "p"\n'
    )
    machines.stop()
    assert cli_main(["init", "--host", str(config)]) != 0
    assert "shared pool not updated" in capsys.readouterr().err
    machines.start()
    assert cli_main(["init", "--host", str(config)]) == 0
    assert (folder / "shared" / "v3" / "store.toml").is_file()
    shutil.rmtree(folder / "local")
    for args in ([], ["--pool", "synced"]):
        assert cli_main(["compact", "--host", str(config), *args]) != 0
        assert "read-only copy" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        ('synced = "/a"\nsynced_url = "ftp://host"', "must be an HTTP URL"),
        ('local = "/a"\nsynced_url = "http://host"', "needs paths.synced"),
    ],
)
def test_synced_url_is_checked(tmp_path: Path, lines: str, message: str) -> None:
    config = tmp_path / "host.toml"
    config.write_text(f"[paths]\n{lines}\n")
    with pytest.raises(ConfigError, match=message):
        load_host_paths(config)
