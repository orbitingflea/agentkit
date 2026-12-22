"""Tests for `agentkit memory move`."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from agentkit.memory import (
    Pool,
    append_item,
    init_v3_pool,
    lint_store,
    load_item,
    load_routing,
    mint_repo_source,
)
from agentkit.memory._cli import main as cli_main
from agentkit.memory._conflicts import RedirectEntry, format_redirects
from agentkit.memory._routing import format_channel

_SOURCE = mint_repo_source("booking.txt", 1, 1, "booked")
_KEEP = [
    "--keep-body",
    "Ask before booking.",
    "--keep-summary",
    "Ask before booking",
    "--keep-keywords",
    "hotel, booking",
]


class _Store:
    def __init__(self, tmp_path: Path) -> None:
        self.pool = tmp_path / "synced"
        self.state = tmp_path / "state"
        self.page = tmp_path / "docs" / "trip.md"
        self.page.parent.mkdir()
        self.page.write_text("The hotel is booked until Friday.\n", encoding="utf-8")
        init_v3_pool(self.pool, Pool.SYNCED)
        subprocess.run(["git", "init", "-q", str(self.pool)], check=True)
        for key, value in (("user.name", "t"), ("user.email", "t@test")):
            subprocess.run(
                ["git", "-C", str(self.pool), "config", key, value], check=True
            )
        self.item = self.append("The hotel is booked until Friday. Ask before booking.")
        (self.pool / "v3" / "channels" / "global.md").write_text(
            format_channel("global", "Rules.", "always", "2026-12-13", [self.item]),
            encoding="utf-8",
        )

    def append(self, body: str, revises: tuple[str, ...] = ()) -> str:
        item_id, _ = append_item(
            self.pool,
            Pool.SYNCED,
            state_dir=self.state,
            host_tag="a1",
            keywords="hotel",
            summary="Hotel booking",
            sources=[_SOURCE],
            body=body,
            as_of="2026-12-13",
            revises=list(revises),
        )
        return item_id

    def move(self, *extra: str, page: Path | None = None) -> int:
        return cli_main(
            [
                "move",
                self.item,
                "--to",
                str(page or self.page),
                "--synced",
                str(self.pool),
                "--state-dir",
                str(self.state),
                *extra,
            ]
        )

    @property
    def item_path(self) -> Path:
        return self.pool / "v3" / "items" / f"{self.item}.md"


@pytest.fixture
def store(tmp_path: Path) -> _Store:
    return _Store(tmp_path)


def test_move_deletes_the_item_without_pushing_the_page_path(store: _Store) -> None:
    assert store.move() == 0

    assert not store.item_path.exists()
    routing = load_routing(store.pool, None, state_dir=store.state)
    assert store.item not in routing.channels["global"].all_members
    assert lint_store(store.pool, None, state_dir=store.state).ok
    log = subprocess.run(
        ["git", "-C", str(store.pool), "log", "-1", "--format=%s"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert store.item in log
    assert "trip.md" not in log


def test_move_keeps_what_the_page_does_not_state(store: _Store) -> None:
    assert store.move(*_KEEP) == 0

    item = load_item(store.item_path, pool=Pool.SYNCED)
    assert item.body == "Ask before booking."
    assert item.summary == "Ask before booking"
    assert item.keywords == "hotel, booking"
    assert item.as_of == "2026-12-13"
    assert item.sources == (_SOURCE,)
    routing = load_routing(store.pool, None, state_dir=store.state)
    assert store.item in routing.channels["global"].all_members


@pytest.mark.parametrize("extra", [["--keep-body", ""], _KEEP[:2]])
def test_move_never_deletes_on_incomplete_kept_text(
    store: _Store, extra: list[str]
) -> None:
    before = store.item_path.read_bytes()
    assert store.move(*extra) == 2
    assert store.item_path.read_bytes() == before


def test_move_needs_an_existing_page(store: _Store) -> None:
    assert store.move(page=store.page.with_name("missing.md")) == 2
    assert store.item_path.exists()


def test_move_refuses_a_page_inside_the_pool(store: _Store) -> None:
    link = store.page.with_name("link.md")
    link.symlink_to(store.item_path)
    assert store.move(page=link) == 2
    assert store.item_path.exists()


@pytest.mark.parametrize("since", ["unchanged", "edited", "merged"])
def test_move_refuses_a_synced_item_in_a_cross_pool_conflict(
    store: _Store, tmp_path: Path, capsys: pytest.CaptureFixture[str], since: str
) -> None:
    local = tmp_path / "local"
    init_v3_pool(local, Pool.LOCAL)
    append_item(
        local,
        Pool.LOCAL,
        state_dir=store.state,
        host_tag="a1",
        keywords="hotel",
        summary="Hotel booking",
        sources=[_SOURCE],
        body="The hotel is booked until Sunday.",
        as_of="2026-12-13",
        revises=[store.item],
        synced_root=store.pool,
    )
    if since == "edited":
        text = store.item_path.read_text(encoding="utf-8")
        store.item_path.write_text(text.replace("Friday", "Monday"), encoding="utf-8")
    elif since == "merged":
        old_id, old_path = store.item, store.item_path
        store.item = store.append("The hotel is booked until Monday.")
        old_path.unlink()
        redirect = RedirectEntry(old_id, (store.item,), "2026-12-13")
        (store.pool / "v3" / "redirects.tsv").write_text(
            format_redirects([redirect]), encoding="utf-8"
        )
    assert store.move("--local", str(local)) == 2
    assert store.item_path.exists()
    assert "unresolved conflict" in capsys.readouterr().err


def test_move_refuses_an_item_in_an_open_conflict(
    store: _Store, capsys: pytest.CaptureFixture[str]
) -> None:
    store.append("The hotel is booked until Sunday.", revises=(store.item,))
    assert store.move() == 2
    assert store.item_path.exists()
    assert "unresolved conflict" in capsys.readouterr().err
