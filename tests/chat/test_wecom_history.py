"""Tests for the WeCom history settings, message pairing, and poll schedule."""

from __future__ import annotations

import json
import random
import threading
from collections import Counter
from collections.abc import Callable, Collection
from pathlib import Path

import pytest

from agentkit.chat import Core, Router
from agentkit.chat._core_outbox import DuplicateMessage
from agentkit.chat._wecom_cli import load_config
from agentkit.chat._wecom_history import ActiveWindow, WeComHistoryTracker
from agentkit.chat._wecom_mcp import (
    HistoryMessage,
    HistoryPageLimitError,
    WeComMsgMcpClient,
    _fmt_beijing,
)
from agentkit.chat._wecom_wire import ENV_WECOM_MSG_MCP_URL, WeComHistoryPollConfig
from agentkit.chat.testing import MockRuntime
from agentkit.chat.wecom import WeComAdapter

T0 = 1797984000


class FakeHistory(WeComMsgMcpClient):
    """In-memory history that shuffles equal seconds and changes file ids per query."""

    def __init__(self, page_limit: int = 1000) -> None:
        super().__init__("http://127.0.0.1:1")
        self.shown: list[HistoryMessage] = []
        self.queries: list[tuple[int, int]] = []
        self.page_limit = page_limit
        self.order = random.Random(0)

    def show(
        self, ts: int, text: str = "", *, user: str = "bob", file: str = ""
    ) -> None:
        self.shown.append(
            HistoryMessage(
                send_time=_fmt_beijing(ts),
                ts=ts,
                userid=user,
                user_name=user,
                msg_type="image" if file else "text",
                text=text,
                media_ids=(file,) if file else (),
            )
        )

    def list_messages(
        self, chat_id: str, begin_ts: int, end_ts: int
    ) -> list[HistoryMessage]:
        self.queries.append((begin_ts, end_ts))
        found = [msg for msg in self.shown if begin_ts <= msg.ts <= end_ts]
        if len(found) > self.page_limit and begin_ts < end_ts:
            raise HistoryPageLimitError("too many pages")
        self.order.shuffle(found)
        return found

    def download_file(self, media_id: str) -> tuple[str, bytes]:
        return "photo.jpg", media_id.encode()


class Bridge:
    """A tracker for one group, its clocks, and a message log that keeps ids unique."""

    def __init__(
        self,
        tmp_path: Path,
        history: FakeHistory | None = None,
        *,
        allowed: Collection[str] | None = None,
        lookback_days: int = 7,
    ) -> None:
        self.dir = tmp_path
        self.history = history or FakeHistory()
        self.allowed = allowed
        self.config = WeComHistoryPollConfig(lookback_days=lookback_days)
        self.now = T0
        self.mono = 0.0
        self.log: dict[str, tuple[str, bool]] = {}
        self.fail_before = False
        self.fail_after = False
        self.restart()

    def restart(self) -> None:
        self.tracker = WeComHistoryTracker(
            client=self.history,
            state_path=self.dir / "state.json",
            media_dir=self.dir / "media",
            config=self.config,
            allowed_user_ids=self.allowed,
            wall_clock=lambda: float(self.now),
            mono_clock=lambda: self.mono,
        )

    def store(
        self, text: str, ext_id: str, addressed: bool, *, require_new: bool = False
    ) -> str:
        if self.fail_before:
            raise RuntimeError("stopped before storing")
        if require_new and ext_id in self.log:
            raise DuplicateMessage(ext_id)
        self.log.setdefault(ext_id, (text, addressed))
        if self.fail_after:
            raise RuntimeError("stopped after storing")
        return "thread"

    def callback(self, msgid: str, text: str, ts: int, *, kind: str = "text") -> bool:
        thread_id = self.tracker.receive(
            "wr",
            kind,
            text,
            ts,
            text=f"[live] {text}",
            ext_id=msgid,
            known=self.log.__contains__,
            store=self.store,
        )
        return thread_id is not None

    def poll(self, floor: int = T0) -> bool:
        return (
            self.tracker.poll("wr", ActiveWindow(floor, floor + 1800), self.store)
            is not None
        )

    @property
    def texts(self) -> list[tuple[str, bool]]:
        return [
            (text.partition("] ")[2] if "\n" not in text else "photo", addressed)
            for text, addressed in self.log.values()
        ]


def test_config_history_poll_validation_and_secret_rejection(tmp_path: Path) -> None:
    cfg_path = tmp_path / "wecom.json"
    base = {
        "data_dir": str(tmp_path / "data"),
        "socket_path": str(tmp_path / "t3.sock"),
        "t3code": {
            "base_url": "http://127.0.0.1:1",
            "project_id": "proj-1",
            "provider": "antigravity",
            "model": "gemini-4-neon",
        },
    }
    cfg_path.write_text(
        json.dumps(
            {
                **base,
                "history_poll": {
                    "fast_interval": 10,
                    "fast_window": 900,
                    "slow_interval": 30,
                    "slow_window": 900,
                    "lookback_days": 5,
                    "timeout": 12,
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert cfg.history_poll == WeComHistoryPollConfig(
        fast_interval=10.0,
        fast_window=900.0,
        slow_interval=30.0,
        slow_window=900.0,
        lookback_days=5,
        timeout=12.0,
    )

    cfg_path.write_text(
        json.dumps({**base, "history_poll": {"mcp_url": "https://example.invalid"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=ENV_WECOM_MSG_MCP_URL):
        load_config(cfg_path)

    cfg_path.write_text(
        json.dumps({**base, "history_poll": {"lookback_days": 8}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="lookback_days"):
        load_config(cfg_path)


def test_each_message_is_stored_once_with_its_context_and_wakes(tmp_path: Path) -> None:
    bridge = Bridge(tmp_path)
    bridge.history.show(T0 - 60, "lunch?")
    bridge.history.show(T0, "@bothi")
    bridge.history.show(T0 + 5, "one more thing")
    bridge.now = T0 + 20
    assert bridge.callback("m-1", "@bot hi", T0)
    assert bridge.texts == [("lunch?", False), ("@bot hi", True)]
    assert bridge.poll()
    assert bridge.texts[2:] == [("one more thing", True)]
    assert not bridge.poll()
    assert len(bridge.log) == 3


def test_history_copy_found_after_a_restart_is_not_stored_again(tmp_path: Path) -> None:
    bridge = Bridge(tmp_path)
    assert bridge.callback("m-1", "@bot hi", T0)
    bridge.restart()
    bridge.now += 3 * 86400
    bridge.history.show(T0 + 1, "@bothi")
    bridge.history.show(T0 + 9, "later")
    assert bridge.callback("m-2", "@bot next", bridge.now)
    assert bridge.texts == [("@bot hi", True), ("later", False), ("@bot next", True)]


def test_callback_of_a_polled_message_is_dropped_only_if_that_copy_woke(
    tmp_path: Path,
) -> None:
    bridge = Bridge(tmp_path)
    bridge.history.show(T0, "@bot one")
    assert bridge.poll(floor=T0)
    assert not bridge.callback("m-1", "@bot one", T0)
    bridge.history.show(T0 + 40, "@bot two")
    bridge.now = T0 + 60
    assert not bridge.poll(floor=T0 + 50)
    assert bridge.callback("m-2", "@bot two", T0 + 40)
    assert bridge.texts == [
        ("@bot one", True),
        ("@bot two", False),
        ("@bot two", True),
    ]


def test_message_that_was_never_stored_is_found_by_the_next_poll(
    tmp_path: Path,
) -> None:
    bridge = Bridge(tmp_path)
    bridge.history.show(T0, "@bothi")
    bridge.fail_before = True
    with pytest.raises(RuntimeError, match="stopped"):
        bridge.callback("m-1", "@bot hi", T0)
    bridge.fail_before = False
    assert bridge.poll()
    assert bridge.texts == [("@bothi", True)]


def test_page_limit_loses_no_message(tmp_path: Path) -> None:
    bridge = Bridge(tmp_path, FakeHistory(page_limit=3))
    for idx in range(40):
        bridge.history.show(T0 - 6 * 86400 + idx * idx * 300, f"note {idx}")
    assert bridge.callback("m-1", "@bot hi", T0)
    assert [text for text, _ in bridge.texts[:-1]] == [f"note {i}" for i in range(40)]


def test_files_never_pair_and_same_second_files_survive_reordering(
    tmp_path: Path,
) -> None:
    bridge = Bridge(tmp_path)
    bridge.history.show(T0, user="alice", file="a")
    assert bridge.poll()
    assert bridge.callback("m-1", "", T0 + 1, kind="image")
    bridge.history.shown.clear()
    bridge.history.show(T0, user="alice", file="b")
    bridge.history.show(T0, user="alice", file="a")
    assert bridge.poll()
    assert not bridge.poll()
    assert len(bridge.log) == 3
    assert sorted(p.read_bytes() for p in (tmp_path / "media").iterdir()) == [
        b"a",
        b"b",
    ]


def test_equal_texts_pair_as_often_as_possible(tmp_path: Path) -> None:
    bridge = Bridge(tmp_path)
    for idx, ts in enumerate((T0 + 12, T0 + 32)):
        assert bridge.callback(f"m-{idx}", "@bot hi", ts)
    bridge.now = T0 + 60
    for ts in (T0, T0 + 20):
        bridge.history.show(ts, "@bot hi")
    assert not bridge.poll()
    assert len(bridge.log) == 2


def test_disallowed_sender_is_skipped_before_pairing(tmp_path: Path) -> None:
    bridge = Bridge(tmp_path, allowed={"bob"})
    assert bridge.callback("m-1", "@bot hi", T0)
    for user in ("mallory", "bob"):
        bridge.history.show(T0, "@bot hi", user=user)
    assert not bridge.poll()
    assert len(bridge.log) == 1


def test_messages_of_disallowed_senders_are_not_read_again(tmp_path: Path) -> None:
    bridge = Bridge(tmp_path, allowed={"bob"})
    bridge.history.show(T0 - 300, "chatter", user="mallory")
    assert not bridge.poll()
    assert not bridge.poll()
    assert not bridge.log
    assert bridge.history.queries[1][0] == T0 - 299


def test_query_range_stays_within_the_lookback(tmp_path: Path) -> None:
    bridge = Bridge(tmp_path)
    bridge.poll()
    bridge.callback("m-1", "@bot hi", T0)
    assert [end - begin for begin, end in bridge.history.queries] == [7 * 86400] * 2


def test_corrupt_and_older_state_files_are_accepted(tmp_path: Path) -> None:
    state = tmp_path / "state.json"
    history = FakeHistory()
    history.show(T0 - 50, "old")
    history.show(T0 - 10, "new")
    state.write_text(
        json.dumps({"groups": {"wr": {"cursor_ts": T0 - 50, "seen_fps": ["f"]}}})
    )
    bridge = Bridge(tmp_path, history)
    bridge.poll()
    assert bridge.texts == [("new", False)]
    state.write_text('{"groups": {"wr": []}}')
    bridge.restart()
    bridge.poll()
    assert bridge.texts == [("new", False), ("old", False)]


def test_windows_poll_in_turn_and_once_more_at_their_end(tmp_path: Path) -> None:
    bridge = Bridge(tmp_path)
    tracker = bridge.tracker
    stopped = threading.Event()

    def due(at: float) -> tuple[str, ActiveWindow] | None:
        bridge.mono = at
        return tracker.wait_for_due_poll(stopped)

    tracker.touch_active("wr-1", wall_ts=T0)
    bridge.mono = 1.0
    tracker.touch_active("wr-2", wall_ts=T0 + 1)
    assert due(20.0) == ("wr-1", ActiveWindow(T0, T0 + 1800))
    assert due(20.0) == ("wr-2", ActiveWindow(T0 + 1, T0 + 1801))
    assert due(30.0) == ("wr-1", ActiveWindow(T0, T0 + 1800))
    tracker.touch_active("wr-1", wall_ts=T0 + 30)
    assert due(910.0) == ("wr-2", ActiveWindow(T0 + 1, T0 + 1801))
    assert due(910.0) == ("wr-1", ActiveWindow(T0, T0 + 1830))
    assert due(1801.0) == ("wr-1", ActiveWindow(T0, T0 + 1830))
    assert due(1801.0) == ("wr-2", ActiveWindow(T0 + 1, T0 + 1801))
    assert due(1830.0) == ("wr-1", ActiveWindow(T0, T0 + 1830))
    tracker.touch_active("wr-1", wall_ts=T0 + 1830)
    assert due(1840.0) == ("wr-1", ActiveWindow(T0 + 1830, T0 + 3630))
    stopped.set()
    assert due(1840.0) is None


def _simulate(bridge: Bridge, rng: random.Random, *, stops: bool) -> Counter[str]:
    sent: Counter[str] = Counter()
    copies: list[tuple[int, int, str, str]] = []
    callbacks: list[tuple[int, int, str]] = []

    def attempt(step: Callable[[], bool]) -> None:
        if stops and rng.random() < 0.3:
            bridge.fail_before = rng.random() < 0.5
            bridge.fail_after = not bridge.fail_before
        try:
            step()
        except RuntimeError:
            bridge.restart()
        finally:
            bridge.fail_before = bridge.fail_after = False

    def deliver(ts: int, text: str) -> None:
        msgid = f"m-{len(callbacks)}"
        attempt(lambda: bridge.callback(msgid, text, ts))

    for idx in range(50):
        ts = T0 + rng.randrange(400)
        text = rng.choice(("@bot a", "@bot b", "x", "y", "photo", "photo"))
        file = f"file-{idx}" if text == "photo" else ""
        if text.startswith("@bot"):
            if not stops and any(
                text == other and abs(ts - at) <= 30 for _, at, other in callbacks
            ):
                text = f"{text} {idx}"
            callbacks.append((ts + rng.randrange(40), ts, text))
        copies.append((ts + rng.randrange(150), ts, text, file))
        sent[text] += 1
    copies.sort()
    callbacks.sort()
    for now in range(T0, T0 + 900, 5):
        bridge.now = now
        while copies and copies[0][0] <= now:
            _, ts, text, file = copies.pop(0)
            bridge.history.show(ts, "" if file else text, file=file)
        while callbacks and callbacks[0][0] <= now:
            _, ts, text = callbacks.pop(0)
            deliver(ts, text)
        if rng.random() < 0.5:
            attempt(bridge.poll)
    bridge.poll()
    return sent


@pytest.mark.parametrize("stops", [False, True])
def test_random_groups_lose_nothing_and_repeat_nothing(
    tmp_path: Path, stops: bool
) -> None:
    for seed in range(15):
        run_dir = tmp_path / str(seed)
        run_dir.mkdir()
        bridge = Bridge(run_dir, FakeHistory(page_limit=4))
        sent = _simulate(bridge, random.Random(seed), stops=stops)
        stored = Counter(text for text, _ in bridge.texts)
        passive_mentions = Counter(
            text
            for text, addressed in bridge.texts
            if text.startswith("@bot") and not addressed
        )
        assert stored >= sent, seed
        if not stops:
            assert stored <= sent + passive_mentions, seed
            assert stored - passive_mentions >= sent, seed


def test_replayed_callback_cannot_hide_another_copy(tmp_path: Path) -> None:
    bridge = Bridge(tmp_path)
    assert bridge.callback("m-1", "same", T0)
    bridge.history.show(T0, "same")
    assert not bridge.poll()
    bridge.restart()
    bridge.callback("m-1", "same", T0)
    bridge.history.show(T0 + 1, "same")
    assert bridge.poll()
    assert bridge.texts == [("same", True), ("same", True)]


def test_callback_matched_to_a_poll_stays_matched_after_restart(tmp_path: Path) -> None:
    bridge = Bridge(tmp_path)
    bridge.history.show(T0, "same")
    assert bridge.poll()
    assert not bridge.callback("m-1", "same", T0)
    bridge.restart()
    assert not bridge.callback("m-1", "same", T0)
    assert bridge.texts == [("same", True)]


def test_delayed_final_poll_keeps_only_the_active_seconds(tmp_path: Path) -> None:
    bridge = Bridge(tmp_path)
    bridge.tracker.touch_active("wr", wall_ts=T0)
    bridge.mono = 1700
    bridge.tracker.touch_active("wr", wall_ts=T0 + 1700)
    bridge.now = T0 + 3520
    bridge.mono = 3520
    due = bridge.tracker.wait_for_due_poll(threading.Event())
    assert due is not None
    bridge.history.show(T0 - 1, "before")
    bridge.history.show(T0, "start")
    bridge.history.show(T0 + 3500, "end")
    assert bridge.tracker.poll(*due, bridge.store)
    assert bridge.texts == [("before", False), ("start", True), ("end", True)]
    bridge.history.show(T0 + 3501, "after")
    assert not bridge.tracker.poll(*due, bridge.store)
    assert bridge.texts[-1] == ("end", True)
    assert bridge.callback("next", "next", bridge.now)
    assert bridge.texts[-2] == ("after", False)


def test_replay_after_store_before_checkpoint(tmp_path: Path) -> None:
    adapter = WeComAdapter(bot_id="bot", secret="test", data_dir=tmp_path)
    bridge, proj = Bridge(tmp_path), adapter.chat_project("group", "wr")
    with (
        Core(data_dir=tmp_path, adapter=adapter) as core,
        Router(core, runtime=MockRuntime(), data_dir=tmp_path) as router,
    ):

        def store(
            text: str, ext_id: str, addressed: bool, *, require_new: bool = False
        ) -> str:
            return router.ingest_message(
                proj,
                "wr",
                text,
                title="team",
                ext_id=ext_id,
                addressed=addressed,
                require_new=require_new,
            ).thread.id

        thread = store("same", "original", True)
        assert store("same", "original", True) == thread
        assert (
            bridge.tracker.receive(
                "wr",
                "text",
                "same",
                T0,
                text="same",
                ext_id="original",
                known=lambda eid: core.has_ext_id(proj, thread, eid),
                store=store,
            )
            is None
        )
        assert bridge.history.queries == []
        assert (
            bridge.tracker.receive(
                "wr",
                "text",
                "same",
                T0,
                text="same",
                ext_id="original",
                known=lambda _: False,
                store=store,
            )
            is None
        )
        bridge.restart()
        bridge.history.show(T0 + 1, "same")
        assert bridge.tracker.poll("wr", ActiveWindow(T0, T0 + 10), store) == thread
        assert [m.text for m in core.list_messages(proj, "wr")] == [
            "same",
            "[bob] same",
        ]


@pytest.mark.parametrize("checkpointed", [False, True])
def test_replay_cannot_consume_another_polled_copy(
    tmp_path: Path, checkpointed: bool
) -> None:
    bridge = Bridge(tmp_path)
    if checkpointed:
        assert bridge.callback("m-1", "same", T0)
        bridge.history.show(T0, "same")
    else:
        bridge.store("[live] same", "m-1", True)
    bridge.history.show(T0 + 1, "same")
    assert bridge.poll()
    bridge.restart()
    assert not bridge.callback("m-1", "same", T0)
    assert not bridge.callback("m-2", "same", T0 + 1)
    assert bridge.texts == [("same", True), ("same", True)]


def test_uncheckpointed_replay_skips_passive_backfill(tmp_path: Path) -> None:
    bridge = Bridge(tmp_path)
    bridge.store("[live] original", "m-1", True)
    bridge.history.show(T0, "follow up")
    assert not bridge.callback("m-1", "original", T0)
    assert bridge.poll()
    assert bridge.texts == [("original", True), ("follow up", True)]


def test_delayed_callback_does_not_join_disjoint_windows(tmp_path: Path) -> None:
    bridge = Bridge(tmp_path)
    bridge.now = T0 + 1900
    bridge.tracker.touch_active("wr", wall_ts=T0)
    bridge.tracker.touch_active("wr")
    bridge.mono += 10
    due = bridge.tracker.wait_for_due_poll(threading.Event())
    assert due is not None
    bridge.history.show(T0 + 1850, "gap")
    assert not bridge.tracker.poll(*due, bridge.store)


def test_poll_does_not_cover_the_next_windows_messages(tmp_path: Path) -> None:
    bridge = Bridge(tmp_path)
    bridge.now += 1799
    bridge.history.show(T0 + 1801, "follow up")
    assert not bridge.poll()
    assert bridge.poll(T0 + 1799)
    assert bridge.texts == [("follow up", True)]


def test_busy_final_poll_stays_due_while_another_group_runs(tmp_path: Path) -> None:
    bridge = Bridge(tmp_path)
    stopped = threading.Event()
    bridge.tracker.touch_active("busy")
    bridge.tracker.touch_active("other")
    bridge.mono += 1800
    assert bridge.tracker.wait_for_due_poll(
        stopped, busy=lambda group: group == "busy"
    ) == ("other", ActiveWindow(T0, T0 + 1800))
    assert bridge.tracker.wait_for_due_poll(stopped) == (
        "busy",
        ActiveWindow(T0, T0 + 1800),
    )
