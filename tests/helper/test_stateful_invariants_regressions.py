"""Regression and boundary tests for helper stateful invariants."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import pytest

from agentkit.helper import Plugin, Post, _batch, _cli, _config, _reply
from agentkit.helper._root import Root


def _enq(tree: Any, sid: str, name: str, tx: Path | None = None, **extra: Any) -> Path:
    kw: dict[str, Any] = {"session_id": sid, **extra}
    if tx is not None:
        kw["transcript_path"] = str(tx)
    return tree.enqueue(sid, "light", tree.event(**kw), name=name)


def test_round_covers_false_drops_invalidated_plugin_receipts_and_clears_partial_state(
    tree: Any, fake_agent: Any, clock: Any, inbox: Any, plugin: Any
) -> None:
    clock.set(1_000_000.0)
    p1_fail = [True]

    def _p1_prompt(c: Any) -> str:
        if p1_fail[0]:
            raise RuntimeError("p1 fail")
        return f"p1:{c.cursor.delta if c.cursor else ''}"

    def _p2_handle(c: Any, r: Any) -> tuple[Post, ...]:
        return (
            Post(f"p2-keyless:{r.reply}", ""),
            Post(f"p2-keyed:{r.reply}", "k2", cooldown_s=0.0),
        )

    m1 = plugin.register(
        Plugin(lambda _c: "P1", _p1_prompt, lambda _c, r: (Post(f"p1:{r.reply}"),))
    )
    m2 = plugin.register(Plugin(lambda _c: "P2", lambda _c: "p2-go", _p2_handle))
    conf = tree.conf({"p1": m1, "p2": m2}, workspace="transcript", inbox_cmd=inbox.cmd)

    # 1. Coalesced new file invalidates handled_plugins -> p2 re-runs and BOTH posts deliver.
    tx = tree.write_transcript("rc1.jsonl", ["L1"])
    root = tree.root_for("s-rc1", "light")
    _enq(tree, "s-rc1", "1.json", tx, id="e1")
    fake_agent.add_turn("round1-p2")
    assert _cli.batch(root, conf) is False
    assert inbox.texts() == ["p2-keyless:round1-p2", "p2-keyed:round1-p2"]
    st1 = tree.read_state(root)
    assert st1 is not None and st1["handled_plugins"] == ["p2"]

    tree.append_transcript(tx, ["L2"])
    _enq(tree, "s-rc1", "2.json", tx, id="e2")
    p1_fail[0] = False
    clock.advance(_config.RETRY_S + 1.0)
    fake_agent.add_turn(json.dumps({"p1": "r2-p1", "p2": "r2-p2"}))
    assert _cli.batch(root, conf) is True
    assert inbox.texts() == [
        "p2-keyless:round1-p2",
        "p2-keyed:round1-p2",
        "p1:r2-p1",
        "p2-keyless:r2-p2",
        "p2-keyed:r2-p2",
    ]

    # 2. If the invalidated round subsequently retains (transient turn error), stale
    # handled_* metadata and invalidated plugin receipts are NOT persisted.
    tx2 = tree.write_transcript("rc2.jsonl", ["A1"])
    root2 = tree.root_for("s-rc2", "light")
    p1_fail[0] = True
    _enq(tree, "s-rc2", "1.json", tx2, id="f1")
    fake_agent.add_turn("a1-p2")
    assert _cli.batch(root2, conf) is False
    st_pre = tree.read_state(root2)
    assert st_pre is not None and st_pre["handled_plugins"] == ["p2"]
    assert st_pre["delivered"] == ["p2:#0", "p2:k2"]

    tree.append_transcript(tx2, ["A2"])
    p1_fail[0] = False
    clock.advance(_config.RETRY_S + 1.0)
    fake_agent.add_turn("", status="error")
    assert _cli.batch(root2, conf) is False
    st_ret = tree.read_state(root2)
    assert st_ret is not None
    for key in (
        "handled_plugins",
        "partial_tries",
        "handled_for",
        "handled_tx",
        "partial_turn",
    ):
        assert key not in st_ret
    assert st_ret["delivered"] == []
    assert st_ret["delivered_for"] == []


def test_round_covers_false_preserves_unhandled_plugin_delivery_retry_receipts(
    tree: Any, fake_agent: Any, clock: Any, plugin: Any
) -> None:
    clock.set(1_000_000.0)
    inbox_log = tree.tmp / "rc_preserve.log"
    fail_p1_second = tree.tmp / "fail_p1_second"
    fail_p1_second.write_text("1", encoding="utf-8")
    inbox_script = tree.make_script(
        "rc_preserve_inbox.py",
        "import pathlib, sys\n"
        "b = sys.stdin.read()\n"
        f"if b == 'p1-second' and pathlib.Path({str(fail_p1_second)!r}).exists(): sys.exit(1)\n"
        f"open({str(inbox_log)!r}, 'a', encoding='utf-8').write(b + '\\n')\n",
    )
    p1_prompt_fail = [True]

    m1 = plugin.register(
        Plugin(
            lambda _c: "P1",
            lambda _c: (
                (_ for _ in ()).throw(RuntimeError("p1 prompt fail"))
                if p1_prompt_fail[0]
                else "p1-go"
            ),
            lambda _c, _r: (
                Post("p1-first", "k1", cooldown_s=0.0),
                Post("p1-second", "k2", cooldown_s=0.0),
            ),
        )
    )
    m2 = plugin.register(
        Plugin(
            lambda _c: "P2",
            lambda _c: "p2-go",
            lambda _c, r: (Post(f"p2:{r.reply}", ""),),
        )
    )
    conf = tree.conf(
        {"p1": m1, "p2": m2}, workspace="transcript", inbox_cmd=[str(inbox_script)]
    )
    tx = tree.write_transcript("rc_mix.jsonl", ["L1"])
    root = tree.root_for("s-rc-mix", "light")

    # Attempt 1: p1 prompt fails, p2 finishes and delivers p2:#0.
    _enq(tree, "s-rc-mix", "1.json", tx, id="1")
    fake_agent.add_turn("p2-v1")
    assert _cli.batch(root, conf) is False

    # Attempt 2 (same batch): p2 skipped, p1 delivers p1:k1 then fails delivery on p1:k2.
    p1_prompt_fail[0] = False
    clock.advance(_config.RETRY_S + 1.0)
    fake_agent.add_turn("p1-v1")
    assert _cli.batch(root, conf) is False
    st2 = tree.read_state(root)
    assert st2 is not None
    assert st2["handled_plugins"] == ["p2"]
    assert st2["delivered"] == ["p2:#0", "p1:k1"]

    # Attempt 3: 2.json coalesces -> round_covers is False -> p2:#0 is dropped (p2 re-runs
    # and delivers fresh post), while p1:k1 is preserved (not duplicated).
    fail_p1_second.unlink()
    _enq(tree, "s-rc-mix", "2.json", tx, id="2")
    clock.advance(_config.RETRY_S + 1.0)
    fake_agent.add_turn(json.dumps({"p1": "p1-v2", "p2": "p2-v2"}))
    assert _cli.batch(root, conf) is True
    assert inbox_log.read_text("utf-8").splitlines() == [
        "p2:p2-v1",
        "p1-first",
        "p1-second",
        "p2:p2-v2",
    ]


def test_retain_state_ttl_rename_handles_file_not_found(tree: Any, clock: Any) -> None:
    clock.set(2_000_000.0)
    root_path = tree.root_for("s-fnf", "light")
    root_path.mkdir(parents=True)
    r = Root(root_path)
    missing = r.queue / "gone.json"
    state = r.load()
    state["first_fail"] = {"gone.json": clock.now - _config.BATCH_TTL_S - 10.0}
    state["crashes"] = {"gone.json": 2}
    state["delivered"] = ["p:k1"]
    state["delivered_for"] = ["gone.json"]
    state["handled_plugins"] = ["p"]
    state["handled_for"] = ["gone.json"]

    assert (
        _batch._retain_state(
            r,
            state,
            {"gone.json": 1},
            [missing],
            "transient error",
            clear_crashes=False,
            log=logging.getLogger(__name__),
        )
        is False
    )
    saved = r.load()
    assert saved["first_fail"] == {}
    assert saved["crashes"] == {}
    assert saved["delivered"] == []
    assert saved["delivered_for"] == []
    assert "handled_plugins" not in saved
    assert saved["retry_at"] == 0.0


def test_prune_toctou_race_after_queue_rmdir_preserves_state_and_live_event(
    tree: Any, clock: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock.set(5_000_000.0)
    now = clock.now
    old_idle = now - _config.IDLE_STATE_PRUNE_S - 10.0

    # 1. Enqueue recreates queue/<file>.json right after os.rmdir(queue) succeeds.
    r_race = tree.state_root / "sess_toctou" / "light"
    (r_race / "queue").mkdir(parents=True)
    (r_race / "state.json").write_text(
        '{"mark":{"committed_line":42}}', encoding="utf-8"
    )
    (r_race / "worker.log").write_text("log", encoding="utf-8")
    os.utime(r_race / "state.json", (old_idle, old_idle))

    real_rmdir = os.rmdir
    injected = False

    def rmdir_then_enqueue(path: Any, *args: Any, **kwargs: Any) -> None:
        nonlocal injected
        real_rmdir(path, *args, **kwargs)
        if not injected and Path(path) == r_race / "queue":
            injected = True
            (r_race / "queue").mkdir(parents=True, exist_ok=True)
            (r_race / "queue" / "live.json").write_text(
                json.dumps(tree.event()), encoding="utf-8"
            )

    monkeypatch.setattr(os, "rmdir", rmdir_then_enqueue)
    Root(r_race).prune(now)

    assert injected
    assert (r_race / "queue" / "live.json").is_file()
    assert (r_race / "state.json").read_text(
        "utf-8"
    ) == '{"mark":{"committed_line":42}}'
    assert (r_race / "worker.log").read_text("utf-8") == "log"
    assert not (tree.state_root / "archive").exists()

    # 2. Fallback merge when self.path is ALSO recreated before staging rollback.
    monkeypatch.setattr(os, "rmdir", real_rmdir)
    r_merge = tree.state_root / "sess_merge" / "light"
    (r_merge / "queue").mkdir(parents=True)
    (r_merge / "state.json").write_text(
        '{"mark":{"committed_line":99}}', encoding="utf-8"
    )
    os.utime(r_merge / "state.json", (old_idle, old_idle))

    real_rename = os.rename
    recreated = False

    def rename_and_recreate(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        nonlocal recreated
        if not recreated and Path(src) == r_merge:
            (r_merge / "queue").mkdir(parents=True, exist_ok=True)
            (r_merge / "queue" / "ev1.json").write_text(
                json.dumps(tree.event(id="1")), encoding="utf-8"
            )
            real_rename(src, dst, *args, **kwargs)
            recreated = True
            (r_merge / "queue").mkdir(parents=True, exist_ok=True)
            (r_merge / "queue" / "ev2.json").write_text(
                json.dumps(tree.event(id="2")), encoding="utf-8"
            )
            return
        real_rename(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "rename", rename_and_recreate)
    Root(r_merge).prune(now)

    assert recreated
    assert (r_merge / "queue" / "ev1.json").is_file()
    assert (r_merge / "queue" / "ev2.json").is_file()
    assert (r_merge / "state.json").read_text(
        "utf-8"
    ) == '{"mark":{"committed_line":99}}'
    assert not (tree.state_root / "archive").exists()


def test_inspect_refuses_archive_with_fresh_tmp_or_unknown_entries(
    tree: Any, clock: Any
) -> None:
    clock.set(5_000_000.0)
    now = clock.now
    old_idle = now - _config.IDLE_STATE_PRUNE_S - 10.0

    for label, relpath in (
        ("fresh_root_tmp", ".state.json.1.abc.tmp"),
        ("unknown_root_file", "extra.txt"),
        ("fresh_queue_tmp", "queue/.ev.1.abc.tmp"),
        ("unknown_queue_file", "queue/extra.txt"),
    ):
        root = tree.state_root / f"sess_{label}" / "light"
        (root / "queue").mkdir(parents=True)
        (root / "state.json").write_text('{"mark":{}}', encoding="utf-8")
        os.utime(root / "state.json", (old_idle, old_idle))
        extra = root / relpath
        extra.write_text("keep", encoding="utf-8")
        os.utime(extra, (now - 5.0, now - 5.0))

        inspected = Root(root)._inspect(now)
        assert inspected is not None
        assert inspected.archive is False
        Root(root).prune(now)
        assert (root / "state.json").is_file()
        assert extra.is_file()


@pytest.mark.parametrize(
    "rotation", ["idle", "fingerprint", "launch", "max_turns", "max_context", "crash"]
)
def test_work_tokens_stateful_rotation_after_skip_has_no_transcript_blind_spot(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    plugin: Any,
    monkeypatch: pytest.MonkeyPatch,
    rotation: str,
) -> None:
    clock.set(1_000_000.0)
    preamble_ver = ["v1"]
    skip_next = [False]
    deltas: list[tuple[int, int, str]] = []

    def _prompt(ctx: Any) -> str | None:
        assert ctx.cursor is not None
        deltas.append(
            (ctx.cursor.last_seen_line, ctx.cursor.committed_line, ctx.cursor.delta)
        )
        if skip_next[0]:
            skip_next[0] = False
            return None
        return "review " + ctx.cursor.delta

    mod = plugin.register(Plugin(lambda _c: preamble_ver[0], _prompt, lambda *_: ()))
    conf = tree.conf({"p": mod}, workspace="transcript")
    conf["helper"]["light"]["work_tokens"] = 100
    conf["helper"]["light"]["idle_s"] = 60

    tx = tree.write_transcript(f"wt_{rotation}.jsonl", ["round1-alpha"])
    sid = f"s-wt-{rotation}"
    root = tree.root_for(sid, "light")

    def enqueue_and_run(name: str, *, advance_s: float = 65.0) -> bool:
        queued = _enq(tree, sid, name, tx)
        os.utime(tx, (clock.now, clock.now))
        os.utime(queued, (clock.now, clock.now))
        clock.advance(advance_s)
        return _cli.batch(root, conf)

    if rotation == "max_turns":
        monkeypatch.setattr(_config, "MAX_TURNS", 1)
    if rotation == "max_context":
        fake_agent.add_turn(
            "ok1", next_sid="sid-1", context_tokens=_config.MAX_CONTEXT + 10
        )
    else:
        fake_agent.add_turn("ok1", next_sid="sid-1", context_tokens=100)

    # Round 1: active turn sees line 1.
    assert enqueue_and_run("1.json") is True
    assert deltas[-1][0] == 0 and "round1-alpha" in deltas[-1][2]
    st1 = tree.read_state(root)
    assert st1 is not None
    assert st1["mark"]["committed_line"] == 1
    assert st1["mark"]["line"] == 1

    # Round 2: line 2 arrives, plugin skips it (no model turn).
    tree.append_transcript(tx, ["round2-skipped-secret"])
    skip_next[0] = True
    assert enqueue_and_run("2.json") is True
    st2 = tree.read_state(root)
    assert st2 is not None
    assert st2["mark"]["committed_line"] == 2
    assert st2["mark"]["line"] == 1

    # Trigger rotation before Round 3.
    if rotation == "idle":
        clock.advance(_config.IDLE_S + 10.0)
    elif rotation == "fingerprint":
        preamble_ver[0] = "v2"
    elif rotation == "launch":
        conf["helper"]["light"]["launch"] = {"model": "other-model"}
    elif rotation == "crash":
        st_seed = Root(root).load()
        st_seed["crashes"] = {"3.json": 1}
        Root(root).save(st_seed)

    # Round 3: line 3 arrives on rotated fresh session -> MUST see line 2 AND line 3,
    # and MUST NOT replay line 1.
    tree.append_transcript(tx, ["round3-beta"])
    fake_agent.add_turn("ok3", next_sid="sid-3", context_tokens=100)
    assert enqueue_and_run("3.json") is True
    assert fake_agent.session_turns[-1]["resume_id"] is None
    last_seen, committed, delta = deltas[-1]
    assert (last_seen, committed) == (1, 2)
    assert "round2-skipped-secret" in delta
    assert "round3-beta" in delta
    assert "round1-alpha" not in delta


def test_work_tokens_first_round_skipped_is_not_lost_on_second_round(
    tree: Any, fake_agent: Any, clock: Any, plugin: Any
) -> None:
    clock.set(1_000_000.0)
    skip_first = [True]
    seen_deltas: list[str] = []

    def _prompt(ctx: Any) -> str | None:
        assert ctx.cursor is not None
        seen_deltas.append(ctx.cursor.delta)
        if skip_first[0]:
            skip_first[0] = False
            return None
        return "go " + ctx.cursor.delta

    mod = plugin.register(Plugin(lambda _c: "PRE", _prompt, lambda *_: ()))
    conf = tree.conf({"p": mod}, workspace="transcript")
    conf["helper"]["light"]["work_tokens"] = 100
    conf["helper"]["light"]["idle_s"] = 60

    tx = tree.write_transcript("wt_first_skip.jsonl", ["first-line-must-not-vanish"])
    root = tree.root_for("s-wt-first", "light")

    q1 = _enq(tree, "s-wt-first", "1.json", tx)
    os.utime(tx, (clock.now, clock.now))
    os.utime(q1, (clock.now, clock.now))
    clock.advance(65.0)
    assert _cli.batch(root, conf) is True
    st1 = tree.read_state(root)
    assert st1 is not None and st1["mark"]["committed_line"] == 1
    assert st1["mark"]["line"] == 0

    tree.append_transcript(tx, ["second-line"])
    q2 = _enq(tree, "s-wt-first", "2.json", tx)
    os.utime(tx, (clock.now, clock.now))
    os.utime(q2, (clock.now, clock.now))
    clock.advance(65.0)
    fake_agent.add_turn("ok", next_sid="sid-1")
    assert _cli.batch(root, conf) is True
    assert "first-line-must-not-vanish" in seen_deltas[-1]
    assert "second-line" in seen_deltas[-1]


@pytest.mark.parametrize("skip_first_round", [False, True])
def test_work_tokens_skipped_user_msg_plus_500_progress_records_not_dropped(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    plugin: Any,
    skip_first_round: bool,
) -> None:
    clock.set(1_000_000.0)
    skip_next = [skip_first_round]
    seen_deltas: list[str] = []

    def _prompt(ctx: Any) -> str | None:
        assert ctx.cursor is not None
        seen_deltas.append(ctx.cursor.delta)
        if skip_next[0]:
            skip_next[0] = False
            return None
        return "go " + ctx.cursor.delta

    mod = plugin.register(Plugin(lambda _c: "PRE", _prompt, lambda *_: ()))
    conf = tree.conf({"p": mod}, workspace="transcript")
    conf["helper"]["light"]["work_tokens"] = 100
    conf["helper"]["light"]["idle_s"] = 60

    sid = f"s-wt-500-prog-{skip_first_round}"
    tx = tree.write_transcript(f"wt_500_prog_{skip_first_round}.jsonl", [])
    root = tree.root_for(sid, "light")

    def enqueue_and_run(name: str) -> bool:
        queued = _enq(tree, sid, name, tx)
        os.utime(tx, (clock.now, clock.now))
        os.utime(queued, (clock.now, clock.now))
        clock.advance(65.0)
        return _cli.batch(root, conf)

    if not skip_first_round:
        tree.append_transcript(tx, ["round1-anchor"])
        fake_agent.add_turn("ok1", next_sid="sid-1")
        assert enqueue_and_run("1.json") is True
        skip_next[0] = True

    # Skipped round: 1 user message followed by 500 silent progress records.
    progress = {"type": "progress", "data": {"type": "hook_progress"}}
    tree.append_transcript(
        tx, ["skipped-user-before-500-progress", *([progress] * 500)]
    )
    assert enqueue_and_run("2.json") is True

    # Next active round (both seen==0 and seen==1 cases) must see BOTH the skipped
    # user message and the new user message.
    tree.append_transcript(tx, ["next-user-after-500-progress"])
    fake_agent.add_turn("ok-final", next_sid="sid-2")
    assert enqueue_and_run("3.json") is True
    assert "skipped-user-before-500-progress" in seen_deltas[-1]
    assert "next-user-after-500-progress" in seen_deltas[-1]
    if not skip_first_round:
        assert "round1-anchor" not in seen_deltas[-1]


def test_keyed_hash_digit_post_key_does_not_collide_with_keyless_ordinal(
    tree: Any, fake_agent: Any, clock: Any, inbox: Any, plugin: Any
) -> None:
    clock.set(1_000_000.0)

    # 1. Both keyed "#0" / "##0" and keyless ordinal #0 / #1 deliver without suppressing each other.
    mod = plugin.register(
        Plugin(
            lambda _c: "pre",
            lambda _c: "go",
            lambda _c, _r: (
                Post("keyed-hash-0", "#0"),
                Post("keyless-ord-0", ""),
                Post("keyless-ord-1", ""),
                Post("keyed-hash-1", "#1"),
                Post("keyed-double-hash-0", "##0"),
            ),
        )
    )
    conf = tree.conf({"p": mod}, inbox_cmd=inbox.cmd)
    root = tree.root_for("s-hashkey", "light")
    _enq(tree, "s-hashkey", "1.json")
    fake_agent.add_turn("ok")
    assert _cli.batch(root, conf) is True
    assert inbox.texts() == [
        "keyed-hash-0",
        "keyless-ord-0",
        "keyless-ord-1",
        "keyed-hash-1",
        "keyed-double-hash-0",
    ]

    # 2. Reverse order (keyless before keyed "#0") and retry dedup + delivered_receipts_for round-trip.
    r = Root(tree.root_for("s-hashkey-direct", "light"))
    r.path.mkdir(parents=True)
    st = r.load()
    logger = logging.getLogger(__name__)
    ev = tree.event(session_id="s-hashkey-direct")
    before_direct = len(inbox.texts())

    _batch.deliver_post(
        Post("ord0", ""), "p:", ev, st, conf, ordinal=0, root=r, log=logger
    )
    _batch.deliver_post(
        Post("k0", "#0"), "p:#0", ev, st, conf, ordinal=0, root=r, log=logger
    )
    _batch.deliver_post(
        Post("k00", "##0"), "p:##0", ev, st, conf, ordinal=0, root=r, log=logger
    )
    # Re-delivering the exact same posts deduplicates each independently.
    _batch.deliver_post(
        Post("ord0-dup", ""), "p:", ev, st, conf, ordinal=0, root=r, log=logger
    )
    _batch.deliver_post(
        Post("k0-dup", "#0"), "p:#0", ev, st, conf, ordinal=0, root=r, log=logger
    )
    _batch.deliver_post(
        Post("k00-dup", "##0"), "p:##0", ev, st, conf, ordinal=0, root=r, log=logger
    )

    assert inbox.texts()[before_direct:] == ["ord0", "k0", "k00"]
    assert st["delivered"] == ["p:#0", "p:##0", "p:###0"]
    assert _reply.delivered_receipts_for(st, "p") == ("#0", "##0")

    # Even with empty posted (e.g. only delivered populated), delivered_receipts_for decodes
    # escaped keyed # keys and skips keyless ordinals.
    st_only_deliv = r.load()
    st_only_deliv["posted"] = {}
    st_only_deliv["delivered"] = [
        "p:#0",
        "p:#12",
        "p:##0",
        "p:##12",
        "p:###0",
        "p:plain",
    ]
    assert _reply.delivered_receipts_for(st_only_deliv, "p") == (
        "#0",
        "#12",
        "##0",
        "plain",
    )
