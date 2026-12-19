"""Delivery receipts, cooldown validation, fault isolation, and state-edge tests (M4-M5)."""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest

from agentkit.helper import Plugin, Post, State, _batch, _cli, _config, _reply
from agentkit.helper._root import Root


def test_m4_keyless_receipt_cooldown_validation_and_callback_safety(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    plugin: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock.set(1_000_000.0)
    inbox_log = tree.tmp / "inbox.log"
    fail_second = tree.tmp / "fail_second"
    fail_second.write_text("1", encoding="utf-8")
    inbox_script = tree.make_script(
        "inbox.py",
        f"import pathlib, sys\nb = sys.stdin.read()\n"
        f"if b == 'second' and pathlib.Path({str(fail_second)!r}).exists():\n"
        f"    print('out-msg'); print('err-msg', file=sys.stderr); sys.exit(1)\n"
        f"open({str(inbox_log)!r}, 'a').write(b + '\\n')\n",
    )

    def _bad_cb() -> None:
        raise RuntimeError("callback bug")

    mod = plugin.register(
        Plugin(
            lambda c: "pre",
            lambda c: "go",
            lambda c, r: (
                Post("first", "", cooldown_s=float("nan"), on_delivered=_bad_cb),
                Post("second", "", cooldown_s=0.0),
            ),
        )
    )
    conf = tree.conf({"p": mod}, inbox_cmd=[str(inbox_script)])
    root = tree.root_for("s-m4", "light")
    tree.enqueue(
        "s-m4", "light", tree.event(session_id="sess-m"), name="1.1.aaaaaaaa.json"
    )

    with caplog.at_level(logging.WARNING):
        _cli.run(root, conf)
    # State commits before _bad_cb raises, so 'first' is recorded and batch retains.
    assert inbox_log.read_text("utf-8").splitlines() == ["first"]
    assert any("invalid cooldown_s" in r.message for r in caplog.records)

    # Retry 1 skips 'first' via ordinal receipt, then hits failing 'second' and logs stdout/stderr.
    clock.advance(_config.RETRY_S + 1.0)
    with caplog.at_level(logging.WARNING):
        _cli.run(root, conf)
    assert inbox_log.read_text("utf-8").splitlines() == ["first"]
    assert any(
        "err-msg" in r.message and "out-msg" in r.message for r in caplog.records
    )

    # Retry 2 skips 'first' via ordinal receipt, delivers 'second', then clears receipts.
    fail_second.unlink()
    clock.advance(_config.RETRY_S + 1.0)
    _cli.run(root, conf)
    assert inbox_log.read_text("utf-8").splitlines() == ["first", "second"]
    assert Root(root).load()["delivered"] == []
    assert Root(root).load()["delivered_for"] == []

    # Invalid bool / negative cooldown_s falls back to 0.0 cleanly.
    state: State = {
        "talk": None,
        "mark": {},
        "posted": {},
        "delivered": [],
        "crashes": {},
        "first_fail": {},
        "retry_at": 0.0,
    }
    ev = tree.event(session_id="sess-m")
    _batch.deliver_post(Post("bool-cd", "kb", cooldown_s=True), "p:kb", ev, state, conf)
    _batch.deliver_post(Post("neg-cd", "kn", cooldown_s=-5.0), "p:kn", ev, state, conf)
    assert inbox_log.read_text("utf-8").splitlines()[-2:] == ["bool-cd", "neg-cd"]


def test_m5_merged_reply_fault_isolation_and_load_state_clamping(
    tree: Any, fake_agent: Any, clock: Any, inbox: Any, plugin: Any
) -> None:
    clock.set(1_000_000.0)

    def _boom_handle(ctx: Any, rec: Any) -> tuple[Post, ...]:
        raise RuntimeError("plugin a crashed")

    ma = plugin.register(Plugin(lambda c: "pre-a", lambda c: "a", _boom_handle))
    mb = plugin.register(
        Plugin(
            lambda c: "pre-b", lambda c: "b", lambda c, r: (Post(f"b:{r.reply}", "kb"),)
        )
    )
    conf = tree.conf({"a": ma, "b": mb}, inbox_cmd=inbox.cmd)
    fake_agent.add_turn(json.dumps({"a": "x", "b": "good"}), context_tokens=10)
    root = tree.root_for("s-m5", "light")
    tree.enqueue(
        "s-m5", "light", tree.event(session_id="sess-m"), name="1.1.aaaaaaaa.json"
    )
    _cli.run(root, conf)
    assert inbox.texts() == ["b:good"]
    assert tree.queue_files(root) == ["1.1.aaaaaaaa.json"]
    for _ in range(_config.MAX_TRIES - 1):
        clock.advance(_config.RETRY_S + 1.0)
        fake_agent.add_turn("retry-a", context_tokens=10)
        _cli.run(root, conf)
    assert inbox.texts() == ["b:good"]
    assert tree.queue_files(root) == []

    # load_state clamps past timestamps to now, resets invalid/over-horizon deadlines, and ignores legacy keys.
    tree.write_state(
        root,
        {
            "talk": {"fingerprint": "f", "resume_id": "r", "turns": 1, "at": -5.0},
            "mark": {"ran_at": -1.0, "fail_at": 999.0, "line": True},
            "posted": {"p:k": -2.0},
            "first_fail": {"a.json": clock.now + 5.0},
            "retry_at": clock.now + _config.RETRY_S + 5.0,
            "fails": {"a.json": 2},
        },
    )
    st = Root(root).load()
    assert st["talk"] is not None and st["talk"]["at"] == 0.0
    assert st["mark"] == {"ran_at": 0.0}
    assert st["posted"] == {"p:k": 0.0}
    assert st["first_fail"] == {"a.json": clock.now}
    assert st["retry_at"] == 0.0
    assert "fails" not in st


def test_edge_cases_surrogate_cooldown_fences_and_delivered_scope(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    inbox: Any,
    plugin: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 1. Keyless Post with lone UTF-16 surrogate & huge integer cooldown_s deliver cleanly.
    conf: dict[str, Any] = {"inbox_cmd": inbox.cmd}
    st: State = {
        "talk": None,
        "mark": {},
        "posted": {},
        "delivered": [],
        "crashes": {},
        "first_fail": {},
        "retry_at": 0.0,
    }
    with caplog.at_level(logging.WARNING):
        _batch.deliver_post(
            Post("keyless \ud800 ok", "", cooldown_s=10**5000),
            "p:",
            tree.event(session_id="sess-m"),
            st,
            conf,
        )
    assert inbox.texts() == ["keyless ? ok"]
    assert any("invalid cooldown_s <int>" in r.getMessage() for r in caplog.records)

    # 2. Non-JSON fenced blocks alongside JSON fenced block parse reliably.
    for text in (
        'Checked:\n```python\nx = 1\n```\n```json\n{"a": "ok", "b": "ok"}\n```',
        'Ran:\n```bash\npytest -q\n```\n\n```json\n{"a": "ok", "b": "ok"}\n```',
        '```json\n{"a": "ok", "b": "ok"}\n```\n```bash\necho 1\n```\n```bash\necho 2\n```',
        '```json\u00a0\n{"a": "ok", "b": "ok"}\n```',
    ):
        assert _reply._parse_merged_reply(text) == {"a": "ok", "b": "ok"}

    # 3. Coalescing 2.json with 1.json unions delivered_for so expiring 1.json keeps receipts for 2.json.
    clock.set(1_000_000.0)
    scope_log = tree.tmp / "scope.log"
    fail_k2 = tree.tmp / "fail_k2"
    fail_k2.write_text("1", encoding="utf-8")
    scope_script = tree.make_script(
        "scope_inbox.py",
        "import pathlib, sys\n"
        "b = sys.stdin.read()\n"
        f"if b == 'msg-2' and pathlib.Path({str(fail_k2)!r}).exists(): sys.exit(1)\n"
        f"open({str(scope_log)!r}, 'a', encoding='utf-8').write(b + '\\n')\n",
    )
    mp = plugin.register(
        Plugin(
            lambda c: "pre",
            lambda c: "go",
            lambda c, r: (
                Post(
                    f"msg-1-{','.join(e['id'] for e in c.events)}",
                    "k1",
                    cooldown_s=0.0,
                ),
                Post("msg-2", "k2", cooldown_s=0.0),
            ),
        )
    )
    scope_conf = tree.conf({"p": mp}, inbox_cmd=[str(scope_script)])
    root = tree.root_for("s-scope", "light")
    tree.enqueue(
        "s-scope", "light", tree.event(session_id="sess-m", id="old"), name="1.json"
    )
    _cli.run(root, scope_conf)
    clock.advance(_config.BATCH_TTL_S + 1.0)
    tree.enqueue(
        "s-scope", "light", tree.event(session_id="sess-m", id="fresh"), name="2.json"
    )
    _cli.run(root, scope_conf)
    st_mid = Root(root).load()
    assert st_mid["delivered"] == ["p:k1"]
    assert st_mid["delivered_for"] == ["2.json"]
    fail_k2.unlink()
    clock.advance(_config.RETRY_S + 1.0)
    _cli.run(root, scope_conf)
    assert scope_log.read_text("utf-8").splitlines() == [
        "msg-1-old",
        "msg-2",
    ]


class _SimulatedKill(BaseException):
    """Uncaught BaseException simulating SIGKILL after admit() checkpoint."""


def test_d2_delivered_for_unions_coalesced_files_across_ttl_and_max_crashes(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    plugin: Any,
) -> None:
    clock.set(1_000_000.0)
    inbox_log = tree.tmp / "coalesce.log"
    fail_k2 = tree.tmp / "fail_k2_c"
    fail_k2.write_text("1", encoding="utf-8")
    inbox_script = tree.make_script(
        "coalesce_inbox.py",
        "import pathlib, sys\n"
        "b = sys.stdin.read()\n"
        f"if b == 'second' and pathlib.Path({str(fail_k2)!r}).exists(): sys.exit(1)\n"
        f"open({str(inbox_log)!r}, 'a', encoding='utf-8').write(b + '\\n')\n",
    )

    def _handle(ctx: Any, _rec: Any) -> tuple[Post, ...]:
        ids = ",".join(e["id"] for e in ctx.events)
        posts = [Post(f"first-{ids}", "k1", cooldown_s=0.0)]
        if any(e["id"] == "two" for e in ctx.events):
            posts.append(Post(f"mid-{ids}", "k3", cooldown_s=0.0))
        posts.append(Post("second", "k2", cooldown_s=0.0))
        return tuple(posts)

    mp = plugin.register(Plugin(lambda c: "pre", lambda c: "go", _handle))
    conf = tree.conf({"p": mp}, inbox_cmd=[str(inbox_script)])
    root = tree.root_for("s-d2-ttl", "light")

    # Attempt 1: 1.json delivers k1, fails k2.
    tree.enqueue(
        "s-d2-ttl", "light", tree.event(session_id="sess-d2", id="one"), name="1.json"
    )
    _cli.run(root, conf)
    st1 = Root(root).load()
    assert st1["delivered"] == ["p:k1"]
    assert st1["delivered_for"] == ["1.json"]

    # Attempt 2: 2.json coalesces before TTL; k3 delivers and k2 fails; delivered_for unions both.
    clock.advance(_config.RETRY_S + 1.0)
    tree.enqueue(
        "s-d2-ttl", "light", tree.event(session_id="sess-d2", id="two"), name="2.json"
    )
    _cli.run(root, conf)
    st2 = Root(root).load()
    assert st2["delivered"] == ["p:k1", "p:k3"]
    assert st2["delivered_for"] == ["1.json", "2.json"]

    # Attempt 3: 1.json expires TTL while 2.json stays within TTL; receipts stay scoped to 2.json.
    clock.advance(_config.BATCH_TTL_S - _config.RETRY_S)
    _cli.run(root, conf)
    assert (root / "queue" / "1.dead").is_file()
    st3 = Root(root).load()
    assert st3["delivered"] == ["p:k1", "p:k3"]
    assert st3["delivered_for"] == ["2.json"]

    # Attempt 4: k2 succeeds; neither k1 nor k3 re-sends.
    fail_k2.unlink()
    clock.advance(_config.RETRY_S + 1.0)
    _cli.run(root, conf)
    assert inbox_log.read_text("utf-8").splitlines() == [
        "first-one",
        "mid-one,two",
        "second",
    ]
    assert Root(root).load()["delivered"] == []
    assert Root(root).load()["delivered_for"] == []

    # Crash path: admit() checkpoints unioned delivered_for before SIGKILL, so max_crashes
    # dead-lettering 1.json still preserves receipts for coalesced 2.json.
    crash_log = tree.tmp / "crash_d2.log"
    crash_inbox = tree.make_script(
        "crash_d2_inbox.py",
        "import sys\n"
        f"open({str(crash_log)!r}, 'a', encoding='utf-8').write(sys.stdin.read() + '\\n')\n",
    )
    kill_once = [True]

    def _kill_handle(ctx: Any, _rec: Any) -> tuple[Post, ...]:
        if kill_once[0]:
            kill_once[0] = False
            raise _SimulatedKill("sigkill")
        return (
            Post("first", "k1", cooldown_s=0.0),
            Post("second", "k2", cooldown_s=0.0),
        )

    mk = plugin.register(Plugin(lambda c: "pre", lambda c: "go", _kill_handle))
    crash_conf = tree.conf({"p": mk}, inbox_cmd=[str(crash_inbox)])
    croot = tree.root_for("s-d2-crash", "light")
    tree.enqueue(
        "s-d2-crash", "light", tree.event(session_id="sess-d2c", id="1"), name="1.json"
    )
    tree.enqueue(
        "s-d2-crash", "light", tree.event(session_id="sess-d2c", id="2"), name="2.json"
    )
    tree.write_state(
        croot,
        {
            "delivered": ["p:k1"],
            "delivered_for": ["1.json"],
            "crashes": {"1.json": _config.MAX_TRIES - 1},
        },
    )
    with pytest.raises(_SimulatedKill):
        _cli.run(croot, crash_conf)
    st_killed = Root(croot).load()
    assert st_killed["delivered_for"] == ["1.json", "2.json"]
    assert st_killed["crashes"]["1.json"] == _config.MAX_TRIES

    _cli.run(croot, crash_conf)
    assert (croot / "queue" / "1.dead").is_file()
    assert crash_log.read_text("utf-8").splitlines() == ["second"]
    assert Root(croot).load()["delivered"] == []
    assert Root(croot).load()["delivered_for"] == []


def test_d2_keyless_ordinal_receipt_dedups_reworded_and_mixed_retries(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    plugin: Any,
) -> None:
    clock.set(1_000_000.0)
    inbox_log = tree.tmp / "ord.log"
    fail_on_second = tree.tmp / "fail_second_ord"
    fail_on_second.write_text("1", encoding="utf-8")
    inbox_script = tree.make_script(
        "ord_inbox.py",
        "import pathlib, sys\n"
        "b = sys.stdin.read()\n"
        f"if b.startswith('b:') and pathlib.Path({str(fail_on_second)!r}).exists(): sys.exit(1)\n"
        f"open({str(inbox_log)!r}, 'a', encoding='utf-8').write(b + '\\n')\n",
    )

    # 1. Single plugin: reworded keyless reply skips already-delivered ordinal #0, delivers #1.
    mp = plugin.register(
        Plugin(
            lambda c: "pre",
            lambda c: "go",
            lambda c, r: (Post(f"a:{r.reply}", ""), Post(f"b:{r.reply}", "")),
        )
    )
    conf = tree.conf({"p": mp}, inbox_cmd=[str(inbox_script)])
    fake_agent.add_turn("v1")
    fake_agent.add_turn("v2")
    root = tree.root_for("s-d2-ord", "light")
    tree.enqueue("s-d2-ord", "light", tree.event(session_id="sess-ord"), name="1.json")
    _cli.run(root, conf)
    assert inbox_log.read_text("utf-8").splitlines() == ["a:v1"]
    assert Root(root).load()["delivered"] == ["p:#0"]

    fail_on_second.unlink()
    clock.advance(_config.RETRY_S + 1.0)
    _cli.run(root, conf)
    assert inbox_log.read_text("utf-8").splitlines() == ["a:v1", "b:v2"]
    assert Root(root).load()["delivered"] == []

    # 2. Merged plugins: per-plugin ordinal receipts a:#0 / b:#0 dedup independently across rewording.
    merged_log = tree.tmp / "ord_merged.log"
    fail_b = tree.tmp / "fail_b_ord"
    fail_b.write_text("1", encoding="utf-8")
    merged_script = tree.make_script(
        "ord_merged_inbox.py",
        "import pathlib, sys\n"
        "b = sys.stdin.read()\n"
        f"if b.startswith('b:') and pathlib.Path({str(fail_b)!r}).exists(): sys.exit(1)\n"
        f"open({str(merged_log)!r}, 'a', encoding='utf-8').write(b + '\\n')\n",
    )
    ma = plugin.register(
        Plugin(lambda c: "pre-a", lambda c: "a", lambda c, r: (Post(f"a:{r.reply}"),))
    )
    mb = plugin.register(
        Plugin(lambda c: "pre-b", lambda c: "b", lambda c, r: (Post(f"b:{r.reply}"),))
    )
    mconf = tree.conf({"a": ma, "b": mb}, inbox_cmd=[str(merged_script)])
    fake_agent.add_turn(json.dumps({"a": "v1", "b": "v1"}))
    fake_agent.add_turn(json.dumps({"a": "v2", "b": "v2"}))
    mroot = tree.root_for("s-d2-mord", "light")
    tree.enqueue(
        "s-d2-mord", "light", tree.event(session_id="sess-mord"), name="1.json"
    )
    _cli.run(mroot, mconf)
    assert merged_log.read_text("utf-8").splitlines() == ["a:v1"]
    assert Root(mroot).load()["delivered"] == ["a:#0"]

    fail_b.unlink()
    clock.advance(_config.RETRY_S + 1.0)
    _cli.run(mroot, mconf)
    assert merged_log.read_text("utf-8").splitlines() == ["a:v1", "b:v2"]
    assert Root(mroot).load()["delivered"] == []

    # 3. Identical-text keyless posts and mixed keyed/keyless posts keep stable per-plugin ordinals.
    mixed_log = tree.tmp / "ord_mixed.log"
    fail_tail = tree.tmp / "fail_tail_ord"
    fail_tail.write_text("1", encoding="utf-8")
    mixed_script = tree.make_script(
        "ord_mixed_inbox.py",
        "import pathlib, sys\n"
        "b = sys.stdin.read()\n"
        f"if b.startswith('tail:') and pathlib.Path({str(fail_tail)!r}).exists(): sys.exit(1)\n"
        f"open({str(mixed_log)!r}, 'a', encoding='utf-8').write(b + '\\n')\n",
    )
    attempt = [0]

    def _mixed_handle(_ctx: Any, rec: Any) -> tuple[Post, ...]:
        attempt[0] += 1
        if attempt[0] == 1:
            return (
                Post("keyed-v1", "k1"),
                Post("dup-text", ""),
                Post("dup-text", ""),
                Post(f"tail:{rec.reply}", ""),
            )
        return (
            Post("reworded-0", ""),
            Post("reworded-1", ""),
            Post(f"tail:{rec.reply}", ""),
        )

    mm = plugin.register(Plugin(lambda c: "pre", lambda c: "go", _mixed_handle))
    xconf = tree.conf({"p": mm}, inbox_cmd=[str(mixed_script)])
    fake_agent.add_turn("r1")
    fake_agent.add_turn("r2")
    xroot = tree.root_for("s-d2-mix", "light")
    tree.enqueue("s-d2-mix", "light", tree.event(session_id="sess-mix"), name="1.json")
    _cli.run(xroot, xconf)
    assert mixed_log.read_text("utf-8").splitlines() == [
        "keyed-v1",
        "dup-text",
        "dup-text",
    ]
    assert Root(xroot).load()["delivered"] == ["p:k1", "p:#0", "p:#1"]

    fail_tail.unlink()
    clock.advance(_config.RETRY_S + 1.0)
    _cli.run(xroot, xconf)
    assert mixed_log.read_text("utf-8").splitlines() == [
        "keyed-v1",
        "dup-text",
        "dup-text",
        "tail:r2",
    ]
    assert Root(xroot).load()["delivered"] == []
