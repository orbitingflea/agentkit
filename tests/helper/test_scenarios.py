"""End-to-end golden behavior pins driven through entrypoint(['run', root])."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from agentkit.helper import BatchRequest, Ctx, Plugin, Post
from agentkit.helper._cli import entrypoint

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
_TELEMETRY_KEYS = (
    "ts",
    "helper",
    "session",
    "status",
    "runner",
    "model",
    "request_key",
    "max_concurrency",
)


def _cursor_prompt(ctx: Ctx) -> str:
    assert ctx.cursor is not None
    c = ctx.cursor
    return f"seen={c.last_seen_line} committed={c.committed_line}\n{c.delta}"


class _Scenario:
    def __init__(
        self,
        tree: Any,
        agent: Any,
        clock: Any,
        spawner: Any,
        inbox: Any,
        plugin: Any,
    ) -> None:
        self.tree = tree
        self.agent = agent
        self.clock = clock
        self.spawner = spawner
        self.inbox = inbox
        self.plugin = plugin
        self._inos: dict[int, str] = {}
        self._fps: dict[str, str] = {}

    def tx(self, name: str, entries: Sequence[str], label: str = "tx") -> Path:
        path = self.tree.write_transcript(name, entries)
        self._inos[path.stat().st_ino] = f"<INO:{label}>"
        return path

    def enqueue(
        self,
        session_id: str,
        helper: str,
        *,
        tx: Path | None = None,
        name: str | None = None,
        **extra: Any,
    ) -> Path:
        ev: dict[str, Any] = {
            "event": "Stop",
            "agent": "claude",
            "launch": "interactive-cli",
            "session_id": session_id,
            **extra,
        }
        if tx is not None:
            ev["transcript_path"] = str(tx)
        return self.tree.enqueue(session_id, helper, ev, name=name)

    def setup(
        self,
        session_id: str,
        helper: str,
        plugin_obj: Plugin,
        *,
        plugin_name: str = "watch",
        workspace: str = "transcript",
        stateless: bool = False,
        max_context: int | None = None,
    ) -> Path:
        mod = self.plugin.register(plugin_obj)
        lines = [
            f"inbox_cmd = {json.dumps(self.inbox.cmd)}",
            f"[helper.{helper}]",
            f'workspace = "{workspace}"',
            'launch = { runner = "claude", model = "m" }',
            'launches = ["t3-thread"]',
            'when = [{ events = ["Stop"] }]',
        ]
        if workspace == "transcript":
            lines.append("read_files = false")
        if stateless:
            lines.append("stateless = true")
        if max_context is not None:
            lines.append(f"max_context = {max_context}")
        lines.append(f'[plugin.{plugin_name}]\nentry = "{mod}"\nhelper = "{helper}"')
        self.tree.write_config("\n".join(lines) + "\n")
        return self.tree.root_for(session_id, helper)

    def _norm_path(self, raw: str) -> str:
        for prefix in (str(self.tree.tmp.resolve()), str(self.tree.tmp)):
            if raw.startswith(prefix):
                return "<TMP>" + raw[len(prefix) :]
        return raw

    def _norm_fp(self, fp: str) -> str:
        assert len(fp) == 64 and all(c in "0123456789abcdef" for c in fp)
        return self._fps.setdefault(fp, f"<FP:{len(self._fps) + 1}>")

    def _norm_state(self, state: dict[str, Any] | None) -> dict[str, Any] | None:
        if state is None:
            return None
        out = copy.deepcopy(state)
        talk = out.get("talk")
        if isinstance(talk, dict) and isinstance(talk.get("fingerprint"), str):
            talk["fingerprint"] = self._norm_fp(talk["fingerprint"])
        mark = out.get("mark")
        if isinstance(mark, dict) and "target" in mark:
            target = mark.pop("target")
            cursor = mark.pop("cursor")
            assert target["kind"] == cursor["kind"] == "file"
            path = Path(target["path"])
            assert cursor["inode"] == path.stat().st_ino
            assert cursor["byte_offset"] == mark["size_bytes"]
            assert (
                cursor["prefix_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
            )
            mark["path"] = self._norm_path(str(path))
            mark["ino"] = self._inos[cursor["inode"]]
        return out

    @staticmethod
    def _norm_tel(rec: Mapping[str, Any]) -> dict[str, Any]:
        return {k: rec[k] for k in _TELEMETRY_KEYS if k in rec}

    def step(self, label: str, root: Path) -> dict[str, Any]:
        prev_turns = len(self.agent.session_turns)
        prev_runs = len(self.agent.runs)
        prev_inbox = len(self.inbox.records())
        prev_tel = len(self.tree.read_telemetry())
        old_umask = os.umask(0o022)
        os.umask(old_umask)
        try:
            rc = entrypoint(["run", str(root)])
        finally:
            os.umask(old_umask)
        assert self.spawner.calls == []
        return {
            "step": label,
            "rc": rc,
            "queue": self.tree.queue_files(root),
            "dead": self.tree.dead_files(root),
            "state": self._norm_state(self.tree.read_state(root)),
            "inbox": self.inbox.records()[prev_inbox:],
            "session_turns": self.agent.session_turns[prev_turns:],
            "runs": self.agent.runs[prev_runs:],
            "telemetry": [
                self._norm_tel(r) for r in self.tree.read_telemetry()[prev_tel:]
            ],
        }


@pytest.fixture
def sc(
    tree: Any,
    fake_agent: Any,
    clock: Any,
    spawner: Any,
    inbox: Any,
    plugin: Any,
) -> _Scenario:
    return _Scenario(tree, fake_agent, clock, spawner, inbox, plugin)


def _assert_golden(name: str, steps: list[dict[str, Any]]) -> None:
    payload = {"scenario": name, "steps": steps}
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path = GOLDEN_DIR / f"{name}.json"
    if os.environ.get("UPDATE_GOLDEN") == "1":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered, encoding="utf-8")
    expected_text = path.read_text(encoding="utf-8")
    assert payload == json.loads(expected_text)
    assert rendered == expected_text


def test_scenario_stateful(sc: _Scenario) -> None:
    root = sc.setup(
        "sess-stateful",
        "light",
        Plugin(
            preamble=lambda _c: "PREAMBLE_STATEFUL",
            prompt=_cursor_prompt,
            handle=lambda _c, r: (
                (Post(r.reply, key="task-a", wake_after_s=60),) if r.reply else ()
            ),
            mcp_tools=("tool/a",),
        ),
    )
    tx = sc.tx("tx.jsonl", ["hello", "world"])

    sc.agent.add_turn("Check task A", next_sid="native-1", context_tokens=1200)
    sc.enqueue("sess-stateful", "light", tx=tx)
    s1 = sc.step("turn1_open_and_deliver", root)

    sc.clock.advance(120)
    sc.tree.append_transcript(tx, ["next-1", "next-2"])
    sc.agent.add_turn("", context_tokens=1800)
    sc.enqueue("sess-stateful", "light", tx=tx)
    s2 = sc.step("turn2_resume_silent", root)

    _assert_golden("stateful", [s1, s2])


def test_scenario_merged(sc: _Scenario) -> None:
    mod_a = sc.plugin.register(
        Plugin(
            preamble=lambda _c: "PRE_ALPHA",
            prompt=lambda c: f"A:{c.cursor.delta if c.cursor else ''}",
            handle=lambda _c, r: (Post(f"A:{r.reply}", key="ka"),),
            mcp_tools=("t/alpha",),
        )
    )
    mod_b = sc.plugin.register(
        Plugin(
            preamble=lambda _c: "PRE_BETA",
            prompt=lambda c: (
                None
                if c.cursor is None or "skip-beta" in c.cursor.delta
                else f"B:{c.cursor.delta}"
            ),
            handle=lambda _c, r: (Post(f"B:{r.reply}", key="kb"),),
            mcp_tools=("t/beta",),
        )
    )
    sc.tree.write_config(
        f"inbox_cmd = {json.dumps(sc.inbox.cmd)}\n"
        '[helper.light]\nworkspace = "transcript"\nread_files = false\n'
        'launch = { runner = "claude", model = "m" }\n'
        'launches = ["t3-thread"]\nwhen = [{ events = ["Stop"] }]\n'
        f'[plugin.alpha]\nentry = "{mod_a}"\nhelper = "light"\n'
        f'[plugin.beta]\nentry = "{mod_b}"\nhelper = "light"\n'
    )
    tx = sc.tx("tx.jsonl", ["m1"])
    root = sc.tree.root_for("sess-merged", "light")

    sc.agent.add_turn(
        '```json\n{"alpha": "one", "beta": "two"}\n```',
        next_sid="merged-1",
        context_tokens=300,
    )
    sc.enqueue("sess-merged", "light", tx=tx)
    s1 = sc.step("both_active_json_reply", root)

    sc.clock.advance(60)
    sc.tree.append_transcript(tx, ["skip-beta"])
    sc.agent.add_turn("only-alpha", context_tokens=450)
    sc.enqueue("sess-merged", "light", tx=tx)
    s2 = sc.step("single_active_plain_reply", root)

    _assert_golden("merged", [s1, s2])


def test_scenario_stateless(sc: _Scenario) -> None:
    root = sc.setup(
        "sess-stateless",
        "batch",
        Plugin(
            preamble=lambda _c: "STATELESS_RULES",
            prompt=_cursor_prompt,
            handle=lambda _c, r: (Post(r.reply, key="sl"),),
        ),
        stateless=True,
    )
    tx = sc.tx("tx.jsonl", ["s1", "s2"])

    sc.agent.add_run("sl-out")
    sc.enqueue("sess-stateless", "batch", tx=tx)
    s1 = sc.step("ok_with_system_prompt", root)

    sc.clock.advance(60)
    sc.tree.append_transcript(tx, ["s3", "s4"])
    sc.agent.add_run("", status="error", error_kind="input_too_large")
    sc.enqueue("sess-stateless", "batch", tx=tx)
    s2 = sc.step("permanent_input_too_large_commits", root)

    _assert_golden("stateless", [s1, s2])


def test_scenario_requests(sc: _Scenario) -> None:
    def _requests(ctx: Ctx) -> tuple[BatchRequest, ...]:
        assert ctx.cursor is not None
        if "empty" in ctx.cursor.delta:
            return ()
        return (
            BatchRequest("k1", "SYS1", f"P1:{ctx.cursor.delta}"),
            BatchRequest("k2", None, f"P2:{ctx.cursor.delta}"),
        )

    def _handle(_ctx: Ctx, results: Any) -> tuple[Post, ...]:
        summary = ",".join(
            f"{r.key}:{r.record.status}:{r.record.reply or r.record.error_kind}"
            for r in results
        )
        return (Post(summary, key="batch"),)

    root = sc.setup(
        "sess-requests",
        "batch",
        Plugin(
            preamble=lambda _c: "UNUSED",
            prompt=lambda _c: None,
            handle=_handle,
            requests=_requests,
        ),
        plugin_name="reqp",
        stateless=True,
    )
    tx = sc.tx("tx.jsonl", ["r1", "r2"])

    sc.agent.add_run("ok-1")
    sc.agent.add_run("", status="error", error_kind="timeout")
    sc.enqueue("sess-requests", "batch", tx=tx)
    s1 = sc.step("partial_ok_delivers_summary", root)

    sc.clock.advance(60)
    sc.tree.append_transcript(tx, ["empty"])
    sc.enqueue("sess-requests", "batch", tx=tx)
    s2 = sc.step("empty_requests_commits_without_run", root)

    _assert_golden("requests", [s1, s2])


def test_scenario_retain(sc: _Scenario) -> None:
    root = sc.setup(
        "sess-retain",
        "light",
        Plugin(
            preamble=lambda _c: "PRE_RETAIN",
            prompt=lambda c: f"ids={[e['id'] for e in c.events]}",
            handle=lambda _c, r: (Post(r.reply, key="r"),),
        ),
        workspace="empty",
    )

    sc.agent.add_turn(raise_exc=RuntimeError("upstream down"))
    sc.enqueue("sess-retain", "light", id="e1")
    s1 = sc.step("turn_error_retains_with_backoff", root)

    sc.clock.advance(30)
    s2 = sc.step("backoff_blocks_early_retry", root)

    sc.clock.advance(35)
    sc.agent.add_turn("recovered", next_sid="ret-1", context_tokens=80)
    s3 = sc.step("retry_after_backoff_commits", root)

    _assert_golden("retain", [s1, s2, s3])


def test_scenario_crash(sc: _Scenario) -> None:
    root = sc.setup(
        "sess-crash",
        "light",
        Plugin(
            preamble=lambda _c: "PRE_CRASH",
            prompt=_cursor_prompt,
            handle=lambda _c, r: (Post(r.reply, key="c"),),
        ),
    )
    tx = sc.tx("tx.jsonl", ["c1", "c2"])

    sc.agent.add_turn("first", next_sid="alive-1", context_tokens=200)
    sc.enqueue("sess-crash", "light", tx=tx)
    s1 = sc.step("establish_session", root)

    sc.clock.advance(60)
    sc.tree.append_transcript(tx, ["c3", "c4"])
    sc.enqueue("sess-crash", "light", tx=tx, name="0002.json")
    st = sc.tree.read_state(root)
    assert st is not None
    st["crashes"] = {"0002.json": 1}
    sc.tree.write_state(root, st)
    sc.agent.add_turn("after-crash", next_sid="fresh-2", context_tokens=250)
    s2 = sc.step("recover_after_prior_crash", root)

    _assert_golden("crash", [s1, s2])


def test_scenario_rotation(sc: _Scenario) -> None:
    root = sc.setup(
        "sess-rotation",
        "light",
        Plugin(
            preamble=lambda _c: "PRE_ROT",
            prompt=_cursor_prompt,
            handle=lambda c, r: (
                Post(r.reply, key=f"t{c.cursor.total_lines if c.cursor else 0}"),
            ),
        ),
        max_context=500,
    )
    tx_a = sc.tx("tx_a.jsonl", ["a1", "a2"], label="tx_a")

    sc.agent.add_turn("r1", next_sid="rot-1", context_tokens=100)
    sc.enqueue("sess-rotation", "light", tx=tx_a)
    s1 = sc.step("initial_tx_a", root)

    sc.clock.advance(60)
    sc.tree.append_transcript(tx_a, ["a3"])
    sc.agent.add_turn("r2", context_tokens=600)
    sc.enqueue("sess-rotation", "light", tx=tx_a)
    s2 = sc.step("context_limit_drops_talk", root)

    sc.clock.advance(60)
    tx_b = sc.tx("tx_b.jsonl", ["b1"], label="tx_b")
    sc.agent.add_turn("r3", next_sid="rot-2", context_tokens=90)
    sc.enqueue("sess-rotation", "light", tx=tx_b)
    s3 = sc.step("new_transcript_file_resets_cursor", root)

    _assert_golden("rotation", [s1, s2, s3])


def test_scenario_cooldown(sc: _Scenario) -> None:
    root = sc.setup(
        "sess-cooldown",
        "light",
        Plugin(
            preamble=lambda _c: "PRE_CD",
            prompt=lambda c: f"id={c.events[-1]['id']}",
            handle=lambda _c, r: (Post(r.reply, key="same", cooldown_s=300.0),),
        ),
        workspace="empty",
    )

    sc.agent.add_turn("nudge-1", next_sid="cd-1")
    sc.enqueue("sess-cooldown", "light", id="e1")
    s1 = sc.step("first_post_delivers", root)

    sc.clock.advance(100)
    sc.agent.add_turn("nudge-2")
    sc.enqueue("sess-cooldown", "light", id="e2")
    s2 = sc.step("within_cooldown_suppressed", root)

    sc.clock.advance(205)
    sc.agent.add_turn("nudge-3")
    sc.enqueue("sess-cooldown", "light", id="e3")
    s3 = sc.step("after_cooldown_delivers", root)

    _assert_golden("cooldown", [s1, s2, s3])


def test_scenario_dead_letter(sc: _Scenario) -> None:
    root = sc.setup(
        "sess-dead",
        "light",
        Plugin(
            preamble=lambda _c: "PRE_DL",
            prompt=lambda _c: "go",
            handle=lambda _c, _r: (),
        ),
        workspace="empty",
    )
    sc.tree.write_state(
        root,
        {
            "talk": None,
            "mark": {},
            "posted": {},
            "delivered": [],
            "delivered_for": [],
            "crashes": {"0002_maxcrash.json": 3},
            "first_fail": {},
            "retry_at": 0.0,
        },
    )
    sc.tree.enqueue_raw("sess-dead", "light", "{not json", name="0001_bad.json")
    sc.enqueue("sess-dead", "light", name="0002_maxcrash.json", id="maxc")
    sc.enqueue("sess-dead", "light", name="0003_ttl.json", id="ttl")

    sc.agent.add_turn(raise_exc=RuntimeError("outage-1"))
    s1 = sc.step("malformed_and_max_crashes_quarantined", root)

    sc.clock.advance(3305)
    sc.agent.add_turn(raise_exc=RuntimeError("outage-2"))
    s2 = sc.step("ttl_expired_quarantined", root)

    _assert_golden("dead-letter", [s1, s2])
