"""Structural duck-typed plugin contract and config/hook tests."""

from __future__ import annotations

import importlib
import json
import sys
import textwrap
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import Plugin, Post, _agent, _cli, _config


def _make_script(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return path


class _FakeSession:
    def __init__(
        self,
        log: list[tuple[str | None, str]],
        resume_id: str | None,
        reply: str,
    ) -> None:
        self.log = log
        self.session_id = resume_id
        self._reply = reply

    def turn(self, prompt: str) -> SimpleNamespace:
        self.log.append((self.session_id, prompt))
        self.session_id = "native-1"
        usage = SimpleNamespace(context_tokens=4_000, cache_read_tokens=0)
        return SimpleNamespace(
            record=SimpleNamespace(status="ok", reply=self._reply, usage=usage)
        )


def test_duck_typed_zero_import_plugin_runs_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod_name = "duck_sentinel_plugin"
    plugin_src = textwrap.dedent("""\
        from collections.abc import Callable, Sequence
        from typing import Any, NamedTuple


        class Post(NamedTuple):
            text: str
            key: str = ""
            cooldown_s: float = 0.0
            wake_after_s: float | None = None


        class Plugin(NamedTuple):
            preamble: Callable[[Any], str]
            prompt: Callable[[Any], str | None]
            handle: Callable[[Any, Any], Sequence[Post]]
            mcp_tools: tuple[str, ...] = ()


        def _preamble(ctx: Any) -> str:
            return f"PREAMBLE tag={ctx.options.get('tag', '')}"


        def _prompt(ctx: Any) -> str | None:
            if ctx.cursor is None:
                return None
            return f"lines={ctx.cursor.last_seen_line}->{ctx.cursor.total_lines}"


        def _handle(ctx: Any, rec: Any) -> Sequence[Post]:
            if rec.reply != "REMIND":
                return ()
            return (
                Post(
                    text="Sync tracker status.",
                    key="remind",
                    cooldown_s=float(ctx.options.get("nudge_cooldown_s", 0.0)),
                    wake_after_s=ctx.options.get("wake_after_s"),
                ),
            )


        PLUGIN = Plugin(
            preamble=_preamble,
            prompt=_prompt,
            handle=_handle,
            mcp_tools=("tracker/list",),
        )
        """)
    assert "agentkit" not in plugin_src
    plugin_dir = tmp_path / "ext_plugins"
    plugin_dir.mkdir()
    (plugin_dir / f"{mod_name}.py").write_text(plugin_src, encoding="utf-8")
    monkeypatch.syspath_prepend(str(plugin_dir))
    importlib.invalidate_caches()

    inbox_log = tmp_path / "inbox.jsonl"
    inbox_script = _make_script(
        tmp_path / "inbox.py",
        f"import json, sys\n"
        f"rec = {{'argv': sys.argv[1:], 'body': sys.stdin.read()}}\n"
        f"open({str(inbox_log)!r}, 'a').write(json.dumps(rec) + '\\n')\n"
        "print('/abs/guard/duck-1')\n",
    )
    conf: dict[str, Any] = {
        "inbox_cmd": [str(inbox_script)],
        "helper": {
            "light": {
                "workspace": "transcript",
                "launch": {"model": "m"},
                "launches": ["interactive-cli"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "mcp": {"tracker": {"command": ["my-tracker", "mcp"]}},
        "plugin": {
            "duck": {
                "entry": mod_name,
                "helper": "light",
                "options": {
                    "tag": "v1",
                    "nudge_cooldown_s": 900,
                    "wake_after_s": 300,
                },
            }
        },
    }

    opened_tools: list[list[str]] = []
    turns: list[tuple[str | None, str]] = []
    monkeypatch.setattr(
        _agent,
        "open_session",
        lambda h, m, cwd, tools, old, **_kw: (
            opened_tools.append(list(tools)),
            _FakeSession(turns, old, "REMIND"),
        )[1],
    )

    root = tmp_path / "state" / "sess" / "light"
    (root / "queue").mkdir(parents=True)
    tx = tmp_path / "tx" / "s.jsonl"
    tx.parent.mkdir()
    tx.write_text("{}\n" * 4, encoding="utf-8")

    ev = {
        "event": "Stop",
        "agent": "claude",
        "launch": "interactive-cli",
        "session_id": "s-duck",
        "cwd": "/work",
        "transcript_path": str(tx),
    }

    try:
        (root / "queue" / "1.json").write_text(json.dumps(ev), encoding="utf-8")
        assert _cli.batch(root, conf) is True

        loaded_mod = sys.modules[mod_name]
        assert not isinstance(loaded_mod.PLUGIN, Plugin)
        sample_posts = loaded_mod.PLUGIN.handle(
            SimpleNamespace(options={}), SimpleNamespace(reply="REMIND")
        )
        assert len(sample_posts) == 1 and not isinstance(sample_posts[0], Post)

        assert opened_tools == [["tracker/list"]]
        assert turns == [(None, "PREAMBLE tag=v1\n\nlines=0->4")]
        inbox_calls = [
            json.loads(line) for line in inbox_log.read_text("utf-8").splitlines()
        ]
        assert inbox_calls == [
            {
                "argv": ["--wake-after-seconds", "300", "s-duck", "-"],
                "body": "Sync tracker status.",
            }
        ]

        st1 = json.loads((root / "state.json").read_text("utf-8"))
        assert st1["talk"]["resume_id"] == "native-1"
        assert st1["mark"]["line"] == 4
        assert "duck:remind" in st1["posted"]

        tx.write_text("{}\n" * 7, encoding="utf-8")
        (root / "queue" / "2.json").write_text(json.dumps(ev), encoding="utf-8")
        assert _cli.batch(root, conf) is True

        assert turns[-1] == ("native-1", "lines=4->7")
        assert len(inbox_log.read_text("utf-8").splitlines()) == 1
    finally:
        sys.modules.pop(mod_name, None)


def test_config_example_and_hook_rule_parse() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    conf = tomllib.loads((repo_root / "examples/helper.toml").read_text("utf-8"))
    assert set(conf["helper"]) >= {"light", "heavy"}
    for helper in conf["helper"].values():
        assert helper["workspace"] in ("transcript", "empty")
        assert isinstance(helper["launch"], dict)
        assert isinstance(helper["launches"], list) and helper["launches"]
        assert isinstance(helper["when"], list) and helper["when"]
    assert isinstance(conf["mcp"]["tracker"]["command"], list)
    row = conf["plugin"]["tracker"]
    assert row["helper"] in conf["helper"]
    assert row["entry"] == "my_tracker.helper_plugin"
    assert "launches" not in row and "when" not in row

    light = conf["helper"]["light"]
    assert light["read_files"] is False
    assert _config.allow_read_files(light) is False
    assert _config.allow_read_files(conf["helper"]["heavy"]) is True
    ev_stop = {"event": "Stop", "launch": "t3-thread"}
    ev_tool = {"event": "PostTool", "launch": "t3-thread"}
    assert _cli.due(light, ev_stop, {}, 0) is True
    assert _cli.due(light, ev_tool, {}, 100) is False
    assert (
        _cli.due(light, ev_tool, {"ran_at": 0.0, "cursor": {"byte_offset": 0}}, 500_000)
        is True
    )

    hook_rule = json.loads(
        (repo_root / "src/agentkit/assets/helper/hooks/agentkit-helper.json").read_text(
            "utf-8"
        )
    )
    assert hook_rule == {
        "events": ["PromptSubmit", "PostTool", "Stop"],
        "command": ["agentkit", "helper", "hook"],
        "automated": False,
        "timeoutSeconds": 5,
    }
