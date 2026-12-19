"""Behavior tests for deliver() target addressing, wake isolation, diagnostics, and state commits."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agentkit.helper import Plugin, Post, State, _agent, _batch, _cli, _config, _deliver
from agentkit.helper._root import Root


def _make_script(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return path


def _event(**overrides: Any) -> dict[str, Any]:
    return {
        "event": "Stop",
        "agent": "claude",
        "launch": "interactive-cli",
        "session_id": "sess-1",
        "cwd": "/work",
        **overrides,
    }


def _register_plugin(monkeypatch: pytest.MonkeyPatch, name: str, plugin: Plugin) -> str:
    mod: Any = types.ModuleType(name)
    mod.PLUGIN = plugin
    monkeypatch.setitem(sys.modules, name, mod)
    return name


def _fake_open(
    *args: Any,
    **_kw: Any,
) -> SimpleNamespace:
    return SimpleNamespace(
        session_id="native-1",
        turn=lambda prompt: SimpleNamespace(
            record=SimpleNamespace(
                status="ok",
                reply="ok",
                usage=SimpleNamespace(context_tokens=10, cache_read_tokens=0),
            )
        ),
    )


def _recorder_inbox(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    log = tmp_path / "inbox.jsonl"
    script = _make_script(
        tmp_path / "inbox.py",
        "import json, sys\n"
        "rec = {'argv': sys.argv[1:], 'body': sys.stdin.read()}\n"
        f"open({str(log)!r}, 'a', encoding='utf-8').write(json.dumps(rec) + '\\n')\n",
    )
    return log, {"inbox_cmd": [str(script)]}


def _read_calls(log: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in log.read_text("utf-8").splitlines()]


def test_deliver_uses_opaque_inbox_target_and_guards_leading_dash(
    tmp_path: Path,
) -> None:
    log, conf = _recorder_inbox(tmp_path)
    state: State = {
        "talk": None,
        "mark": {},
        "posted": {},
        "delivered": [],
        "crashes": {},
        "first_fail": {},
        "retry_at": 0.0,
    }

    _batch.deliver_post(
        Post("opaque", "k1"),
        "p:k1",
        _event(session_id="sess-1", inbox_target="  agentkit:opaque:v1:abc  "),
        state,
        conf,
    )
    for idx, bad_target in enumerate(("", "   ", None, 123)):
        _batch.deliver_post(
            Post(f"fallback-{idx}", f"fb-{idx}"),
            f"p:fb-{idx}",
            _event(session_id="sess-1", inbox_target=bad_target),
            state,
            conf,
        )
    _batch.deliver_post(
        Post("no-field", "nf"),
        "p:nf",
        _event(session_id="sess-1"),
        state,
        conf,
    )
    _batch.deliver_post(
        Post("dash-sid", "ds", wake_after_s=30.0),
        "p:ds",
        _event(session_id="-leading-dash"),
        state,
        conf,
    )
    _batch.deliver_post(
        Post("dash-target", "dt"),
        "p:dt",
        _event(session_id="sess-1", inbox_target="-dash-target"),
        state,
        conf,
    )

    assert _read_calls(log) == [
        {"argv": ["agentkit:opaque:v1:abc", "-"], "body": "opaque"},
        {"argv": ["sess-1", "-"], "body": "fallback-0"},
        {"argv": ["sess-1", "-"], "body": "fallback-1"},
        {"argv": ["sess-1", "-"], "body": "fallback-2"},
        {"argv": ["sess-1", "-"], "body": "fallback-3"},
        {"argv": ["sess-1", "-"], "body": "no-field"},
        {
            "argv": ["--wake-after-seconds", "30.0", "--", "-leading-dash", "-"],
            "body": "dash-sid",
        },
        {"argv": ["--", "-dash-target", "-"], "body": "dash-target"},
    ]


@pytest.mark.parametrize(
    "bad_wake",
    [
        True,
        False,
        "120",
        pytest.param(object(), id="object"),
        pytest.param(10**1000, id="int_10e1000"),
        pytest.param(10**5000, id="int_10e5000"),
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.1,
        -5,
        604800.1,
        604801,
    ],
)
def test_deliver_isolates_invalid_wake_after_s_with_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    bad_wake: Any,
) -> None:
    log, conf = _recorder_inbox(tmp_path)
    state: State = {
        "talk": None,
        "mark": {},
        "posted": {},
        "delivered": [],
        "crashes": {},
        "first_fail": {},
        "retry_at": 0.0,
    }

    with caplog.at_level(logging.WARNING, logger=_deliver.__name__):
        _batch.deliver_post(
            Post("still-sent", "k", wake_after_s=bad_wake),
            "p:k",
            _event(session_id="s-wake"),
            state,
            conf,
        )

    assert _read_calls(log) == [{"argv": ["s-wake", "-"], "body": "still-sent"}]
    assert "p:k" in state["posted"]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "p:k" in warnings[0].getMessage()


def test_deliver_accepts_valid_wake_after_s_boundaries(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    log, conf = _recorder_inbox(tmp_path)
    state: State = {
        "talk": None,
        "mark": {},
        "posted": {},
        "delivered": [],
        "crashes": {},
        "first_fail": {},
        "retry_at": 0.0,
    }

    with caplog.at_level(logging.WARNING, logger=_deliver.__name__):
        for idx, val in enumerate((0, 0.0, -0.0, 60, 604800, 604800.0)):
            _batch.deliver_post(
                Post(f"m-{idx}", f"k-{idx}", wake_after_s=val),
                f"p:k-{idx}",
                _event(session_id="s-ok"),
                state,
                conf,
            )

    assert [c["argv"] for c in _read_calls(log)] == [
        ["--wake-after-seconds", "0", "s-ok", "-"],
        ["--wake-after-seconds", "0.0", "s-ok", "-"],
        ["--wake-after-seconds", "0.0", "s-ok", "-"],
        ["--wake-after-seconds", "60", "s-ok", "-"],
        ["--wake-after-seconds", "604800", "s-ok", "-"],
        ["--wake-after-seconds", "604800.0", "s-ok", "-"],
    ]
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_batch_delivers_invalid_wake_and_subsequent_posts_without_failing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    log = tmp_path / "batch_inbox.jsonl"
    inbox_script = _make_script(
        tmp_path / "strict_inbox.py",
        "import json, sys\n"
        "if '--wake-after-seconds' in sys.argv:\n"
        "    val = float(sys.argv[sys.argv.index('--wake-after-seconds') + 1])\n"
        "    if val < 0 or val > 604800:\n"
        "        sys.exit(2)\n"
        "rec = {'argv': sys.argv[1:], 'body': sys.stdin.read()}\n"
        f"open({str(log)!r}, 'a', encoding='utf-8').write(json.dumps(rec) + '\\n')\n",
    )
    bad_wake: Any = 10**1000
    mod = _register_plugin(
        monkeypatch,
        "fake_bad_wake_batch",
        Plugin(
            lambda ctx: "pre",
            lambda ctx: "go",
            lambda ctx, rec: (
                Post("first", "k1", wake_after_s=bad_wake),
                Post("second", "k2", wake_after_s=120.0),
            ),
        ),
    )
    conf: dict[str, Any] = {
        "inbox_cmd": [str(inbox_script)],
        "helper": {
            "light": {
                "workspace": "empty",
                "launch": {"model": "m"},
                "launches": ["interactive-cli"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod, "helper": "light"}},
    }
    monkeypatch.setattr(_agent, "open_session", _fake_open)
    root = tmp_path / "state" / "agentkit-helper" / "73" / "light"
    (root / "queue").mkdir(parents=True)
    (root / "queue" / "1.1.aaaaaaaa.json").write_text(
        json.dumps(_event(session_id="s-batch")), encoding="utf-8"
    )

    with caplog.at_level(logging.WARNING, logger=_deliver.__name__):
        _cli.run(root, conf)

    assert _read_calls(log) == [
        {"argv": ["s-batch", "-"], "body": "first"},
        {"argv": ["--wake-after-seconds", "120.0", "s-batch", "-"], "body": "second"},
    ]
    assert list((root / "queue").glob("*.json")) == []
    assert list((root / "queue").glob("*.dead")) == []
    st = json.loads((root / "state.json").read_text("utf-8"))
    assert st["first_fail"] == {}
    assert "p:k1" in st["posted"] and "p:k2" in st["posted"]


def test_deliver_logs_clipped_non_utf8_stderr_and_stdout_on_error(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    bad_script = _make_script(
        tmp_path / "fail_non_utf8.py",
        "import sys\n"
        "sys.stdout.buffer.write(b'  out-prefix ' + b'\\x80\\x81' + b'a' * 700 + b'  ')\n"
        "sys.stderr.buffer.write(b'  err-prefix ' + b'\\xff\\xfe' + b'b' * 700 + b'  ')\n"
        "sys.exit(2)\n",
    )
    conf = {"inbox_cmd": [str(bad_script)]}

    with (
        caplog.at_level(logging.ERROR, logger=_deliver.__name__),
        pytest.raises(subprocess.CalledProcessError) as exc_info,
    ):
        _deliver.send(Post("msg", "k-err"), "sess-1", conf, key="p:k-err")

    assert exc_info.value.returncode == 2
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    msg = errors[0]
    assert "p:k-err" in msg
    assert "2" in msg
    assert "err-prefix \ufffd\ufffd" in msg
    assert "out-prefix \ufffd\ufffd" in msg
    assert "b" * 501 not in msg
    assert "a" * 501 not in msg


def test_deliver_logs_clipped_bytes_and_none_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def raise_bytes_timeout(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(
            cmd=args[0],
            timeout=15,
            output=b"out-to\x80" + b"x" * 600,
            stderr=b"err-to\xff" + b"y" * 600,
        )

    monkeypatch.setattr(subprocess, "run", raise_bytes_timeout)
    with (
        caplog.at_level(logging.ERROR, logger=_deliver.__name__),
        pytest.raises(subprocess.TimeoutExpired),
    ):
        _deliver.send(Post("msg", "k-to"), "sess-1", {"inbox_cmd": ["x"]}, key="p:k-to")

    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    msg = errors[0]
    assert "p:k-to" in msg and "15" in msg
    assert "err-to\ufffd" in msg and "out-to\ufffd" in msg
    assert "y" * 501 not in msg and "x" * 501 not in msg

    caplog.clear()

    def raise_none_timeout(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=15)

    monkeypatch.setattr(subprocess, "run", raise_none_timeout)
    with (
        caplog.at_level(logging.ERROR, logger=_deliver.__name__),
        pytest.raises(subprocess.TimeoutExpired),
    ):
        _deliver.send(
            Post("msg", "k-to2"), "sess-1", {"inbox_cmd": ["x"]}, key="p:k-to2"
        )

    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and "p:k-to2" in errors[0]


def test_deliver_commits_state_before_on_delivered_and_prevents_retry_duplicate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log, conf = _recorder_inbox(tmp_path)
    root = tmp_path / "direct_root"
    root.mkdir()
    state: State = {
        "talk": None,
        "mark": {},
        "posted": {},
        "delivered": [],
        "crashes": {},
        "first_fail": {},
        "retry_at": 0.0,
    }
    observed_on_disk: list[dict[str, Any]] = []

    def fail_cb() -> None:
        observed_on_disk.append(json.loads((root / "state.json").read_text("utf-8")))
        raise RuntimeError("callback exploded")

    with pytest.raises(RuntimeError, match="callback exploded"):
        _batch.deliver_post(
            Post("once-direct", "kd", cooldown_s=0.0, on_delivered=fail_cb),
            "p:kd",
            _event(session_id="s-cb"),
            state,
            conf,
            root=Root(root),
        )

    assert _read_calls(log) == [{"argv": ["s-cb", "-"], "body": "once-direct"}]
    assert len(observed_on_disk) == 1
    assert "p:kd" in observed_on_disk[0]["posted"]
    assert "p:kd" in observed_on_disk[0]["delivered"]

    clock = [1_000_000.0]
    monkeypatch.setattr(_cli.time, "time", lambda: clock[0])
    batch_dir = tmp_path / "batch"
    batch_dir.mkdir()
    batch_log, base_conf = _recorder_inbox(batch_dir)
    cb_calls = 0

    def flaky_cb() -> None:
        nonlocal cb_calls
        cb_calls += 1
        if cb_calls == 1:
            raise RuntimeError("first callback failed")

    mod = _register_plugin(
        monkeypatch,
        "fake_cb_fail",
        Plugin(
            lambda ctx: "pre",
            lambda ctx: "go",
            lambda ctx, rec: (
                Post("once-batch", "k1", cooldown_s=0.0, on_delivered=flaky_cb),
            ),
        ),
    )
    batch_conf: dict[str, Any] = {
        **base_conf,
        "helper": {
            "light": {
                "workspace": "empty",
                "launch": {"model": "m"},
                "launches": ["interactive-cli"],
                "when": [{"events": ["Stop"]}],
            }
        },
        "plugin": {"p": {"entry": mod, "helper": "light"}},
    }
    monkeypatch.setattr(_agent, "open_session", _fake_open)
    b_root = tmp_path / "state" / "agentkit-helper" / "74" / "light"
    (b_root / "queue").mkdir(parents=True)
    (b_root / "queue" / "1.1.aaaaaaaa.json").write_text(
        json.dumps(_event(session_id="s-batch-cb")), encoding="utf-8"
    )

    _cli.run(b_root, batch_conf)
    assert _read_calls(batch_log) == [
        {"argv": ["s-batch-cb", "-"], "body": "once-batch"}
    ]
    st1 = json.loads((b_root / "state.json").read_text("utf-8"))
    assert "p:k1" in st1["posted"]
    assert "p:k1" in st1["delivered"]
    assert len(list((b_root / "queue").glob("*.json"))) == 1

    clock[0] += _config.RETRY_S + 1
    _cli.run(b_root, batch_conf)
    assert _read_calls(batch_log) == [
        {"argv": ["s-batch-cb", "-"], "body": "once-batch"}
    ]
    assert cb_calls == 1
    assert list((b_root / "queue").glob("*.json")) == []


def test_default_inbox_cmd_prefers_native_binary_with_legacy_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert _deliver._default_inbox_cmd() == _deliver.INBOX

    native = tmp_path / ".agentkit" / "hooks-runner" / "agentkit-hooks-runner"
    native.parent.mkdir(parents=True)
    native.write_text("#!/bin/sh\n", encoding="utf-8")
    native.chmod(0o644)
    assert _deliver._default_inbox_cmd() == _deliver.INBOX

    native.chmod(0o755)
    assert _deliver._default_inbox_cmd() == [str(native), "inbox", "post"]
