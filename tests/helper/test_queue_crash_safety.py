"""Subprocess crash-safety, concurrent hook, and dead-letter invariant tests."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from collections import Counter
from pathlib import Path
from typing import Any

from agentkit.helper import _config, _root

REPO_ROOT = Path(__file__).resolve().parents[2]
KILL_SITE = REPO_ROOT / "tests" / "helper" / "kill_sweep_site"


def _make_script(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return path


def _event(**overrides: Any) -> dict[str, Any]:
    return {
        "event": "Stop",
        "agent": "claude",
        "launch": "t3-thread",
        "session_id": "sess-inv",
        "cwd": "/work",
        **overrides,
    }


def _write_fake_agentkit(pkg_dir: Path, reply: str = "OK") -> None:
    package = pkg_dir / "agentkit"
    package.mkdir()
    (package / "__init__.py").write_text(
        (REPO_ROOT / "src/agentkit/__init__.py").read_text(encoding="utf-8")
        + "\nfrom pkgutil import extend_path\n__path__ = extend_path(__path__, __name__)\n",
        encoding="utf-8",
    )
    (package / "agent.py").write_text(
        textwrap.dedent(f"""\
            from pathlib import Path
            from types import SimpleNamespace

            class SessionViewError(Exception): pass
            def prepare_hook_batch(events): return None, events, False
            def settle_round(plugins, finished, **_):
                saves = set(plugins) <= set(finished)
                return SimpleNamespace(saves=saves, clears_queue=saves, skipped=[], tries=1)

            class HostWorkspace:
                def __init__(self, cwd, writable):
                    self.cwd = Path(cwd)
                    self.writable = writable

            class McpServer:
                def __init__(self, command, env):
                    self.command = command
                    self.env = env

            class AllowlistTools:
                def __init__(self, servers, tools, readonly):
                    self.servers = servers
                    self.tools = tools
                    self.readonly = readonly

            class LaunchConfig:
                def __init__(self, **kw):
                    self.kw = kw

            class Session:
                def __init__(
                    self,
                    lc,
                    w,
                    allow,
                    resume_id=None,
                    source="",
                    store_prompt=True,
                    prior_context_tokens=0,
                    lane=None,
                ):
                    self.session_id = resume_id
                    self.store_prompt = store_prompt
                    self.prior_context_tokens = prior_context_tokens
                    self.lane = lane

                def turn(self, prompt):
                    self.session_id = "fake-sid-1"
                    usage = SimpleNamespace(context_tokens=100, cache_read_tokens=0)
                    rec = SimpleNamespace(status="ok", reply={reply!r}, usage=usage)
                    return SimpleNamespace(record=rec)
            """),
        encoding="utf-8",
    )


def _subproc_env(
    tmp_path: Path, extra_pythonpath: list[Path], extra: dict[str, str] | None = None
) -> dict[str, str]:
    py_paths = [str(p) for p in extra_pythonpath] + [str(REPO_ROOT / "src")]
    env = {
        "HOME": str(tmp_path),
        "PATH": os.environ.get("PATH", ""),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "PYTHONPATH": os.pathsep.join(py_paths),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if extra:
        env.update(extra)
    return env


def test_a1_kill_sweep_worker_crash_safety(tmp_path: Path) -> None:
    """Kill worker at every file/subprocess op (KILL_AT=1,2,...) and verify recovery."""
    pkg_dir = tmp_path / "pkgs"
    pkg_dir.mkdir()
    _write_fake_agentkit(pkg_dir, reply="NOTIFY")

    def setup_case(case_dir: Path) -> tuple[Path, Path, Path, dict[str, str]]:
        cfg_dir = case_dir / "config" / "agentkit-helper"
        cfg_dir.mkdir(parents=True)
        seen_log = case_dir / "seen_events.log"
        inbox_log = case_dir / "inbox.log"
        inbox_script = _make_script(
            case_dir / "fake_inbox.py",
            f"import sys\n"
            f"with open({str(inbox_log)!r}, 'a', encoding='utf-8') as f:\n"
            f"    f.write(sys.stdin.read() + '\\n')\n"
            f"print('/guard/ks')\n",
        )
        plugin_mod = f"ks_plugin_{case_dir.name}"
        (pkg_dir / f"{plugin_mod}.py").write_text(
            textwrap.dedent(f"""\
                import json
                from typing import NamedTuple

                class _Post(NamedTuple):
                    text: str
                    key: str = ""
                    cooldown_s: float = 0.0
                    wake_after_s: float | None = None

                class _Plugin(NamedTuple):
                    preamble: object
                    prompt: object
                    handle: object
                    mcp_tools: tuple = ()

                def _prompt(ctx):
                    ids = [ev["event_id"] for ev in ctx.events]
                    with open({str(seen_log)!r}, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(ids) + "\\n")
                    return "check"

                def _handle(ctx, rec):
                    return (_Post("ping", "k1", 3600.0),)

                PLUGIN = _Plugin(lambda ctx: "pre", _prompt, _handle)
                """),
            encoding="utf-8",
        )
        (cfg_dir / "config.toml").write_text(
            f"inbox_cmd = [{json.dumps(str(inbox_script))}]\n"
            '[helper.light]\nworkspace = "empty"\nlaunch = { model = "m" }\n'
            'launches = ["t3-thread"]\nwhen = [{ events = ["Stop"] }]\n'
            f'[plugin.p]\nentry = "{plugin_mod}"\nhelper = "light"\n',
            encoding="utf-8",
        )
        root = case_dir / "state" / "agentkit-helper" / "73657373" / "light"
        q = root / "queue"
        q.mkdir(parents=True)
        for i in range(2):
            (q / f"1000{i}.1.abcdef0{i}.json").write_text(
                json.dumps(_event(event_id=f"e-{i}")), encoding="utf-8"
            )
        base_env = _subproc_env(case_dir, [pkg_dir])
        return root, seen_log, inbox_log, base_env

    # Zero-kill baseline: exact once delivery and exact once post.
    base_dir = tmp_path / "base"
    root, seen_log, inbox_log, base_env = setup_case(base_dir)
    res = subprocess.run(
        [sys.executable, "-B", "-m", "agentkit.helper._cli", "run", str(root)],
        env=base_env,
        check=False,
    )
    assert res.returncode == 0
    seen_counts = Counter(
        eid
        for line in seen_log.read_text("utf-8").splitlines()
        for eid in json.loads(line)
    )
    assert seen_counts == {"e-0": 1, "e-1": 1}
    assert inbox_log.read_text("utf-8").splitlines() == ["ping"]
    assert list((root / "queue").glob("*.json")) == []
    assert list((root / "queue").glob("*.dead")) == []

    # Sweep KILL_AT = 1, 2, 3, ... until a run completes cleanly without SIGKILL.
    kills = 0
    for kill_at in range(1, 60):
        case_dir = tmp_path / f"kill_{kill_at}"
        root, seen_log, inbox_log, base_env = setup_case(case_dir)
        kill_env = _subproc_env(
            case_dir,
            [KILL_SITE, pkg_dir],
            {
                "AGENTKIT_HELPER_KILL_AT": str(kill_at),
                "AGENTKIT_HELPER_KILL_SCOPE": str(root),
            },
        )
        killed = subprocess.run(
            [sys.executable, "-B", "-m", "agentkit.helper._cli", "run", str(root)],
            env=kill_env,
            check=False,
        )
        if killed.returncode == 0:
            break
        assert (
            killed.returncode == -signal.SIGKILL
        ), f"KILL_AT={kill_at} exited with {killed.returncode}"
        kills += 1

        # Recover with a normal worker (no KILL_AT).
        recov = subprocess.run(
            [sys.executable, "-B", "-m", "agentkit.helper._cli", "run", str(root)],
            env=base_env,
            check=False,
        )
        assert recov.returncode == 0
        counts = Counter(
            eid
            for line in seen_log.read_text("utf-8").splitlines()
            for eid in json.loads(line)
        )
        for eid in ("e-0", "e-1"):
            assert 1 <= counts[eid] <= 2, f"KILL_AT={kill_at} counts={counts}"
        posts = inbox_log.read_text("utf-8").splitlines() if inbox_log.exists() else []
        assert 1 <= len(posts) <= 2, f"KILL_AT={kill_at} posts={posts}"
        assert list((root / "queue").glob("*.json")) == []
        assert list((root / "queue").glob("*.dead")) == []
    else:
        raise AssertionError("kill sweep did not terminate within 60 steps")

    assert kills >= 6, f"expected at least 6 kill points, got {kills}"


def test_a2_concurrent_50_hooks_and_thread_collision_safety(
    tree: Any, clock: Any, spawner: Any
) -> None:
    """50 concurrent hook processes + concurrent in-process threads never drop or collide."""
    pkg_dir = tree.tmp / "pkgs"
    pkg_dir.mkdir()
    _write_fake_agentkit(pkg_dir)
    delivered_log = tree.tmp / "delivered.log"
    (pkg_dir / "conc_plugin.py").write_text(
        textwrap.dedent(f"""\
            import json
            from typing import NamedTuple

            class _Plugin(NamedTuple):
                preamble: object
                prompt: object
                handle: object
                mcp_tools: tuple = ()

            def _prompt(ctx):
                ids = [ev["event_id"] for ev in ctx.events]
                with open({str(delivered_log)!r}, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(ids) + "\\n")
                return "go"

            PLUGIN = _Plugin(lambda ctx: "pre", _prompt, lambda ctx, rec: ())
            """),
        encoding="utf-8",
    )
    tree.write_config(
        '[helper.light]\nworkspace = "empty"\nlaunch = { model = "m" }\n'
        'launches = ["t3-thread"]\nwhen = [{ events = ["Stop"] }]\n'
        '[plugin.p]\nentry = "conc_plugin"\nhelper = "light"\n'
    )
    built = REPO_ROOT / "hooks-rs/target/release/agentkit-helper-hook"
    hook_bin = built if built.is_file() else shutil.which("agentkit-helper-hook")
    assert hook_bin is not None
    body = "import sys\nfrom agentkit.cli import main\nsys.exit(main(sys.argv[1:]))\n"
    worker = _make_script(tree.tmp / "agentkit", body)
    extra = {"PATH": "/nonexistent", "AGENTKIT_HELPER_BIN": str(worker)}
    env = _subproc_env(tree.tmp, [pkg_dir], extra)
    expected_ids = [f"ev-{i}" for i in range(50)]

    def _run_hook(eid: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [hook_bin],
            input=json.dumps(_event(session_id="s-conc", event_id=eid)),
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
            check=False,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=50) as pool:
        for res in pool.map(_run_hook, expected_ids):
            assert res.returncode == 0 and res.stdout == "" and res.stderr == ""

    root = tree.root_for("s-conc", "light")
    # Wait for detached workers to finish, then run a final drain to guarantee quiescence.
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        res = subprocess.run(
            [sys.executable, "-B", "-m", "agentkit.helper._cli", "run", str(root)],
            env=env,
            check=False,
        )
        assert res.returncode == 0
        if not tree.queue_files(root):
            break
        time.sleep(0.05)

    assert tree.queue_files(root) == []
    delivered = [
        eid
        for line in delivered_log.read_text("utf-8").splitlines()
        for eid in json.loads(line)
    ]
    assert Counter(delivered) == Counter(expected_ids)

    # Also verify I0.3: concurrent threads in one process produce unique <ns>.<pid>.<rand8>.json names.
    enqueue = _root.Root(tree.root_for("s-thr", "light")).enqueue
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [
            pool.submit(enqueue, _event(session_id="s-thr", event_id=f"t-{i}"))
            for i in range(32)
        ]
        for f in futs:
            f.result()
    names = tree.queue_files(tree.root_for("s-thr", "light"))
    assert len(names) == 32
    pattern = re.compile(r"^\d+\.\d+\.[0-9a-f]{8}\.json$")
    assert all(pattern.match(n) for n in names)


def test_a5_crash_loop_dead_letters_after_max_tries(tmp_path: Path) -> None:
    """A crashing plugin dead-letters its batch after MAX_TRIES=3 starts, then recovers."""
    pkg_dir = tmp_path / "pkgs"
    pkg_dir.mkdir()
    _write_fake_agentkit(pkg_dir)
    ok_log = tmp_path / "ok.log"
    (pkg_dir / "crash_plugin.py").write_text(
        textwrap.dedent(f"""\
            import os
            from typing import NamedTuple

            class _Plugin(NamedTuple):
                preamble: object
                prompt: object
                handle: object
                mcp_tools: tuple = ()

            def _prompt(ctx):
                if any(ev.get("poison") for ev in ctx.events):
                    os._exit(137)
                with open({str(ok_log)!r}, "a", encoding="utf-8") as fh:
                    fh.write(",".join(ev["id"] for ev in ctx.events) + "\\n")
                return "go"

            PLUGIN = _Plugin(lambda ctx: "pre", _prompt, lambda ctx, rec: ())
            """),
        encoding="utf-8",
    )
    cfg_dir = tmp_path / "config" / "agentkit-helper"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.toml").write_text(
        '[helper.light]\nworkspace = "empty"\nlaunch = { model = "m" }\n'
        'launches = ["t3-thread"]\nwhen = [{ events = ["Stop"] }]\n'
        '[plugin.p]\nentry = "crash_plugin"\nhelper = "light"\n',
        encoding="utf-8",
    )
    root = tmp_path / "state" / "agentkit-helper" / "7335" / "light"
    q = root / "queue"
    q.mkdir(parents=True)
    (q / "1.1.aaaaaaaa.json").write_text(
        json.dumps(_event(id="bad", poison=True)), encoding="utf-8"
    )
    env = _subproc_env(tmp_path, [pkg_dir])

    for attempt in range(1, _config.MAX_TRIES + 1):
        res = subprocess.run(
            [sys.executable, "-B", "-m", "agentkit.helper._cli", "run", str(root)],
            env=env,
            check=False,
        )
        assert res.returncode == 137
        st = json.loads((root / "state.json").read_text("utf-8"))
        assert st["crashes"]["1.1.aaaaaaaa.json"] == attempt

    # 4th start dead-letters the poison file and exits cleanly.
    res4 = subprocess.run(
        [sys.executable, "-B", "-m", "agentkit.helper._cli", "run", str(root)],
        env=env,
        check=False,
    )
    assert res4.returncode == 0
    assert list(q.glob("*.json")) == []
    assert [p.name for p in q.glob("*.dead")] == ["1.1.aaaaaaaa.dead"]

    # Later valid event is delivered normally.
    (q / "2.1.bbbbbbbb.json").write_text(
        json.dumps(_event(id="good", poison=False)), encoding="utf-8"
    )
    res5 = subprocess.run(
        [sys.executable, "-B", "-m", "agentkit.helper._cli", "run", str(root)],
        env=env,
        check=False,
    )
    assert res5.returncode == 0
    assert ok_log.read_text("utf-8").splitlines() == ["good"]
