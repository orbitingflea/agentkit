"""Hook intake, detached worker runtime, batch dispatch, and non-blocking sweep."""

import json
import logging
import os
import subprocess
import sys
import time
import tomllib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from agentkit.helper import Config, HookEvent, Mark, _slots
from agentkit.helper._batch import admit
from agentkit.helper._config import forward_env_names, max_concurrency, valid_env_name
from agentkit.helper._fs import home, is_int, open_regular
from agentkit.helper._root import Root
from agentkit.helper._stateful import run_stateful
from agentkit.helper._stateless import run_stateless

_UNIT = ["--user", "--no-block", "--collect", "--quiet", "--working-directory=/"]
_XDG = ("XDG_RUNTIME_DIR", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME")
_ENV = (
    "HOME",
    "PATH",
    "LANG",
    "PYTHONPATH",
    "AGENTKIT_LAUNCH_HOOK",
    "AGENT_LAUNCH_HOOK",
    *_XDG,
)


def _mark_byte_offset(mark: Mark) -> int | None:
    cur = mark.get("cursor")
    if isinstance(cur, dict):
        if cur.get("kind") == "t3":
            return None
        if is_int(offset := cur.get("byte_offset")):
            return offset
    return 0


def due(helper_cfg: Config, ev: HookEvent, mark: Mark, size: int) -> bool:
    if ev.get("launch") not in helper_cfg.get("launches", ()):
        return False
    elapsed = time.time() - mark.get("ran_at", 0.0)
    offset = _mark_byte_offset(mark)
    ev_name = ev.get("event")
    for rule in helper_cfg.get("when", ()):
        if ev_name not in rule.get("events", ()):
            continue
        min_growth = rule.get("growth_bytes", 0)
        if elapsed >= rule.get("every_s", 0) and (
            min_growth <= 0 or (offset is not None and size - offset >= min_growth)
        ):
            return True
    return False


def spawn(root: Path, *, extra_env: Iterable[str] = ()) -> None:
    cmd = [sys.executable, "-P", "-m", "agentkit", "helper", "run", str(root)]
    keys = dict.fromkeys((*_ENV, *(k for k in extra_env if valid_env_name(k))))
    env = {k: os.environ[k] for k in keys if k in os.environ}
    args = [cmd[0], *(a.replace("$", "$$") for a in cmd[1:])]
    unit = ["systemd-run", *_UNIT, *(f"--setenv={k}" for k in env), "--", *args]
    io: Any = {"env": env, "stdin": (n := subprocess.DEVNULL), "stdout": n, "stderr": n}
    try:
        subprocess.run(unit, check=True, timeout=5, **io)
    except (OSError, subprocess.SubprocessError):
        try:
            fd, _ = open_regular(
                root / "worker.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND
            )
        except OSError:
            logging.getLogger(__name__).warning(
                "cannot open regular worker.log for %s", root
            )
            return
        try:
            io |= {"cwd": "/", "stdout": fd, "stderr": fd}
            subprocess.Popen(cmd, start_new_session=True, **io)
        finally:
            os.close(fd)


def hook(ev: HookEvent, conf: Config) -> None:
    sid = ev.get("session_id")
    if ev.get("automated") is True or ev.get("launch") == "subagent" or not sid:
        return
    p = ev.get("transcript_path") or ""
    sz = os.path.getsize(p) if os.path.isfile(p) else 0
    base = home("XDG_STATE_HOME", ".local/state") / sid.encode().hex()
    bound = {r.get("helper") for r in conf.get("plugin", {}).values()}
    extra = forward_env_names(conf)
    to_spawn: list[Path] = []
    for h_name, h_cfg in conf.get("helper", {}).items():
        if h_name not in bound:
            continue
        r = Root(base / h_name)
        state = r.load()
        if due(h_cfg, ev, state["mark"], sz):
            r.enqueue(ev)
        if "work_tokens" in h_cfg:
            continue
        if r.queued() and time.time() >= state["retry_at"]:
            with r.lock() as got:
                pass
            if got:
                to_spawn.append(r.path)
    for root_path in to_spawn:
        if extra:
            spawn(root_path, extra_env=extra)
        else:
            spawn(root_path)


def batch(root: Path, conf: Config, *, slot_poll_interval: float = 0.25) -> bool:
    log = logging.getLogger(__name__)
    r = Root(root)
    if r.scan(log) is None:
        return False

    state_root = r.state_root
    turns: list[dict[str, Any]] = []
    lease = _slots.acquire_slot_blocking(
        state_root / "slots",
        max_concurrency(conf),
        poll_interval=slot_poll_interval,
    )
    try:
        admitted = admit(r, conf, lease, turns, log)
        if isinstance(admitted, bool):
            return admitted
        if admitted.helper.get("stateless") is True:
            return run_stateless(admitted)
        return run_stateful(admitted)
    finally:
        lease.release()
        for rec in turns:
            _slots.append_concurrency_log(state_root, rec)


def run(root: Path, conf: Config) -> None:
    r = Root(root)
    before = {f.name for f in r.queued()}
    while before:
        with r.lock() as got:
            if not got:
                return
            while batch(root, conf):
                pass
        after = {f.name for f in r.queued()}
        if after and after <= before:
            break
        before = after


def _subdirs(parent: Path | str) -> list[str]:
    try:
        with os.scandir(parent) as entries:
            return sorted(e.path for e in entries if e.is_dir(follow_symlinks=False))
    except FileNotFoundError:
        return []


def sweep(
    state_root: Path | None = None,
    *,
    extra_env: Iterable[str] = (),
) -> list[Path]:
    log = logging.getLogger(__name__)
    base = home("XDG_STATE_HOME", ".local/state") if state_root is None else state_root
    now = time.time()
    extra = tuple(dict.fromkeys(k for k in extra_env if valid_env_name(k)))
    spawned: list[Path] = []
    for session in _subdirs(base):
        if os.path.basename(session) in ("archive", "slots", "empty"):
            continue
        try:
            paths = _subdirs(session)
        except OSError:
            log.exception("cannot inspect session %s", session)
            continue
        for path in paths:
            root = Path(path)
            r = Root(root)
            if not r.sweep(now):
                continue
            try:
                if r.load()["retry_at"] > now:
                    continue
                with r.lock() as got:
                    pass
                if got:
                    if extra:
                        spawn(root, extra_env=extra)
                    else:
                        spawn(root)
                    spawned.append(root)
            except Exception:
                log.exception("sweep spawn failed for %s", root)
    return spawned


def entrypoint(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args in (["--help"], ["-h"]):
        print("usage: agentkit helper {hook,sweep,run ROOT}")
        return 0
    os.umask(0o077)
    file = home("XDG_CONFIG_HOME", ".config") / "config.toml"
    conf = tomllib.loads(file.read_text("utf-8")) if file.exists() else {}
    from agentkit.modules import enabled, helper_config

    active = enabled(Path.home())
    if "helper" not in active:
        return 0
    conf = helper_config(conf, active)
    if args == ["hook"] and os.environ.get("AGENTKIT_AUTOMATED") != "1":
        hook(json.load(sys.stdin), conf)
        return 0
    if args == ["hook"]:
        return 0
    if args == ["sweep"]:
        sweep(extra_env=forward_env_names(conf))
        return 0
    if len(args) == 2 and args[0] == "run":
        run(Path(args[1]), conf)
        return 0
    return 1


if __name__ == "__main__":
    from agentkit.cli import main

    raise SystemExit(main(["helper", *sys.argv[1:]]))
