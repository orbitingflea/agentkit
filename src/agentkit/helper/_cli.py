"""Detached worker runtime, batch dispatch, and non-blocking sweep."""

import logging
import os
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from agentkit.helper import Config
from agentkit.helper._active import RESERVED, ActiveSessions, helper_folders, subdirs
from agentkit.helper._config import (
    FULL_SWEEP_S,
    forward_env_names,
    max_concurrency,
)
from agentkit.helper._fs import home, open_regular
from agentkit.helper._root import Root, retire_session, sweep_path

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


def spawn(root: Path, *, extra_env: Iterable[str] = ()) -> None:
    cmd = [sys.executable, "-P", "-m", "agentkit", "helper", "run", str(root)]
    keys = dict.fromkeys((*_ENV, *extra_env))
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


def batch(root: Path, conf: Config, *, slot_poll_interval: float = 0.25) -> bool:
    from agentkit.helper import _slots
    from agentkit.helper._batch import admit
    from agentkit.helper._stateful import run_stateful
    from agentkit.helper._stateless import run_stateless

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


def sweep(
    state_root: Path | None = None,
    *,
    extra_env: Iterable[str] = (),
) -> list[Path]:
    log = logging.getLogger(__name__)
    base = home("XDG_STATE_HOME", ".local/state") if state_root is None else state_root
    now = time.time()
    extra = tuple(extra_env)
    spawned: list[Path] = []
    index = ActiveSessions(base)
    sessions = index.sessions(now, FULL_SWEEP_S)
    full = indexed = sessions is None
    if sessions is None:
        sessions = subdirs(base, RESERVED)
    for session in sessions:
        try:
            paths = helper_folders(session)
        except OSError:
            log.exception("cannot inspect session %s", session)
            indexed = False
            continue
        session_active = False
        for path in paths:
            queued, active = sweep_path(path, now)
            session_active |= active
            if not queued:
                continue
            root = Path(path)
            r = Root(root)
            try:
                if r.retry_at() > now:
                    continue
                with r.lock() as got:
                    pass
                if got:
                    spawn(root, extra_env=extra)
                    spawned.append(root)
            except Exception:
                log.exception("sweep spawn failed for %s", root)
        try:
            if full and session_active:
                index.add(session)
            elif not full and not session_active:
                retire_session(session, now)
        except OSError:
            log.exception("cannot index %s", session)
            indexed = False
    if indexed:
        try:
            index.set_complete(now)
        except OSError:
            log.exception("cannot complete the index in %s", base)
    return spawned


def _load_config(file: Path) -> Config:
    try:
        text = file.read_text("utf-8")
    except (FileNotFoundError, NotADirectoryError):
        if file.is_symlink():
            raise ValueError(f"cannot read {file}: a link to nothing") from None
        return {}
    except OSError as exc:
        raise ValueError(f"cannot read {file}: {exc.strerror or exc}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"{file}: invalid UTF-8: {exc}") from exc
    import tomllib

    try:
        return tomllib.loads(text)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{file}: invalid TOML: {exc}") from exc


def entrypoint(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args in (["--help"], ["-h"]):
        print("usage: agentkit helper {sweep,run ROOT}")
        return 0
    if args != ["sweep"] and not (len(args) == 2 and args[0] == "run"):
        return 1
    os.umask(0o077)
    from agentkit.modules import enabled, helper_config

    active = enabled(Path.home())
    if "helper" not in active:
        return 0
    file = home("XDG_CONFIG_HOME", ".config") / "config.toml"
    try:
        conf = _load_config(file)
    except ValueError as exc:
        print(f"agentkit helper: {exc}", file=sys.stderr)
        return 2
    conf = helper_config(conf, active)
    if args == ["sweep"]:
        sweep(extra_env=forward_env_names(conf))
        return 0
    run(Path(args[1]), conf)
    return 0
