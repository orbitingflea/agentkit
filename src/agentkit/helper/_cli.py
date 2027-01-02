"""Detached worker runtime, batch dispatch, and non-blocking sweep."""

from __future__ import annotations

import math
import os
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentkit.helper import Config
from agentkit.helper._active import RESERVED, ActiveSessions, helper_folders, subdirs
from agentkit.helper._config import (
    DEFAULT_MAX_CONCURRENCY,
    FULL_SWEEP_S,
    forward_env_names,
    max_concurrency,
)
from agentkit.helper._fs import home, open_regular
from agentkit.helper._root import Root, retire_session, sweep_path

if TYPE_CHECKING:
    import logging
    import subprocess  # noqa: F401

# A worker stays with a busy root for this time. After it, each other root gets one batch.
WORKER_S = 30.0
# How long a sweep waits for a worker slot. It is longer than WORKER_S, so that a busy root frees
# a slot meanwhile, and shorter than the minute between sweeps.
SWEEP_WAIT_S = 45.0
_SWEEP_POLL_S = 0.05
_MAX_WORKER_ARG_BYTES = 64 * 1024
_UNIT = [
    "--user",
    "--no-block",
    "--collect",
    "--quiet",
    "--working-directory=/",
    "--description=agentkit helper run",
]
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


def _log() -> logging.Logger:
    import logging

    return logging.getLogger(__name__)


def _subprocess() -> Any:
    mod = globals().get("subprocess")
    if mod is None:
        import subprocess as mod

        globals()["subprocess"] = mod
    return mod


if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:
        if name == "subprocess":
            return _subprocess()
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _open_worker_log(roots: tuple[Path, ...]) -> int | None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    for root in roots:
        try:
            fd, _ = open_regular(root / "worker.log", flags)
            return fd
        except OSError:
            continue
    return None


def spawn(root: Path, *more: Path, extra_env: Iterable[str] = ()) -> bool:
    """Start one detached worker for all these roots."""
    sub = _subprocess()
    roots = (root, *more)
    cmd = [sys.executable, "-P", "-m", "agentkit", "helper", "run"]
    cmd += map(str, roots)
    keys = dict.fromkeys((*_ENV, *extra_env))
    env = {k: os.environ[k] for k in keys if k in os.environ}
    args = [cmd[0], *(a.replace("$", "$$") for a in cmd[1:])]
    unit = ["systemd-run", *_UNIT, *(f"--setenv={k}" for k in env), "--", *args]
    io: Any = {"env": env, "stdin": (n := sub.DEVNULL), "stdout": n, "stderr": n}
    try:
        sub.run(unit, check=True, timeout=5, **io)
        return True
    except (OSError, sub.SubprocessError):
        fd = _open_worker_log(roots)
        if fd is None:
            _log().warning("cannot open regular worker.log for %s", root)
            return False
        try:
            io |= {"cwd": "/", "stdout": fd, "stderr": fd}
            sub.Popen(cmd, start_new_session=True, **io)
            return True
        finally:
            os.close(fd)


def batch(root: Path, conf: Config, *, slot_poll_interval: float = 0.25) -> bool:
    from agentkit.helper import _slots
    from agentkit.helper._batch import admit
    from agentkit.helper._stateful import run_stateful
    from agentkit.helper._stateless import run_stateless

    log = _log()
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


def run(root: Path, conf: Config, until: float = math.inf) -> None:
    """Drain a root. At the monotonic time `until`, leave the rest to the next sweep."""
    r = Root(root)
    before = {f.name for f in r.queued()}
    while before:
        with r.lock() as got:
            if not got:
                return
            while batch(root, conf):
                if time.monotonic() >= until:
                    return
        after = {f.name for f in r.queued()}
        if (after and after <= before) or time.monotonic() >= until:
            break
        before = after


def work(roots: list[Path], conf: Config) -> bool:
    """Run each root in turn in one worker slot per state folder."""
    if not roots:
        return True
    from agentkit.helper._workers import take_worker

    groups: dict[Path, list[Path]] = {}
    ok = True
    for root in roots:
        try:
            state_root = Root(root).state_root
        except IndexError:
            _log().exception("worker failed for %s", root)
            ok = False
            continue
        groups.setdefault(state_root, []).append(root)
    cap = max_concurrency(conf)
    until = time.monotonic() + WORKER_S
    for state_root, group in groups.items():
        lease = take_worker(state_root, cap)
        if lease is None:
            continue
        try:
            for root in group:
                try:
                    run(root, conf, until)
                except Exception:
                    log = _log()
                    log.exception("worker failed for %s", root)
                    ok = False
        finally:
            lease.release()
    return ok


def _root_arg_bytes(root: Path) -> int:
    encoded = os.fsencode(root)
    return len(encoded) + encoded.count(b"$") + 1


def _cap_share(roots: list[Path]) -> list[Path]:
    kept: list[Path] = []
    used = 0
    for root in roots:
        size = _root_arg_bytes(root)
        if kept and used + size > _MAX_WORKER_ARG_BYTES:
            break
        kept.append(root)
        used += size
    return kept


def _release_one_claim(
    state_root: Path,
    preferred: tuple[int, int],
    pool: list[tuple[int, int]],
) -> None:
    if preferred[0] < 0:
        return
    from agentkit.helper._workers import release_claim

    candidates = [preferred, *(c for c in pool if c != preferred)]
    for candidate in candidates:
        if candidate not in pool:
            continue
        if release_claim(state_root, *candidate):
            pool.remove(candidate)
            return


def _spawn_workers(
    state_root: Path,
    ready: list[Path],
    cap: int,
    extra_env: tuple[str, ...],
    wait_s: float,
) -> list[Path]:
    """Split the ready roots between the free worker slots."""
    if not ready:
        return []
    from agentkit.helper._workers import claim_slots

    deadline = time.monotonic() + wait_s
    try:
        while not (claimed := claim_slots(state_root, cap, len(ready))):
            if time.monotonic() >= deadline:
                return []
            time.sleep(_SWEEP_POLL_S)
    except OSError:
        _log().exception("worker slots unavailable in %s", state_root)
        return []
    workers = len(claimed)
    ordered = ready
    if any(
        len(share) > 1
        and sum(_root_arg_bytes(root) for root in share) > _MAX_WORKER_ARG_BYTES
        for share in (ready[i::workers] for i in range(workers))
    ):
        import random

        start = random.randrange(len(ready))
        ordered = ready[start:] + ready[:start]
    unreleased = list(claimed)
    started: set[Path] = set()
    for i, claim in enumerate(claimed):
        share = _cap_share(ordered[i::workers])
        ok = False
        try:
            ok = spawn(*share, extra_env=extra_env) is not False
        except Exception:
            log = _log()
            log.exception("sweep spawn failed for %s", share)
        if ok:
            started.update(share)
        else:
            _release_one_claim(state_root, claim, unreleased)
    return [root for root in ready if root in started]


def sweep(
    state_root: Path | None = None,
    *,
    extra_env: Iterable[str] = (),
    cap: int = DEFAULT_MAX_CONCURRENCY,
    wait_s: float = 0.0,
) -> list[Path]:
    """Hand all ready roots to workers. Wait up to `wait_s` when no worker slot is free."""
    base = home("XDG_STATE_HOME", ".local/state") if state_root is None else state_root
    now = time.time()
    ready: list[Path] = []
    index = ActiveSessions(base)
    sessions = index.sessions(now, FULL_SWEEP_S)
    full = indexed = sessions is None
    if sessions is None:
        sessions = subdirs(base, RESERVED)
    for session in sessions:
        try:
            paths = helper_folders(session)
        except OSError:
            _log().exception("cannot inspect session %s", session)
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
                    ready.append(root)
            except Exception:
                log = _log()
                log.exception("cannot check %s", root)
        try:
            if full and session_active:
                index.add(session)
            elif not full and not session_active:
                retire_session(session, now)
        except OSError:
            _log().exception("cannot index %s", session)
            indexed = False
    if indexed:
        try:
            index.set_complete(now)
        except OSError:
            _log().exception("cannot complete the index in %s", base)
    return _spawn_workers(base, ready, cap, tuple(extra_env), wait_s)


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
        print("usage: agentkit helper {sweep,run ROOT...}")
        return 0
    if args != ["sweep"] and not (len(args) >= 2 and args[0] == "run"):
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
        sweep(
            extra_env=forward_env_names(conf),
            cap=max_concurrency(conf),
            wait_s=SWEEP_WAIT_S,
        )
        return 0
    return 0 if work([Path(arg) for arg in args[1:]], conf) else 1
