from __future__ import annotations

import logging
import threading
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

from agentkit.agent._env_hook import (
    _PREPARE_MAX_TIMEOUT_S,
    HookLane,
    HookMode,
    LaunchWatch,
    PreparedLaunch,
    mark_container_ephemeral,
    prepare_launch,
    release_launch,
    remove_hook_container,
    resolve_launch_hook,
    watch_launch,
)
from agentkit.agent._parse import sanitize_session_id
from agentkit.agent._types import ErrorKind, RunnerResult

_WATCH_START_DELAY_S = 300.0
_log = logging.getLogger("agentkit")


class _LazyLeaseWatch:
    def __init__(
        self,
        prepared: PreparedLaunch,
        *,
        provider: str,
        model: str,
        cwd: str,
        delay_seconds: float,
        env: Mapping[str, str] | None,
    ) -> None:
        self._prepared = prepared
        self._provider = provider
        self._model = model
        self._cwd = cwd
        self._delay_seconds = max(0.0, delay_seconds)
        self._env = env
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._done = threading.Event()
        self._stopped = False
        self._started = False
        self._watch: LaunchWatch | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        thread = threading.Thread(
            target=self._run,
            name=f"agentkit-lease-watch-{self._prepared.lease_id}",
            daemon=True,
        )
        self._thread = thread
        try:
            thread.start()
        except RuntimeError as exc:
            self._thread = None
            _log.warning("launch hook watch thread failed to start: %s", exc)
            return
        self._started = True

    def _run(self) -> None:
        self._started = True
        try:
            if self._cancel.wait(self._delay_seconds):
                return
            with self._lock:
                if self._stopped:
                    return
            watch = watch_launch(
                self._prepared,
                provider=self._provider,
                model=self._model,
                cwd=self._cwd,
                env=self._env,
            )
            if watch is None:
                return
            with self._lock:
                if not self._stopped:
                    self._watch = watch
                    return
            watch.stop()
        finally:
            self._done.set()

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            watch = self._watch
            self._watch = None
            thread = self._thread
        self._cancel.set()
        try:
            if watch is not None:
                watch.stop()
        finally:
            if thread is not None and thread is not threading.current_thread():
                interrupted: BaseException | None = None
                while (self._started and not self._done.is_set()) or thread.is_alive():
                    try:
                        if self._started and not self._done.is_set():
                            self._done.wait(timeout=0.1)
                        else:
                            thread.join(timeout=0.1)
                    except KeyboardInterrupt as exc:
                        interrupted = exc
                if interrupted is not None:
                    raise interrupted


@dataclass(slots=True)
class LaunchLease:
    prepared: PreparedLaunch | None
    result: RunnerResult | None = None


@contextmanager
def launch_lease(
    *,
    session_id: str,
    provider: str,
    lane: HookLane,
    model: str,
    cwd: str,
    mode: HookMode,
    ephemeral: bool,
    target_home: str | None = None,
    resume_id: str | None = None,
    alternate_providers: Sequence[str] = (),
    timeout_seconds: float = _PREPARE_MAX_TIMEOUT_S,
    watch_delay_seconds: float | None = None,
    env: Mapping[str, str] | None = None,
) -> Generator[LaunchLease, None, None]:
    hook_cmd = resolve_launch_hook(env)
    if hook_cmd is None:
        yield LaunchLease(prepared=None)
        return
    prepared = prepare_launch(
        hook_cmd,
        session_id=session_id,
        provider=provider,
        lane=lane,
        model=model,
        cwd=cwd,
        mode=mode,
        ephemeral=ephemeral,
        target_home=target_home,
        resume_id=resume_id,
        alternate_providers=alternate_providers,
        timeout_seconds=timeout_seconds,
        env=env,
    )
    lease = LaunchLease(prepared=prepared)
    delay = _WATCH_START_DELAY_S if watch_delay_seconds is None else watch_delay_seconds
    watcher = _LazyLeaseWatch(
        prepared,
        provider=prepared.provider or provider,
        model=model,
        cwd=cwd,
        delay_seconds=delay,
        env=env,
    )
    try:
        if not ephemeral and lane in ("call", "short"):
            mark_container_ephemeral(prepared.host_config_dir, env=env)
        watcher.start()
        yield lease
    finally:
        try:
            watcher.stop()
        finally:
            result = lease.result
            err: ErrorKind | None = (
                result.error_kind if result is not None else "setup_failed"
            )
            sid = (
                None
                if result is None or err == "session_invalid"
                else sanitize_session_id(result.native_session_id)
            )
            release_launch(
                prepared,
                reason="completed" if err is None else "error",
                native_session_id=sid,
                error_kind=err,
                env=env,
            )
            if not ephemeral:
                if resume_id is None and sid is None:
                    remove_hook_container(
                        prepared.host_config_dir,
                        expected_names=(session_id, prepared.lease_id),
                        env=env,
                    )
                elif lane in ("call", "short"):
                    mark_container_ephemeral(prepared.host_config_dir, env=env)
