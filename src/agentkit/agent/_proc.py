# One child process with temp-file I/O, a deadline, a hard memory cap, and full tree
# teardown. POSIX uses a process group (SIGTERM, grace, SIGKILL) and memrun (memgate)
# for the cap; Windows uses one Job Object for both.

from __future__ import annotations

import contextlib
import io
import json
import os
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import IO, Literal

if sys.platform == "win32":
    from agentkit.agent._win32 import JobProcess

StdoutLineAction = Literal["continue", "done", "abort"]
StdoutLineCallback = Callable[[bytes], StdoutLineAction]

KILL_GRACE_SECONDS = 2.0
_PROC = Path("/proc")
_MEMRUN_ENV_KEYS = (
    "PATH",
    "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS",
    "MEMGATED_SOCKET",
)
_MEMRUN_INFRA_EXITS = {
    2: "memrun rejected arguments or environment",
    97: "memgated unreachable",
    98: "claim refused by memgate",
    125: "memrun failed to launch cgroup scope",
}


class ProcError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class ProcOutcome:
    returncode: int
    stdout: bytes
    stderr: bytes
    timed_out: bool
    memory_exceeded: bool
    peak_memory_mb: int | None = None


def windows_command_line(argv: Sequence[str]) -> str:
    """Quote ``argv`` as the one command line string that Windows programs parse."""
    return subprocess.list2cmdline(argv)


class ManagedProcess:
    """Long-lived child process with pipe stdin and teardown of its whole tree."""

    def __init__(
        self,
        proc: subprocess.Popen[bytes],
        stop_tree: Callable[[], None] | None = None,
    ) -> None:
        self._proc = proc
        self._stop_tree = stop_tree
        self._lock = threading.Lock()
        self._stopped = False

    def _write_stdin_unlocked(self, data: bytes) -> bool:
        stream = self._proc.stdin
        if stream is None or stream.closed:
            return False
        try:
            stream.write(data)
            stream.flush()
        except (OSError, ValueError):
            return False
        return True

    def _close_stdin_unlocked(self) -> None:
        stream = self._proc.stdin
        if stream is not None and not stream.closed:
            with contextlib.suppress(OSError, ValueError):
                stream.close()

    def write_stdin(self, data: bytes) -> bool:
        with self._lock:
            if self._stopped:
                return False
            return self._write_stdin_unlocked(data)

    def stop(
        self,
        *,
        final_stdin: bytes = b"",
        eof_grace_seconds: float = 0.0,
    ) -> None:
        entered = False
        try:
            with self._lock:
                if self._stopped:
                    return
                self._stopped = True
                entered = True
            if final_stdin:
                self._write_stdin_unlocked(final_stdin)
            self._close_stdin_unlocked()
            if eof_grace_seconds > 0 and self._proc.poll() is None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self._proc.wait(timeout=eof_grace_seconds)
        finally:
            if entered:
                self._close_stdin_unlocked()
                if self._stop_tree is not None:
                    self._stop_tree()
                else:
                    _stop_group(self._proc)


def spawn_process(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
) -> ManagedProcess:
    if sys.platform == "win32":
        job = JobProcess(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        return ManagedProcess(job.popen, job.close)
    proc = subprocess.Popen(
        list(argv),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=dict(env),
        start_new_session=True,
    )
    return ManagedProcess(proc)


@contextlib.contextmanager
def open_program(program: str) -> Generator[tuple[IO[bytes], IO[bytes]]]:
    """Run one program and give its input and output pipes."""
    proc = subprocess.Popen(
        [program],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdin and proc.stdout
    try:
        yield proc.stdin, proc.stdout
    finally:
        proc.kill()
        proc.communicate()


def _find_memrun() -> str | None:
    found = shutil.which("memrun")
    return None if found is None else os.path.abspath(found)


def _find_env() -> str | None:
    found = shutil.which("env") or shutil.which("env", path="/usr/bin:/bin")
    return None if found is None else os.path.abspath(found)


def _read_memrun_stats(stats_path: Path) -> tuple[bool, bool, int | None, bool]:
    try:
        raw = stats_path.read_bytes()
    except FileNotFoundError:
        return False, False, None, False
    except OSError:
        return True, False, None, False
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError:
        return True, False, None, False
    if not isinstance(data, dict):
        return True, False, None, False
    peak_bytes = data.get("peak_bytes")
    peak_memory_mb: int | None = None
    if (
        isinstance(peak_bytes, int)
        and not isinstance(peak_bytes, bool)
        and peak_bytes >= 0
    ):
        rounded = (peak_bytes + (1 << 19)) >> 20
        if rounded < 2**63:
            peak_memory_mb = rounded
    return True, True, peak_memory_mb, data.get("oom_killed") is True


def _session_pids(
    sid: int, *, exclude: int | None = None, exclude_pgid: int | None = None
) -> list[int]:
    # Find processes still in session sid (including children moved to another PGID).
    try:
        names = os.listdir(_PROC)
    except OSError:
        return []
    found: list[int] = []
    self_pid = os.getpid()
    for name in names:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == self_pid or pid == exclude:
            continue
        try:
            if os.getsid(pid) != sid:
                continue
            stat_text = (_PROC / name / "stat").read_text("ascii", errors="ignore")
            fields = stat_text[stat_text.rindex(")") + 2 :].split()
            if (
                len(fields) > 3
                and fields[0] != "Z"
                and int(fields[3]) == sid
                and (exclude_pgid is None or int(fields[2]) != exclude_pgid)
            ):
                found.append(pid)
        except (OSError, ValueError):
            continue
    return found


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _session_alive(proc: subprocess.Popen[bytes]) -> bool:
    reaped = proc.poll() is not None
    if not reaped:
        return True
    return _group_alive(proc.pid) or bool(_session_pids(proc.pid, exclude=proc.pid))


def _signal_session(sid: int, sig: signal.Signals) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(sid, sig)
    for pid in _session_pids(sid, exclude_pgid=sid):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, sig)


def _stop_group(proc: subprocess.Popen[bytes]) -> None:
    # The leader is reaped by poll() first, so a zombie leader never counts as live.
    sid = proc.pid
    exited = False
    try:
        if not _session_alive(proc):
            exited = True
            return
        _signal_session(sid, signal.SIGTERM)
        deadline = time.monotonic() + KILL_GRACE_SECONDS
        while time.monotonic() < deadline:
            if not _session_alive(proc):
                exited = True
                return
            time.sleep(0.02)
    finally:
        if not exited:
            _signal_session(sid, signal.SIGKILL)
            proc.wait()


def _memrun_child_argv(
    argv: Sequence[str],
    proc_env: dict[str, str],
    child_memrun_overrides: Mapping[str, str | None],
) -> list[str]:
    unset_keys: list[str] = []
    set_pairs: list[str] = []
    for key in _MEMRUN_ENV_KEYS:
        has_desired = key in child_memrun_overrides or key in proc_env
        desired: str | None = (
            child_memrun_overrides[key]
            if key in child_memrun_overrides
            else proc_env.get(key)
        )
        host_val = os.environ.get(key)
        if host_val is not None:
            proc_env[key] = host_val
        elif has_desired and key != "PATH":
            proc_env.pop(key, None)
        memrun_val = proc_env.get(key)
        if has_desired and desired != memrun_val:
            if desired is None:
                unset_keys.append(key)
            else:
                set_pairs.append(f"{key}={desired}")
    if not unset_keys and not set_pairs:
        return list(argv)
    env_bin = _find_env()
    if env_bin is None:
        raise ProcError("env binary not found for memrun child environment overrides")
    unset_flags = [arg for key in unset_keys for arg in ("-u", key)]
    return [env_bin, *unset_flags, "--", *set_pairs, *argv]


def _child_env(
    env: Mapping[str, str], overrides: Mapping[str, str | None]
) -> dict[str, str]:
    merged = {**env, **overrides}
    return {key: value for key, value in merged.items() if value is not None}


def _start_stdout_reader(
    stream: IO[bytes],
    on_stdout_line: StdoutLineCallback,
    abort_event: threading.Event,
    wake_event: threading.Event | None = None,
) -> tuple[threading.Thread, list[bytes], Callable[[], None]]:
    chunks: list[bytes] = []
    stop_event = threading.Event()
    wake_pair: tuple[int, int] | None = None
    stream_fd: int | None = None
    if sys.platform != "win32":
        with contextlib.suppress(AttributeError, OSError, ValueError):
            stream_fd = stream.fileno()
            wake_pair = os.pipe()
            os.set_blocking(wake_pair[0], False)
            os.set_blocking(wake_pair[1], False)
    wake_lock = threading.Lock()
    wake_closed = False

    def _stop_reader() -> None:
        stop_event.set()
        if wake_pair is None:
            return
        with wake_lock:
            if not wake_closed:
                with contextlib.suppress(OSError):
                    os.write(wake_pair[1], b"\x01")

    def _read_posix(fd: int, wake_r: int) -> None:
        watching = True
        pending = bytearray()
        with selectors.DefaultSelector() as selector:
            selector.register(fd, selectors.EVENT_READ)
            selector.register(wake_r, selectors.EVENT_READ)
            while not stop_event.is_set():
                events = selector.select()
                if stop_event.is_set():
                    break
                if not any(key.fileobj == fd for key, _ in events):
                    continue
                data = os.read(fd, 65536)
                if not data:
                    if watching and pending:
                        line = bytes(pending)
                        pending.clear()
                        chunks.append(line)
                        if on_stdout_line(line) == "abort":
                            abort_event.set()
                            if wake_event is not None:
                                wake_event.set()
                    break
                if not watching:
                    chunks.append(data)
                    continue
                pending.extend(data)
                start = 0
                while True:
                    nl = pending.find(b"\n", start)
                    if nl < 0:
                        break
                    line = bytes(pending[start : nl + 1])
                    start = nl + 1
                    chunks.append(line)
                    action = on_stdout_line(line)
                    if action == "abort":
                        abort_event.set()
                        if wake_event is not None:
                            wake_event.set()
                        return
                    if action == "done":
                        watching = False
                        if start < len(pending):
                            chunks.append(bytes(pending[start:]))
                        pending.clear()
                        start = 0
                        break
                if start:
                    del pending[:start]
        if pending:
            chunks.append(bytes(pending))

    def _read_stream() -> None:
        watching = True
        while not stop_event.is_set():
            if watching:
                chunk = stream.readline()
                if not chunk or stop_event.is_set():
                    break
                chunks.append(chunk)
                action = on_stdout_line(chunk)
                if action == "abort":
                    watching = False
                    abort_event.set()
                    if wake_event is not None:
                        wake_event.set()
                    break
                if action == "done":
                    watching = False
            else:
                chunk = (
                    stream.read1(65536)
                    if isinstance(stream, io.BufferedIOBase)
                    else stream.read(65536)
                )
                if not chunk or stop_event.is_set():
                    break
                chunks.append(chunk)

    def _read() -> None:
        nonlocal wake_closed
        try:
            if stream_fd is not None and wake_pair is not None:
                _read_posix(stream_fd, wake_pair[0])
            else:
                _read_stream()
        except OSError:
            pass
        finally:
            if wake_pair is not None:
                with wake_lock:
                    wake_closed = True
                    for fd in wake_pair:
                        with contextlib.suppress(OSError):
                            os.close(fd)
            with contextlib.suppress(OSError):
                stream.close()

    thread = threading.Thread(target=_read, name="agentkit-stdout", daemon=True)
    thread.start()
    return thread, chunks, _stop_reader


if sys.platform == "win32":

    def _run_in_job(
        argv: Sequence[str],
        *,
        stdin: bytes,
        env: Mapping[str, str],
        timeout_seconds: float,
        memory_limit_mb: int,
        cwd: Path | None,
        on_stdout_line: StdoutLineCallback | None = None,
    ) -> ProcOutcome:
        with (
            tempfile.TemporaryFile() as fin,
            tempfile.TemporaryFile() as fout,
            tempfile.TemporaryFile() as ferr,
        ):
            fin.write(stdin)
            fin.seek(0)
            job = JobProcess(
                argv,
                stdin=fin,
                stdout=subprocess.PIPE if on_stdout_line is not None else fout,
                stderr=ferr,
                env=env,
                cwd=cwd,
                memory_limit_mb=memory_limit_mb,
            )
            reader_thread: threading.Thread | None = None
            stop_reader: Callable[[], None] | None = None
            stdout_chunks: list[bytes] = []
            try:
                abort_event: threading.Event | None = None
                if on_stdout_line is not None:
                    assert job.popen.stdout is not None
                    abort_event = threading.Event()
                    reader_thread, stdout_chunks, stop_reader = _start_stdout_reader(
                        job.popen.stdout, on_stdout_line, abort_event
                    )
                ended = job.wait(timeout_seconds, abort=abort_event)
                peak = job.peak_memory_mb() if memory_limit_mb > 0 else None
            finally:
                job.close()
                if reader_thread is not None:
                    reader_thread.join(timeout=2.0)
                    if reader_thread.is_alive() and stop_reader is not None:
                        stop_reader()
                        reader_thread.join(timeout=2.0)
            if on_stdout_line is not None:
                stdout = b"".join(tuple(stdout_chunks))
                stdout_chunks.clear()
            else:
                fout.seek(0)
                stdout = fout.read()
            ferr.seek(0)
            return ProcOutcome(
                returncode=job.popen.returncode,
                stdout=stdout,
                stderr=ferr.read(),
                timed_out=ended == "timed_out",
                memory_exceeded=ended == "memory_exceeded",
                peak_memory_mb=peak,
            )


def run_process(
    argv: Sequence[str],
    *,
    stdin: bytes,
    env: Mapping[str, str],
    timeout_seconds: float,
    memory_limit_mb: int = 0,
    pass_fds: tuple[int, ...] = (),
    cwd: Path | None = None,
    child_memrun_overrides: Mapping[str, str | None] = MappingProxyType({}),
    on_stdout_line: StdoutLineCallback | None = None,
) -> ProcOutcome:
    for key in child_memrun_overrides:
        if key not in _MEMRUN_ENV_KEYS:
            raise ValueError(
                f"child_memrun_overrides only accepts {_MEMRUN_ENV_KEYS}, got {key!r}"
            )
    if sys.platform == "win32":
        if pass_fds:
            raise ProcError("pass_fds is not supported on Windows")
        return _run_in_job(
            argv,
            stdin=stdin,
            env=_child_env(env, child_memrun_overrides),
            timeout_seconds=timeout_seconds,
            memory_limit_mb=memory_limit_mb,
            cwd=cwd,
            on_stdout_line=on_stdout_line,
        )
    memrun: str | None = None
    if memory_limit_mb > 0:
        memrun = _find_memrun()
        if memrun is None:
            raise ProcError("memory_limit_mb requires memrun (memgate) on PATH")
    with contextlib.ExitStack() as stack:
        fin = stack.enter_context(tempfile.TemporaryFile())
        fout = stack.enter_context(tempfile.TemporaryFile())
        ferr = stack.enter_context(tempfile.TemporaryFile())
        stats_path: Path | None = None
        proc_env = dict(env)
        if memrun is not None:
            stats_dir = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="agentkit-memrun-")
            )
            stats_path = Path(stats_dir) / "stats.json"
            pass_fd_flags = [arg for fd in pass_fds for arg in ("--pass-fd", str(fd))]
            child_argv = _memrun_child_argv(argv, proc_env, child_memrun_overrides)
            cmd = [
                memrun,
                "--mem",
                f"{memory_limit_mb}M",
                "--quiet",
                "--stats-file",
                str(stats_path),
                *pass_fd_flags,
                "--",
                *child_argv,
            ]
            proc_env.pop("MEMRUN_JOB", None)
        else:
            proc_env = _child_env(proc_env, child_memrun_overrides)
            cmd = list(argv)
        fin.write(stdin)
        fin.seek(0)
        proc = subprocess.Popen(
            cmd,
            stdin=fin,
            stdout=subprocess.PIPE if on_stdout_line is not None else fout,
            stderr=ferr,
            env=proc_env,
            cwd=None if cwd is None else str(cwd),
            start_new_session=True,
            pass_fds=pass_fds,
        )
        timed_out = False
        aborted = False
        abort_event: threading.Event | None = None
        stop_reader: Callable[[], None] | None = None
        reader_thread: threading.Thread | None = None
        waiter_thread: threading.Thread | None = None
        stdout_chunks: list[bytes] = []
        try:
            if on_stdout_line is not None:
                assert proc.stdout is not None
                abort_event = threading.Event()
                wake_event = threading.Event()
                exited_event = threading.Event()
                reader_thread, stdout_chunks, stop_reader = _start_stdout_reader(
                    proc.stdout, on_stdout_line, abort_event, wake_event
                )

                def _wait_proc() -> None:
                    proc.wait()
                    exited_event.set()
                    wake_event.set()

                waiter_thread = threading.Thread(
                    target=_wait_proc, name="agentkit-wait", daemon=True
                )
                waiter_thread.start()
                woken = wake_event.wait(timeout=timeout_seconds)
                if abort_event.is_set():
                    aborted = True
                elif not woken and not exited_event.is_set():
                    timed_out = True
            else:
                try:
                    proc.wait(timeout=timeout_seconds)
                except subprocess.TimeoutExpired:
                    timed_out = True
        finally:
            _stop_group(proc)
            if waiter_thread is not None:
                waiter_thread.join(timeout=2.0)
            if reader_thread is not None:
                reader_thread.join(timeout=2.0)
                if reader_thread.is_alive() and stop_reader is not None:
                    stop_reader()
                    reader_thread.join(timeout=2.0)
        if abort_event is not None and abort_event.is_set():
            aborted = True
        if on_stdout_line is not None:
            stdout = b"".join(tuple(stdout_chunks))
            stdout_chunks.clear()
        else:
            fout.seek(0)
            stdout = fout.read()
        ferr.seek(0)
        stderr = ferr.read()
        peak_memory_mb: int | None = None
        memory_exceeded = False
        if stats_path is not None:
            stats_existed, stats_parsed, peak_memory_mb, stats_oom = _read_memrun_stats(
                stats_path
            )
            if (
                not timed_out
                and not aborted
                and not stats_existed
                and proc.returncode in _MEMRUN_INFRA_EXITS
            ):
                detail = stderr.decode("utf-8", "replace").strip()
                reason = _MEMRUN_INFRA_EXITS[proc.returncode]
                raise ProcError(f"{reason}: {detail}" if detail else reason)
            memory_exceeded = (
                stats_oom
                if stats_parsed
                else (not timed_out and not aborted and proc.returncode == 99)
            )
        return ProcOutcome(
            returncode=proc.returncode,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            memory_exceeded=memory_exceeded,
            peak_memory_mb=peak_memory_mb,
        )
