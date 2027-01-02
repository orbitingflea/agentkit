# Windows process trees: one kill-on-close Job Object per child, which also holds
# the hard memory limit. Children cannot leave the job.

from __future__ import annotations

import contextlib
import ctypes
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from ctypes import wintypes
from pathlib import Path
from typing import IO, Any, Literal

WaitResult = Literal["exited", "timed_out", "memory_exceeded", "aborted"]

_CREATE_SUSPENDED = 0x4
_PROCESS_ACCESS = 0x0001 | 0x0100 | 0x0800
_LIMIT_JOB_MEMORY = 0x200
_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_ACCOUNTING_CLASS = 1
_COMPLETION_PORT_CLASS = 7
_EXTENDED_LIMIT_CLASS = 9
_MSG_JOB_MEMORY_LIMIT = 10
_WAIT_TIMEOUT = 258
_POLL_MS = 100
_TEARDOWN_SECONDS = 10.0
_KILLED_EXIT_CODE = 1
_SDDL_REVISION_1 = 1
_PRIVATE_DIR_SDDL = "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;OW)"

if sys.platform == "win32":
    _advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ntdll = ctypes.WinDLL("ntdll")
    _shell32 = ctypes.WinDLL("shell32", use_last_error=True)

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _Accounting(ctypes.Structure):
        _fields_ = [
            ("Times", ctypes.c_int64 * 4),
            ("TotalPageFaultCount", wintypes.DWORD),
            ("TotalProcesses", wintypes.DWORD),
            ("ActiveProcesses", wintypes.DWORD),
            ("TotalTerminatedProcesses", wintypes.DWORD),
        ]

    class _CompletionPort(ctypes.Structure):
        _fields_ = [
            ("CompletionKey", ctypes.c_void_p),
            ("CompletionPort", wintypes.HANDLE),
        ]

    class _SecurityAttributes(ctypes.Structure):
        _fields_ = [
            ("nLength", wintypes.DWORD),
            ("lpSecurityDescriptor", ctypes.c_void_p),
            ("bInheritHandle", wintypes.BOOL),
        ]

    def _declare(library: ctypes.WinDLL, name: str, result: Any, *args: Any) -> Any:
        function = getattr(library, name)
        function.restype = result
        function.argtypes = args
        return function

    _HANDLE, _BOOL, _DWORD = wintypes.HANDLE, wintypes.BOOL, wintypes.DWORD
    _close_handle = _declare(_kernel32, "CloseHandle", _BOOL, _HANDLE)
    _create_job = _declare(
        _kernel32, "CreateJobObjectW", _HANDLE, ctypes.c_void_p, wintypes.LPCWSTR
    )
    _set_job_info = _declare(
        _kernel32,
        "SetInformationJobObject",
        _BOOL,
        _HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        _DWORD,
    )
    _query_job_info = _declare(
        _kernel32,
        "QueryInformationJobObject",
        _BOOL,
        _HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        _DWORD,
        ctypes.POINTER(_DWORD),
    )
    _assign_process = _declare(
        _kernel32, "AssignProcessToJobObject", _BOOL, _HANDLE, _HANDLE
    )
    _terminate_job = _declare(
        _kernel32, "TerminateJobObject", _BOOL, _HANDLE, wintypes.UINT
    )
    _create_port = _declare(
        _kernel32,
        "CreateIoCompletionPort",
        _HANDLE,
        _HANDLE,
        _HANDLE,
        ctypes.c_size_t,
        _DWORD,
    )
    _next_message = _declare(
        _kernel32,
        "GetQueuedCompletionStatus",
        _BOOL,
        _HANDLE,
        ctypes.POINTER(_DWORD),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
        _DWORD,
    )
    _open_process = _declare(_kernel32, "OpenProcess", _HANDLE, _DWORD, _BOOL, _DWORD)
    _resume_process = _declare(_ntdll, "NtResumeProcess", ctypes.c_long, _HANDLE)
    _local_free = _declare(_kernel32, "LocalFree", _HANDLE, _HANDLE)
    _convert_sddl = _declare(
        _advapi32,
        "ConvertStringSecurityDescriptorToSecurityDescriptorW",
        _BOOL,
        wintypes.LPCWSTR,
        _DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(_DWORD),
    )
    _create_directory = _declare(
        _kernel32,
        "CreateDirectoryW",
        _BOOL,
        wintypes.LPCWSTR,
        ctypes.POINTER(_SecurityAttributes),
    )
    _command_line_to_argv = _declare(
        _shell32,
        "CommandLineToArgvW",
        ctypes.POINTER(wintypes.LPWSTR),
        wintypes.LPCWSTR,
        ctypes.POINTER(ctypes.c_int),
    )

    def _check(result: Any) -> Any:
        if not result:
            raise ctypes.WinError(ctypes.get_last_error())
        return result

    def split_command_line(text: str) -> list[str]:
        """Split a command line by the standard Windows quoting rules."""
        count = ctypes.c_int()
        words = _check(_command_line_to_argv(text.strip(), ctypes.byref(count)))
        try:
            return [words[index] for index in range(count.value)]
        finally:
            _local_free(words)

    def create_private_dir(path: Path) -> None:
        """Create ``path`` with a protected DACL for owner, admins, and SYSTEM."""
        descriptor = ctypes.c_void_p()
        _check(
            _convert_sddl(
                _PRIVATE_DIR_SDDL,
                _SDDL_REVISION_1,
                ctypes.byref(descriptor),
                None,
            )
        )
        try:
            attrs = _SecurityAttributes(
                ctypes.sizeof(_SecurityAttributes), descriptor.value, False
            )
            _check(_create_directory(str(path), ctypes.byref(attrs)))
        finally:
            _local_free(descriptor)

    class JobProcess:
        """A child process that starts inside its own Job Object, with all its descendants."""

        def __init__(
            self,
            argv: Sequence[str],
            *,
            stdin: int | IO[bytes],
            stdout: int | IO[bytes],
            stderr: int | IO[bytes],
            env: Mapping[str, str],
            cwd: Path | None = None,
            memory_limit_mb: int = 0,
        ) -> None:
            with contextlib.ExitStack() as stack:
                self._job = _check(_create_job(None, None))
                stack.callback(_close_handle, self._job)
                self._port = _check(
                    _create_port(wintypes.HANDLE(-1), None, ctypes.c_size_t(0), 1)
                )
                stack.callback(_close_handle, self._port)
                self._configure(memory_limit_mb)
                self.popen = subprocess.Popen(
                    list(argv),
                    stdin=stdin,
                    stdout=stdout,
                    stderr=stderr,
                    env=dict(env),
                    cwd=cwd,
                    creationflags=_CREATE_SUSPENDED | subprocess.CREATE_NO_WINDOW,
                )
                try:
                    self._adopt()
                except BaseException:
                    self.popen.kill()
                    self.popen.wait()
                    raise
                self._handles = stack.pop_all()

        def _configure(self, memory_limit_mb: int) -> None:
            limits = _ExtendedLimits()
            flags = _LIMIT_KILL_ON_JOB_CLOSE
            if memory_limit_mb > 0:
                flags |= _LIMIT_JOB_MEMORY
                limits.JobMemoryLimit = min(memory_limit_mb << 20, sys.maxsize)
            limits.BasicLimitInformation.LimitFlags = flags
            port = _CompletionPort(None, self._port)
            for kind, info in (
                (_EXTENDED_LIMIT_CLASS, limits),
                (_COMPLETION_PORT_CLASS, port),
            ):
                _check(
                    _set_job_info(
                        self._job, kind, ctypes.byref(info), ctypes.sizeof(info)
                    )
                )

        def _adopt(self) -> None:
            handle = _check(_open_process(_PROCESS_ACCESS, False, self.popen.pid))
            try:
                _check(_assign_process(self._job, handle))
                status = _resume_process(handle)
                if status != 0:
                    raise OSError(
                        f"cannot resume process: NTSTATUS {status & 0xFFFFFFFF:#x}"
                    )
            finally:
                _close_handle(handle)

        def _query(self, kind: int, info: _ExtendedLimits | _Accounting) -> None:
            _check(
                _query_job_info(
                    self._job, kind, ctypes.byref(info), ctypes.sizeof(info), None
                )
            )

        def _next_event(self, wait_ms: int) -> int | None:
            message = wintypes.DWORD()
            key = ctypes.c_size_t()
            pid = ctypes.c_void_p()
            if _next_message(
                self._port,
                ctypes.byref(message),
                ctypes.byref(key),
                ctypes.byref(pid),
                wait_ms,
            ):
                return message.value
            error = ctypes.get_last_error()
            if error != _WAIT_TIMEOUT:
                raise ctypes.WinError(error)
            return None

        def wait(
            self,
            timeout_seconds: float,
            *,
            abort: threading.Event | None = None,
        ) -> WaitResult:
            """Wait for exit, the deadline, abort, or the memory limit."""
            deadline = time.monotonic() + timeout_seconds
            while True:
                if abort is not None and abort.is_set():
                    return "aborted"
                exited = self.popen.poll() is not None
                left_ms = max(0, int((deadline - time.monotonic()) * 1000))
                event = self._next_event(0 if exited else min(_POLL_MS, left_ms))
                if event == _MSG_JOB_MEMORY_LIMIT:
                    return "memory_exceeded"
                if abort is not None and abort.is_set():
                    return "aborted"
                if exited and (event is None or left_ms == 0):
                    return "exited"
                if left_ms == 0:
                    return "timed_out"

        def peak_memory_mb(self) -> int:
            """Return the highest memory use of the whole tree in MB."""
            limits = _ExtendedLimits()
            self._query(_EXTENDED_LIMIT_CLASS, limits)
            return (limits.PeakJobMemoryUsed + (1 << 19)) >> 20

        def kill_tree(self) -> None:
            """End every process of the tree and return when none is left."""
            _check(_terminate_job(self._job, _KILLED_EXIT_CODE))
            deadline = time.monotonic() + _TEARDOWN_SECONDS
            accounting = _Accounting()
            while True:
                self._query(_ACCOUNTING_CLASS, accounting)
                if accounting.ActiveProcesses == 0:
                    break
                if time.monotonic() >= deadline:
                    raise OSError(
                        f"{accounting.ActiveProcesses} processes still run"
                        f" {_TEARDOWN_SECONDS:g}s after they were ended"
                    )
                time.sleep(0.01)
            self.popen.wait()

        def close(self) -> None:
            """End the tree and free the job; safe to call once after any state."""
            with self._handles:
                self.kill_tree()
