from __future__ import annotations

import ctypes
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path

import pytest

from agentkit.agent._platform import find_program, split_command
from agentkit.agent._proc import ProcOutcome, run_process, spawn_process
from agentkit.agent._sandbox_windows import _private_box_dir

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="needs Windows")

_WRITE_LATER = (
    "import pathlib, sys, time; time.sleep(3); pathlib.Path(sys.argv[1]).touch()"
)
_START_CHILD = (
    "import subprocess, sys;"
    f" subprocess.Popen([sys.executable, '-c', {_WRITE_LATER!r}, sys.argv[1]])"
)


def _run(code: str, *args: str, timeout: float = 60, limit: int = 0) -> ProcOutcome:
    return run_process(
        [sys.executable, "-c", code, *args],
        stdin=b"input",
        env=os.environ,
        timeout_seconds=timeout,
        memory_limit_mb=limit,
    )


def test_run_passes_input_output_and_exit_code() -> None:
    outcome = _run("import sys; sys.stdout.write(sys.stdin.read()); sys.exit(3)")
    assert (outcome.returncode, outcome.stdout) == (3, b"input")
    assert not outcome.timed_out


def test_run_ends_children_that_outlive_the_program(tmp_path: Path) -> None:
    mark = tmp_path / "mark"
    assert _run(_START_CHILD, str(mark)).returncode == 0
    time.sleep(4)
    assert not mark.exists()


def test_run_ends_the_tree_at_the_deadline(tmp_path: Path) -> None:
    mark = tmp_path / "mark"
    code = f"{_START_CHILD}; import time; time.sleep(60)"
    assert _run(code, str(mark), timeout=1.5).timed_out
    time.sleep(4)
    assert not mark.exists()


def test_stop_ends_the_tree(tmp_path: Path) -> None:
    mark = tmp_path / "mark"
    code = f"{_START_CHILD}; sys.stdin.read(); import time; time.sleep(60)"
    process = spawn_process([sys.executable, "-c", code, str(mark)], env=os.environ)
    time.sleep(1)
    process.stop()
    time.sleep(4)
    assert not mark.exists()


def test_memory_limit_covers_the_whole_tree() -> None:
    hold = "import time; data = bytearray(150 << 20); time.sleep(20)"
    code = (
        "import subprocess, sys;"
        f" children = [subprocess.Popen([sys.executable, '-c', {hold!r}])"
        " for _ in range(3)];"
        " [child.wait() for child in children]"
    )
    outcome = _run(code, limit=300)
    assert outcome.memory_exceeded
    assert outcome.peak_memory_mb is not None


def test_split_command_uses_windows_quoting() -> None:
    assert split_command(r'"C:\a b\x.exe" C:\new\t --k "v w"') == [
        r"C:\a b\x.exe",
        r"C:\new\t",
        "--k",
        "v w",
    ]


def test_private_box_with_paths_over_the_windows_limit_is_removed(
    tmp_path: Path,
) -> None:
    with _private_box_dir(tmp_path) as box:
        deep = "\\\\?\\" + os.path.join(box, "a" * 100, "b" * 100)
        os.makedirs(deep)
        with open(os.path.join(deep, "c" * 100), "wb"):
            pass
    assert not box.exists()


def test_create_private_dir_blocks_inherited_permissions(tmp_path: Path) -> None:
    if sys.platform == "win32":
        from agentkit.agent._win32 import create_private_dir

        advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.LocalFree.argtypes = [wintypes.HANDLE]
        kernel32.LocalFree.restype = wintypes.HANDLE

        class _SecurityAttributes(ctypes.Structure):
            _fields_ = [
                ("nLength", wintypes.DWORD),
                ("lpSecurityDescriptor", ctypes.c_void_p),
                ("bInheritHandle", wintypes.BOOL),
            ]

        advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(wintypes.ULONG),
        ]
        advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = (
            wintypes.BOOL
        )
        advapi32.GetNamedSecurityInfoW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        advapi32.GetNamedSecurityInfoW.restype = wintypes.DWORD
        advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = [
            ctypes.c_void_p,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(wintypes.ULONG),
        ]
        advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.restype = (
            wintypes.BOOL
        )
        kernel32.CreateDirectoryW.argtypes = [
            wintypes.LPCWSTR,
            ctypes.POINTER(_SecurityAttributes),
        ]
        kernel32.CreateDirectoryW.restype = wintypes.BOOL

        def read_dacl_sddl(path: Path) -> str:
            sd = ctypes.c_void_p()
            err = advapi32.GetNamedSecurityInfoW(
                str(path), 1, 0x4, None, None, None, None, ctypes.byref(sd)
            )
            assert err == 0
            try:
                sddl_ptr = ctypes.c_void_p()
                ok = advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW(
                    sd, 1, 0x4, ctypes.byref(sddl_ptr), None
                )
                assert ok
                try:
                    assert sddl_ptr.value is not None
                    return ctypes.wstring_at(sddl_ptr.value)
                finally:
                    kernel32.LocalFree(sddl_ptr)
            finally:
                kernel32.LocalFree(sd)

        shared = tmp_path / "shared"
        sd = ctypes.c_void_p()
        assert advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;OW)(A;OICI;FA;;;WD)",
            1,
            ctypes.byref(sd),
            None,
        )
        try:
            attrs = _SecurityAttributes(
                ctypes.sizeof(_SecurityAttributes), sd.value, False
            )
            assert kernel32.CreateDirectoryW(str(shared), ctypes.byref(attrs))
        finally:
            kernel32.LocalFree(sd)

        private = shared / "box"
        create_private_dir(private)
        secret = private / "request.json"
        secret.write_text("{}", encoding="utf-8")

        parent_sddl = read_dacl_sddl(shared)
        private_sddl = read_dacl_sddl(private)
        secret_sddl = read_dacl_sddl(secret)

        assert ";;;WD)" in parent_sddl
        assert private_sddl.startswith("D:P")
        assert ";;;SY)" in private_sddl
        assert ";;;BA)" in private_sddl
        assert ";;;OW)" in private_sddl
        assert ";;;WD)" not in private_sddl
        assert ";;;WD)" not in secret_sddl

        with pytest.raises(FileExistsError):
            create_private_dir(private)


def test_find_program_resolves_windows_relative_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    cwd_exe = work / "tools" / "server.exe"
    cwd_exe.parent.mkdir(parents=True)
    cwd_exe.write_bytes(b"cwd")
    path_dir = tmp_path / "pathdir"
    path_exe = path_dir / "tools" / "server.exe"
    path_exe.parent.mkdir(parents=True)
    path_exe.write_bytes(b"path")
    monkeypatch.chdir(work)
    assert (
        find_program(r".\tools\server.exe", path=str(path_dir)) == r".\tools\server.exe"
    )
    cwd_exe.unlink()
    assert find_program(r".\tools\server.exe", path=str(path_dir)) is None
