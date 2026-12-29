from __future__ import annotations

import json
from pathlib import Path, PureWindowsPath
from typing import Any

import pytest

from agentkit.agent import ConfigError, _mxc


def _error(message: str) -> bytes:
    error = {"code": "backend_error", "message": message}
    return json.dumps({"error": error}, separators=(",", ":")).encode()


def _request(cwd: str) -> dict[str, Any]:
    return _mxc.build_request(
        [r"C:\Program Files\a.exe", "-p", 'say "hi"'],
        env={"SYSTEMDRIVE": "C:", "A": "1"},
        cwd=PureWindowsPath(cwd),
        timeout_seconds=1.5,
        readwrite=[PureWindowsPath(r"C:\box\home")],
        readonly=[PureWindowsPath(r"D:\repo"), PureWindowsPath(r"D:\repo")],
    )


def test_request_grants_only_named_paths() -> None:
    request = _request(r"C:\box\work")
    assert request["process"] == {
        "commandLine": r'"C:\Program Files\a.exe" -p "say \"hi\""',
        "cwd": r"C:\box\work",
        "env": ["A=1", "SYSTEMDRIVE=C:"],
        "timeout": 1500,
    }
    assert request["filesystem"] == {
        "readwritePaths": [r"C:\box\home"],
        "readonlyPaths": [r"D:\repo"],
    }
    assert "filesystem" not in request["processContainer"]


def test_request_lists_the_root_of_another_drive() -> None:
    container = _request(r"D:\repo")["processContainer"]
    assert container["filesystem"] == {"enumeratePaths": ["D:\\"]}


def test_find_wxc_exec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_mxc.platform, "machine", lambda: "AMD64")
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("MXC_BIN_DIR", str(tmp_path))
    with pytest.raises(ConfigError, match="MXC_BIN_DIR"):
        _mxc.find_wxc_exec()
    program = tmp_path / "x64" / "wxc-exec.exe"
    program.parent.mkdir()
    program.touch()
    assert _mxc.find_wxc_exec() == str(program)


@pytest.mark.parametrize(
    ("stderr", "kind"),
    [
        (_error("no backend") + b"\r\nwarning", "failed"),
        (_error("script timed out after 900ms: stopped"), "timed_out"),
        (b"the reply quoted " + _error("no backend"), None),
        (b'{"error":{"code":"other","message":"x"}}', None),
        (b'{"error": broken', None),
    ],
)
def test_read_mxc_error(stderr: bytes, kind: str | None) -> None:
    assert _mxc.read_mxc_error(stderr) == kind
