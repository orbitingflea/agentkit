from __future__ import annotations

from pathlib import Path, PureWindowsPath
from typing import Any

import pytest

from agentkit.agent import ConfigError, _mxc
from agentkit.agent._builtin import classify_error

_ERROR = '{"error":{"code":"backend_unavailable","message":"no backend"}}'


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
    ("text", "kind"),
    [
        (f"warning\n{_ERROR}", "sandbox_failed"),
        (f"the reply quoted {_ERROR}", None),
        ('{"error":{"code":"other"}}', None),
    ],
)
def test_classify_mxc_error(text: str, kind: str | None) -> None:
    assert classify_error(text) == kind
