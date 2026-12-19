from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any

import pytest

from agentkit.agent import (
    DEFAULT_SANDBOX_CWD,
    ConfigError,
    SandboxWorkspace,
    build_mounts_map,
    validate_mounts,
)

P = PurePosixPath


def test_validate_mounts_resolves_and_freezes(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    mounts = validate_mounts({P("/code"): tmp_path / "link", P("/docs"): tmp_path})
    assert mounts[P("/code")] == (tmp_path / "real").resolve()
    frozen: Any = mounts
    with pytest.raises(TypeError):
        frozen[P("/x")] = tmp_path


@pytest.mark.parametrize(
    "target",
    ["/", "code", "//code", "/a/../b", "/a\0b", "/tmp/x", "/work", "/usr", "/home/u"],
)
def test_validate_mounts_rejects_bad_targets(tmp_path: Path, target: str) -> None:
    with pytest.raises(ConfigError):
        validate_mounts({P(target): tmp_path})


@pytest.mark.parametrize("host", ["missing", "a\0b", "str"])
def test_validate_mounts_rejects_bad_hosts(tmp_path: Path, host: str) -> None:
    value: Any = str(tmp_path) if host == "str" else tmp_path / host
    with pytest.raises(ConfigError):
        validate_mounts({P("/code"): value})


def test_validate_mounts_wraps_oserror_from_exists(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot check"):
        validate_mounts({P("/code"): tmp_path / ("x" * 5000)})


def test_validate_mounts_rejects_overlap_and_non_mapping(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="overlapping"):
        validate_mounts({P("/code"): tmp_path, P("/code/sub"): tmp_path})
    bad: Any = [(P("/code"), tmp_path)]
    with pytest.raises(ConfigError):
        validate_mounts(bad)
    bad_key: Any = {"/code": tmp_path}
    with pytest.raises(ConfigError):
        validate_mounts(bad_key)


def test_build_mounts_map_rejects_duplicates(tmp_path: Path) -> None:
    assert list(build_mounts_map([(P("/a"), tmp_path)])) == [P("/a")]
    with pytest.raises(ConfigError, match="duplicate"):
        build_mounts_map([(P("/a"), tmp_path), (P("/a"), tmp_path)])


def test_workspace_cwd_rules(tmp_path: Path) -> None:
    mounts = {P("/code"): tmp_path}
    assert SandboxWorkspace(mounts).cwd == DEFAULT_SANDBOX_CWD
    assert SandboxWorkspace(mounts, cwd=P("/code/sub")).cwd == P("/code/sub")
    for cwd in ("/elsewhere", "//code", "/code/../etc", "/code/\0"):
        with pytest.raises(ConfigError):
            SandboxWorkspace(mounts, cwd=P(cwd))
    bad: Any = "/code"
    with pytest.raises(ConfigError):
        SandboxWorkspace(mounts, cwd=bad)


@pytest.mark.parametrize(
    "overrides",
    [
        {"auth_files": "x"},
        {"auth_files": [Path("a\0b")]},
        {"auth_files": ["~/x"]},
        {"pass_env": "PATH"},
        {"pass_env": [""]},
        {"pass_env": ["A\0B"]},
        {"memory_limit_mb": -1},
        {"memory_limit_mb": 1},
        {"memory_limit_mb": 15},
        {"memory_limit_mb": True},
        {"memory_limit_mb": 1.5},
        {"scratch_dir": "/tmp"},
        {"scratch_dir": Path("a\0b")},
    ],
)
def test_workspace_rejects_bad_fields(
    tmp_path: Path, overrides: dict[str, Any]
) -> None:
    with pytest.raises(ConfigError):
        SandboxWorkspace({P("/code"): tmp_path}, **overrides)


def test_workspace_freezes_sequences(tmp_path: Path) -> None:
    auth = [Path("~/a")]
    workspace = SandboxWorkspace({}, auth_files=auth, pass_env=["PATH"])
    auth.append(Path("b"))
    assert workspace.auth_files == (Path("~/a"),)
    assert workspace.pass_env == ("PATH",)
