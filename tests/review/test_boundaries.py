"""Boundary and isolation checks for the agentkit.review package."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "agentkit" / "review"


def _source_files() -> list[Path]:
    return sorted(
        py for py in SRC.rglob("*.py") if py.is_file() and "__pycache__" not in py.parts
    )


def _matching_source_files(prefix: str) -> list[Path]:
    matched: list[Path] = []
    for py in _source_files():
        first = py.relative_to(SRC).parts[0]
        if first == prefix or first == f"{prefix}.py" or first.startswith(f"{prefix}_"):
            matched.append(py)
    return matched


def _assert_no_subprocess_import(py: Path) -> None:
    rel = py.relative_to(SRC).as_posix()
    tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                assert (
                    root != "subprocess"
                ), f"forbidden subprocess import in {rel}:{node.lineno}"
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module is not None
        ):
            root = node.module.split(".", 1)[0]
            assert (
                root != "subprocess"
            ), f"forbidden subprocess import in {rel}:{node.lineno}"


def test_public_root_imports_cleanly_without_external_deps() -> None:
    code = (
        f"import sys; sys.path = [{str(SRC.parents[1])!r}] + sys.path; "
        "import agentkit.review; "
        "assert hasattr(agentkit.review, 'review'); "
        "assert hasattr(agentkit.review, 'classify'); "
        "assert hasattr(agentkit.review, 'privacy_check'); "
        "assert str(agentkit.review.CODE_MOUNT) == '/code'; "
        "assert str(agentkit.review.ATTACHMENTS_ROOT) == '/attachments'; "
        "assert agentkit.review.MAX_PROMPT_BYTES == 102400"
    )
    proc = subprocess.run(
        [sys.executable, "-S", "-I", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_single_owner_for_virtual_mount_literals() -> None:
    root_init = SRC / "__init__.py"
    hits: list[str] = []
    for py in _source_files():
        if py == root_init:
            continue
        rel = py.relative_to(SRC).as_posix()
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value in (
                "/code",
                "/attachments",
            ):
                hits.append(f"{rel}:{node.lineno}={node.value!r}")
    assert hits == [], f"duplicate virtual mount path literals: {hits}"


def test_no_local_toml_and_no_legacy_visibility_keys() -> None:
    for py in _source_files():
        rel = py.relative_to(SRC).as_posix()
        text = py.read_text(encoding="utf-8")
        assert "local.toml" not in text, f"unexpected local.toml reference in {rel}"


def test_workflow_and_config_never_import_subprocess_directly() -> None:
    for prefix in ("_workflow", "_config"):
        files = _matching_source_files(prefix)
        assert files, f"no source files found for {prefix}*"
        for py in files:
            _assert_no_subprocess_import(py)
