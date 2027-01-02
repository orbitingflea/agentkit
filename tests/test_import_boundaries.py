"""Verify architectural dependency contracts configured for import-linter."""

from __future__ import annotations

import contextlib
import importlib
import io
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = REPO_ROOT / "pyproject.toml"
_KEPT_RE = re.compile(r"Contracts: ([1-9]\d*) kept, 0 broken\.")


def _load_importlinter() -> Any | None:
    try:
        configuration = importlib.import_module("importlinter.configuration")
        use_cases = importlib.import_module("importlinter.application.use_cases")
    except ModuleNotFoundError:
        return None
    configuration.configure()
    return use_cases


def _run_lint_imports(config_path: Path) -> tuple[bool, str]:
    use_cases = _load_importlinter()
    if use_cases is not None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            passed = bool(
                use_cases.lint_imports(
                    config_filename=str(config_path),
                    cache_dir=None,
                    is_debug_mode=True,
                    no_logo=True,
                )
            )
        return passed, buf.getvalue()
    executable = shutil.which("lint-imports")
    if executable is None:
        pytest.skip(
            "import-linter is not installed (install with pip install -e '.[dev]')"
        )
    assert executable is not None
    env = {
        **os.environ,
        "PYTHONPATH": (
            f"{REPO_ROOT / 'src'}{os.pathsep}{os.environ['PYTHONPATH']}"
            if os.environ.get("PYTHONPATH")
            else str(REPO_ROOT / "src")
        ),
    }
    proc = subprocess.run(
        [executable, "--no-cache", "--no-logo", str(config_path)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0, proc.stdout + proc.stderr


def test_import_linter_contracts_declared_in_pyproject() -> None:
    with PYPROJECT.open("rb") as handle:
        data = tomllib.load(handle)
    linter = data["tool"]["importlinter"]
    assert linter["root_package"] == "agentkit"
    contracts = linter["contracts"]
    assert len(contracts) >= 10
    names = [contract["name"] for contract in contracts]
    assert len(names) == len(set(names))


def test_import_linter_contracts_kept() -> None:
    with PYPROJECT.open("rb") as handle:
        expected_contracts = len(
            tomllib.load(handle)["tool"]["importlinter"]["contracts"]
        )
    passed, output = _run_lint_imports(PYPROJECT)
    assert passed, output
    assert "\nWarnings\n" not in output, output
    match = _KEPT_RE.search(output)
    assert match is not None, output
    assert int(match.group(1)) == expected_contracts, output


def test_import_linter_detects_violation(tmp_path: Path) -> None:
    broken = tmp_path / "broken.toml"
    broken.write_text(
        """\
[tool.importlinter]
root_package = "agentkit"

[[tool.importlinter.contracts]]
name = "Synthetic broken contract"
type = "forbidden"
source_modules = ["agentkit.task._store", "agentkit.review._config"]
forbidden_modules = ["agentkit.task._types", "agentkit.review._git"]
""",
        encoding="utf-8",
    )
    passed, output = _run_lint_imports(broken)
    assert not passed, output
    assert "BROKEN" in output, output
