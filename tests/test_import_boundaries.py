"""Verify architectural dependency contracts configured for import-linter."""

from __future__ import annotations

import ast
import contextlib
import io
import re
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = REPO_ROOT / "pyproject.toml"
REVIEW_ROOT = REPO_ROOT / "src" / "agentkit" / "review"
_KEPT_RE = re.compile(r"Contracts: ([1-9]\d*) kept, 0 broken\.")


def _run_lint_imports(config_path: Path) -> tuple[bool, str]:
    reason = "import-linter is not installed (install with pip install -e '.[dev]')"
    configuration = pytest.importorskip("importlinter.configuration", reason=reason)
    use_cases = pytest.importorskip("importlinter.application.use_cases", reason=reason)
    configuration.configure()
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


def _resolve_import_from(module_parts: tuple[str, ...], node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    keep = max(0, len(module_parts) - node.level)
    base = module_parts[:keep]
    if node.module:
        return ".".join((*base, node.module))
    return ".".join(base)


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


def test_import_linter_detects_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = tmp_path / "synthetic_arch_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "upper.py").write_text("VALUE = 1\n", encoding="utf-8")
    (pkg / "lower.py").write_text(
        "from synthetic_arch_pkg.upper import VALUE\n", encoding="utf-8"
    )
    broken = tmp_path / "broken.toml"
    broken.write_text(
        """\
[tool.importlinter]
root_package = "synthetic_arch_pkg"

[[tool.importlinter.contracts]]
name = "Synthetic layer order"
type = "layers"
containers = ["synthetic_arch_pkg"]
layers = ["upper", "lower"]
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    passed, output = _run_lint_imports(broken)
    assert not passed, output
    assert "BROKEN" in output, output


def test_review_internal_modules_do_not_import_facade_entrypoints() -> None:
    init_tree = ast.parse((REVIEW_ROOT / "__init__.py").read_text(encoding="utf-8"))
    entrypoints = {
        node.name
        for node in init_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
    }
    assert entrypoints

    violations: list[str] = []
    for py in sorted(REVIEW_ROOT.rglob("*.py")):
        if "__pycache__" in py.parts:
            continue
        rel = py.relative_to(REVIEW_ROOT).as_posix()
        if rel in ("__init__.py", "_cli.py"):
            continue
        parts = (
            "agentkit",
            "review",
            *py.relative_to(REVIEW_ROOT).with_suffix("").parts,
        )
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "agentkit.review":
                        violations.append(
                            f"{rel}:{node.lineno}: import agentkit.review"
                        )
            elif isinstance(node, ast.ImportFrom):
                target = _resolve_import_from(parts, node)
                if target == "agentkit":
                    for alias in node.names:
                        if alias.name == "review":
                            violations.append(
                                f"{rel}:{node.lineno}: from agentkit import review"
                            )
                elif target == "agentkit.review":
                    for alias in node.names:
                        if alias.name == "*" or alias.name in entrypoints:
                            violations.append(
                                f"{rel}:{node.lineno}: from agentkit.review import {alias.name}"
                            )
    assert violations == [], violations
