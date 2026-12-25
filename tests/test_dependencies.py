"""Check the dependency direction of the packaged modules."""

import ast
import tomllib
from pathlib import Path

import pytest

import agentkit

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/agentkit"
MODULES = {"agent", "doc", "helper", "chat", "memory", "review", "store", "task"}


def targets(source: bytes) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level == 2:
                base = f"agentkit.{base}".rstrip(".")
            if base == "agentkit":
                names.update(f"agentkit.{alias.name}" for alias in node.names)
            else:
                names.add(base)
        elif isinstance(node, ast.Call):
            func = node.func
            call = getattr(func, "id", None) or getattr(func, "attr", None)
            if call in {"import_module", "__import__"}:
                args = [*node.args, *(kw.value for kw in node.keywords)]
                names.update(
                    arg.value
                    for arg in args
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                )
    return {
        name.split(".")[1] for name in names if name.startswith("agentkit.")
    } & MODULES


@pytest.mark.parametrize("module", sorted(MODULES))
def test_module_dependencies(module: str) -> None:
    directory = PACKAGE / module
    assert (directory / "__init__.py").is_file()
    for file in directory.rglob("*.py"):
        assert targets(file.read_bytes()) <= {module, "agent"}, file


def test_stdlib_core() -> None:
    with (ROOT / "pyproject.toml").open("rb") as file:
        project = tomllib.load(file)["project"]
    assert not project["dependencies"]
    assert set(project["scripts"]) == {"agentkit"}


def test_import_forms() -> None:
    assert targets(b"""import agentkit.agent as api
from agentkit import memory
from ..chat import x
from agentkit.doc import d
from agentkit.task import y
from agentkit.store import z
importlib.import_module("agentkit.helper")
__import__("agentkit.review._cli")
""") == MODULES


def test_native_and_python_versions_match() -> None:
    with (ROOT / "hooks-rs/Cargo.toml").open("rb") as file:
        native = tomllib.load(file)["workspace"]["package"]
    assert native["version"] == agentkit.__version__
