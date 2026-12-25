"""Check the dependency direction of the packaged modules."""

import ast
import re
import tomllib
from pathlib import Path

import pytest

import agentkit

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/agentkit"
MODULES = {"agent", "helper", "chat", "memory", "review", "store", "task"}
WITHOUT_AGENT = {"chat", "task"}
FILES = {
    "helper": (
        "examples/helper.toml",
        "systemd/agentkit-helper-sweep.service",
        "systemd/agentkit-helper-sweep.timer",
    )
}
NAMED_ELSEWHERE = {
    "agent": {'CHAT_COMMAND = "agentkit chat"'},
    "memory": {
        f'agentkit_helper_control: str = "{control}"'
        for control in ("more_requests", "send_posts", "retry_batch")
    },
}
NAME = re.compile(
    r"(?<![a-z0-9])agentkit[-_. ](agent|chat|helper|memory|review|task)(?![a-z0-9])",
    re.IGNORECASE,
)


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


def allowed(module: str) -> set[str]:
    return {module} if module in WITHOUT_AGENT else {module, "agent"}


@pytest.mark.parametrize("module", sorted(MODULES))
def test_module_dependencies(module: str) -> None:
    directory = PACKAGE / module
    assert (directory / "__init__.py").is_file()
    for file in directory.rglob("*.py"):
        assert targets(file.read_bytes()) <= allowed(module), file


@pytest.mark.parametrize("module", sorted(MODULES))
def test_module_files_name_no_other_module(module: str) -> None:
    files = [ROOT / file for file in FILES.get(module, ())]
    for directory in (PACKAGE / module, PACKAGE / "assets" / module):
        files += directory.rglob("*")
    files += (ROOT / "hooks-rs" / module).rglob("*")
    assert {
        line.strip()
        for file in files
        if file.is_file() and "__pycache__" not in file.parts
        for line in file.read_text("utf-8", errors="replace").splitlines()
        for name in NAME.findall(line)
        if name.lower() not in allowed(module)
    } == NAMED_ELSEWHERE.get(module, set())


def test_task_reads_no_thread_id() -> None:
    for file in (PACKAGE / "task").rglob("*.py"):
        assert "T3CODE_THREAD_ID" not in file.read_text("utf-8"), file


def test_stdlib_core() -> None:
    with (ROOT / "pyproject.toml").open("rb") as file:
        project = tomllib.load(file)["project"]
    assert not project["dependencies"]
    assert set(project["scripts"]) == {"agentkit"}


def test_native_and_python_versions_match() -> None:
    with (ROOT / "hooks-rs/Cargo.toml").open("rb") as file:
        native = tomllib.load(file)["workspace"]["package"]
    assert native["version"] == agentkit.__version__
