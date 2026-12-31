"""Check the dependency direction of the packaged modules."""

import ast
import re
import tomllib
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path

import pytest

import agentkit

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/agentkit"
MODULES = {
    "agent",
    "chat",
    "doc",
    "helper",
    "issue",
    "memory",
    "review",
    "store",
    "task",
}
WITHOUT_AGENT = {"chat", "issue", "task"}
EXTRA_FILES = {
    "agent": ("src/agentkit/_sync", "docs/agent.md"),
    "helper": (
        "examples/helper.toml",
        "systemd/agentkit-helper-sweep.service",
        "systemd/agentkit-helper-sweep.timer",
    ),
}
NAMED_ELSEWHERE = {
    "agent": {'CHAT_COMMAND = "agentkit chat"'},
    "doc": {
        "- When moving memory into pages, decide per fact, not per topic. If a fact belongs on a page, update the page if needed, confirm the page states it, then remove it with `agentkit memory move <id> --to <page>` (pass `--keep-body`, `--keep-summary`, and `--keep-keywords` if anything else remains). Leave other facts and workflow rules in memory.",
        'ORGANIZER_ENV_VAR = "AGENTKIT_MEMORY_ORGANIZER"',
        "Current-state pages keep only verified sourced claims that add information beyond current code and never contradict it; before deleting unsourced claims, look up their source with `agentkit memory` or `agentkit view <id>`, never by scanning raw archives, and reconcile overlapping facts with `agentkit memory` if enabled. Historical `Record` pages stay intact except for factual errors or deprecation. Finish by passing `${check_cmd}`, committing explicit paths, and running `${mark_visited_cmd}`.",
    },
    "issue": {'help="Token file written by `agentkit store token issue`.",'},
    "memory": {
        f'agentkit_helper_control: str = "{control}"'
        for control in ("more_requests", "send_posts", "retry_batch")
    }
    | {
        '"AGENTKIT_STORE_CONFIG",',
        "Token file written by `agentkit store token issue`.",
    },
}
NAME = re.compile(
    rf"(?<![a-z0-9])agentkit[-_. ]({'|'.join(sorted(MODULES))})(?![a-z0-9])",
    re.IGNORECASE,
)


def targets(file: Path) -> set[str]:
    package = ".".join(file.relative_to(PACKAGE.parent).parent.parts)
    names = set()
    for node in ast.walk(ast.parse(file.read_bytes())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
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
        assert targets(file) <= allowed(module), file


def lines(module: str) -> Iterator[str]:
    package = ("", "assets/", "templates/")
    own = (f"src/agentkit/{part}{module}" for part in package)
    for path in (*own, f"hooks-rs/{module}", *EXTRA_FILES.get(module, ())):
        for file in (ROOT / path, *(ROOT / path).rglob("*")):
            if file.is_file() and not {"__pycache__", "node_modules"} & {*file.parts}:
                yield from file.read_text("utf-8", errors="replace").splitlines()


@pytest.mark.parametrize("module", sorted(MODULES))
def test_module_files_name_no_other_module(module: str) -> None:
    assert {
        line.strip()
        for line in lines(module)
        for name in NAME.findall(line)
        if name.lower() not in allowed(module)
    } == NAMED_ELSEWHERE.get(module, set())


def test_task_files_do_not_name_the_thread_variable() -> None:
    assert [line for line in lines("task") if "T3CODE_THREAD_ID" in line.upper()] == []


def test_stdlib_core() -> None:
    with (ROOT / "pyproject.toml").open("rb") as file:
        project = tomllib.load(file)["project"]
    assert not project["dependencies"]


def test_native_and_python_versions_match() -> None:
    with (ROOT / "hooks-rs/Cargo.toml").open("rb") as file:
        native = tomllib.load(file)["workspace"]["package"]
    assert native["version"] == agentkit.__version__
