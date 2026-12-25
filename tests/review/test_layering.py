"""Layering boundary checks for the agentkit-review package."""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

FAMILY = frozenset(
    {
        "agentkit-agent",
        "agentkit-helper",
        "agentkit-task",
        "agentkit-chat",
        "agentkit-memory",
        "agentkit-review",
    }
)
ALLOWED_IMPORTS = frozenset({"agentkit-review", "agentkit-agent"})
ALLOWED_NAMES = frozenset({"agentkit-review", "agentkit-agent"})

FORBIDDEN_IMPORTS = FAMILY - ALLOWED_IMPORTS
FORBIDDEN_NAMES = FAMILY - ALLOWED_NAMES

SHIPPED_DIRS = ("src/agentkit/review", "src/agentkit/assets/review")
SKIP_DIR_NAMES = frozenset({"__pycache__", ".git"})

_FORBIDDEN_NAME_RE = re.compile(
    r"\b("
    + "|".join(n.replace("-", r"[-. ]") for n in sorted(FORBIDDEN_NAMES))
    + r")\b",
    re.IGNORECASE,
)


def _is_skipped(rel: Path) -> bool:
    return any(
        part in SKIP_DIR_NAMES or part.endswith(".egg-info") for part in rel.parts
    )


def _root_pkg(name: str) -> str:
    return "-".join(name.split(".")[:2])


def _string_call_args(call: ast.Call, kw_names: tuple[str, ...]) -> list[str]:
    values: list[str] = []
    for arg in call.args[: len(kw_names)]:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            values.append(arg.value)
    for kw in call.keywords:
        if (
            kw.arg in kw_names
            and isinstance(kw.value, ast.Constant)
            and isinstance(kw.value.value, str)
        ):
            values.append(kw.value.value)
    return values


def _module_package_parts(py_file: Path, repo_root: Path) -> tuple[str, ...]:
    return py_file.relative_to(repo_root / "src").parts[:-1]


def _resolve_relative_targets(
    pkg_parts: tuple[str, ...], level: int, module: str | None, names: list[ast.alias]
) -> list[str]:
    up = level - 1
    if up > len(pkg_parts):
        return []
    base = pkg_parts[: len(pkg_parts) - up] if up else pkg_parts
    if module:
        return [".".join((*base, module))]
    return [".".join((*base, alias.name)) for alias in names]


def _scan_python_imports(py_file: Path, repo_root: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    pkg_parts = _module_package_parts(py_file, repo_root)
    hits: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                pkg = _root_pkg(alias.name)
                if pkg in FORBIDDEN_IMPORTS:
                    hits.add(f"import:{pkg}")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                targets = _resolve_relative_targets(
                    pkg_parts, node.level, node.module, node.names
                )
            elif node.module == "agentkit":
                targets = [f"agentkit.{alias.name}" for alias in node.names]
            elif node.module:
                targets = [node.module]
            else:
                targets = []
            for target in targets:
                pkg = _root_pkg(target)
                if pkg in FORBIDDEN_IMPORTS:
                    hits.add(f"import:{pkg}")
        elif isinstance(node, ast.Call):
            func = node.func
            callee = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr if isinstance(func, ast.Attribute) else None
            )
            if callee == "import_module":
                for raw in _string_call_args(node, ("name", "package")):
                    pkg = _root_pkg(raw)
                    if pkg in FORBIDDEN_IMPORTS:
                        hits.add(f"import:{pkg}")
            elif callee == "__import__":
                for raw in _string_call_args(node, ("name",)):
                    pkg = _root_pkg(raw)
                    if pkg in FORBIDDEN_IMPORTS:
                        hits.add(f"import:{pkg}")
    return hits


def _scan_shipped_names(file_path: Path) -> set[str]:
    if file_path.suffix in {".pyc", ".pyo"}:
        return set()
    try:
        text = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return set()
    return {
        "name:" + re.sub(r"[. ]", "-", match.lower())
        for match in _FORBIDDEN_NAME_RE.findall(text)
    }


def collect_violations(repo_root: Path) -> dict[str, frozenset[str]]:
    found: dict[str, set[str]] = {}

    def record(rel_path: str, hits: set[str]) -> None:
        if hits:
            found.setdefault(rel_path, set()).update(hits)

    src_dir = repo_root / "src/agentkit/review"
    if src_dir.is_dir():
        for py_file in sorted(src_dir.rglob("*.py")):
            if not py_file.is_file():
                continue
            rel = py_file.relative_to(repo_root)
            if _is_skipped(rel):
                continue
            record(rel.as_posix(), _scan_python_imports(py_file, repo_root))

    for dirname in SHIPPED_DIRS:
        base = repo_root / dirname
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(repo_root)
            if _is_skipped(rel):
                continue
            record(rel.as_posix(), _scan_shipped_names(path))

    return {path: frozenset(hits) for path, hits in sorted(found.items())}


def test_repo_layering() -> None:
    assert collect_violations(REPO_ROOT) == {}


def test_rejects_static_and_relative_imports(tmp_path: Path) -> None:
    bad = tmp_path / "src/agentkit/review/sub/bad.py"
    bad.parent.mkdir(parents=True)
    bad.write_text(
        "import agentkit.task\n"
        "from agentkit.chat.api import ping\n"
        "from ...memory import store\n"
        "from ... import helper\n",
        encoding="utf-8",
    )

    assert {
        "import:agentkit-task",
        "import:agentkit-chat",
        "import:agentkit-memory",
        "import:agentkit-helper",
    } <= collect_violations(tmp_path)["src/agentkit/review/sub/bad.py"]


def test_rejects_dynamic_imports(tmp_path: Path) -> None:
    dyn = tmp_path / "src/agentkit/review" / "dyn.py"
    dyn.parent.mkdir(parents=True)
    dyn.write_text(
        "import importlib\n"
        'importlib.import_module("agentkit.helper.loader")\n'
        '__import__("agentkit.memory.store")\n',
        encoding="utf-8",
    )

    assert {"import:agentkit-helper", "import:agentkit-memory"} <= collect_violations(
        tmp_path
    )["src/agentkit/review/dyn.py"]


def test_rejects_forbidden_name_in_shipped_files(tmp_path: Path) -> None:
    skill = tmp_path / "src/agentkit/assets/review" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text(
        "Uses agentkit and agentkit-review. Do not call agentkit-task. Ignore myagentkit-chatx.\n",
        encoding="utf-8",
    )

    assert collect_violations(tmp_path) == {
        "src/agentkit/assets/review/SKILL.md": frozenset({"name:agentkit-task"})
    }
