"""Layering boundary checks for the agentkit-review package."""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

import pytest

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

KNOWN_VIOLATIONS: dict[str, frozenset[str]] = {}

_PEP508_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_FORBIDDEN_NAME_RE = (
    re.compile(
        r"\b("
        + "|".join(n.replace("-", r"[-. ]") for n in sorted(FORBIDDEN_NAMES))
        + r")\b",
        re.IGNORECASE,
    )
    if FORBIDDEN_NAMES
    else None
)


def _is_skipped(rel: Path) -> bool:
    return any(
        part in SKIP_DIR_NAMES or part.endswith(".egg-info") for part in rel.parts
    )


def _root_pkg(name: str) -> str:
    return "-".join(name.split(".")[:2])


def _normalize_pkg(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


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


def _scan_python_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    hits: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                pkg = _root_pkg(alias.name)
                if pkg in FORBIDDEN_IMPORTS:
                    hits.add(f"import:{pkg}")
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                if node.module == "agentkit":
                    for alias in node.names:
                        pkg = _root_pkg(f"agentkit.{alias.name}")
                        if pkg in FORBIDDEN_IMPORTS:
                            hits.add(f"import:{pkg}")
                pkg = _root_pkg(node.module)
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


def _scan_pyproject_deps(pyproject: Path) -> set[str]:
    if not pyproject.is_file():
        return set()
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    project = data.get("project")
    if not isinstance(project, dict):
        return set()

    specs: list[str] = []
    deps = project.get("dependencies")
    if isinstance(deps, list):
        specs.extend(item for item in deps if isinstance(item, str))
    opt_deps = project.get("optional-dependencies")
    if isinstance(opt_deps, dict):
        for group in opt_deps.values():
            if isinstance(group, list):
                specs.extend(item for item in group if isinstance(item, str))

    hits: set[str] = set()
    for spec in specs:
        match = _PEP508_NAME_RE.match(spec)
        if not match:
            continue
        pkg = _normalize_pkg(match.group(1))
        if pkg in FORBIDDEN_IMPORTS:
            hits.add(f"dep:{pkg}")
    return hits


def _scan_shipped_names(file_path: Path) -> set[str]:
    if _FORBIDDEN_NAME_RE is None or file_path.suffix in {".pyc", ".pyo"}:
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
            record(rel.as_posix(), _scan_python_imports(py_file))

    record("pyproject.toml", _scan_pyproject_deps(repo_root / "pyproject.toml"))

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


def assert_layering(
    repo_root: Path, known_violations: dict[str, frozenset[str]]
) -> None:
    actual = collect_violations(repo_root)
    if actual == known_violations:
        return

    unexpected = {
        path: sorted(hits - known_violations.get(path, frozenset()))
        for path, hits in actual.items()
        if hits - known_violations.get(path, frozenset())
    }
    stale = {
        path: sorted(hits - actual.get(path, frozenset()))
        for path, hits in known_violations.items()
        if path not in actual or hits - actual.get(path, frozenset())
    }
    parts: list[str] = []
    if unexpected:
        parts.append(f"unexpected layering violations: {unexpected}")
    if stale:
        parts.append(f"stale KNOWN_VIOLATIONS entries: {stale}")
    assert actual == known_violations, "; ".join(parts)


def test_repo_layering() -> None:
    assert_layering(REPO_ROOT, KNOWN_VIOLATIONS)


def test_rejects_static_import(tmp_path: Path) -> None:
    bad = tmp_path / "src/agentkit/review" / "bad.py"
    bad.parent.mkdir(parents=True)
    bad.write_text(
        "import agentkit.task\nfrom agentkit.chat.api import ping\n", encoding="utf-8"
    )

    violations = collect_violations(tmp_path)
    assert {"import:agentkit-task", "import:agentkit-chat"} <= violations[
        "src/agentkit/review/bad.py"
    ]
    with pytest.raises(AssertionError, match="unexpected layering violations"):
        assert_layering(tmp_path, {})


def test_rejects_dynamic_imports(tmp_path: Path) -> None:
    dyn = tmp_path / "src/agentkit/review" / "dyn.py"
    dyn.parent.mkdir(parents=True)
    dyn.write_text(
        "import importlib\n"
        'importlib.import_module("agentkit.helper.loader")\n'
        '__import__("agentkit.memory.store")\n',
        encoding="utf-8",
    )

    violations = collect_violations(tmp_path)
    assert {"import:agentkit-helper", "import:agentkit-memory"} <= violations[
        "src/agentkit/review/dyn.py"
    ]
    with pytest.raises(AssertionError, match="unexpected layering violations"):
        assert_layering(tmp_path, {})


def test_rejects_pyproject_dependency(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[project]\n"
        'name = "agentkit-review"\n'
        'dependencies = ["agentkit>=0.1", "agentkit-task>=0.1"]\n'
        "[project.optional-dependencies]\n"
        'extra = ["AgentKit-Helper @ git+https://example.com/agentkit.helper.git"]\n',
        encoding="utf-8",
    )

    violations = collect_violations(tmp_path)
    assert violations == {
        "pyproject.toml": frozenset({"dep:agentkit-task", "dep:agentkit-helper"})
    }
    with pytest.raises(AssertionError, match="unexpected layering violations"):
        assert_layering(tmp_path, {})


def test_rejects_forbidden_name_in_shipped_files(tmp_path: Path) -> None:
    skill = tmp_path / "src/agentkit/assets/review" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text(
        "Uses agentkit and agentkit-review. Do not call agentkit-task. Ignore myagentkit-chatx.\n",
        encoding="utf-8",
    )

    violations = collect_violations(tmp_path)
    assert violations == {
        "src/agentkit/assets/review/SKILL.md": frozenset({"name:agentkit-task"})
    }
    with pytest.raises(AssertionError, match="unexpected layering violations"):
        assert_layering(tmp_path, {})


def test_rejects_stale_allowlist_entry(tmp_path: Path) -> None:
    ok = tmp_path / "src/agentkit/review" / "ok.py"
    ok.parent.mkdir(parents=True)
    ok.write_text("import agentkit.agent\n", encoding="utf-8")

    with pytest.raises(AssertionError, match="stale KNOWN_VIOLATIONS entries"):
        assert_layering(
            tmp_path,
            {"src/agentkit/review/ok.py": frozenset({"name:agentkit-task"})},
        )
