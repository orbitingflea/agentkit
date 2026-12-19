"""Check that chat stays independent of the other agentkit modules."""

from __future__ import annotations

import ast
import re
import tomllib
from collections.abc import Iterator, Mapping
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
ALLOWED_IMPORTS = frozenset({"agentkit-chat"})
ALLOWED_NAMES = frozenset({"agentkit-chat", "agentkit-agent"})

FORBIDDEN_IMPORTS = FAMILY - ALLOWED_IMPORTS
FORBIDDEN_NAMES = FAMILY - ALLOWED_NAMES

SHIPPED_DIRS = ("src/agentkit/chat", "src/agentkit/assets/chat")

KNOWN_VIOLATIONS: dict[str, frozenset[str]] = {}

_NAME_PATTERN = re.compile(
    r"\b("
    + "|".join(name.replace("-", r"[-. ]") for name in sorted(FORBIDDEN_NAMES))
    + r")\b",
    re.IGNORECASE,
)
_DEP_NAME_PATTERN = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_IMPORT_CALL_NAMES = frozenset({"import_module", "__import__"})


def _is_skipped_path(path: Path) -> bool:
    return (
        "__pycache__" in path.parts
        or path.suffix in {".pyc", ".pyo"}
        or any(part.endswith(".egg-info") for part in path.parts)
    )


def _iter_shipped_files(repo_root: Path) -> Iterator[Path]:
    for dirname in SHIPPED_DIRS:
        base = repo_root / dirname
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and not _is_skipped_path(path):
                yield path


def _string_arg(call: ast.Call, pos: int, kw_name: str) -> str | None:
    node: ast.expr | None = call.args[pos] if len(call.args) > pos else None
    if node is None:
        for kw in call.keywords:
            if kw.arg == kw_name:
                node = kw.value
                break
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _dynamic_import_target(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Name):
        callee = func.id
    elif isinstance(func, ast.Attribute):
        callee = func.attr
    else:
        return None
    if callee not in _IMPORT_CALL_NAMES:
        return None
    target = _string_arg(call, 0, "name")
    if target is None:
        return None
    if target.startswith("."):
        return _string_arg(call, 1, "package")
    return target


def _root_pkg(name: str) -> str:
    return "-".join(name.split(".")[:2])


def _python_import_violations(source: str) -> set[str]:
    tree = ast.parse(source)
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = _root_pkg(alias.name)
                if top in FORBIDDEN_IMPORTS:
                    found.add(f"import:{top}")
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                if node.module == "agentkit":
                    for alias in node.names:
                        pkg = _root_pkg(f"agentkit.{alias.name}")
                        if pkg in FORBIDDEN_IMPORTS:
                            found.add(f"import:{pkg}")
                top = _root_pkg(node.module)
                if top in FORBIDDEN_IMPORTS:
                    found.add(f"import:{top}")
        elif isinstance(node, ast.Call):
            target = _dynamic_import_target(node)
            if target:
                top = _root_pkg(target)
                if top in FORBIDDEN_IMPORTS:
                    found.add(f"import:{top}")
    return found


def _pyproject_dep_violations(repo_root: Path) -> set[str]:
    pyproject = repo_root / "pyproject.toml"
    if not pyproject.is_file():
        return set()
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    project = data.get("project")
    if not isinstance(project, dict):
        return set()

    raw_deps: list[str] = []
    deps = project.get("dependencies")
    if isinstance(deps, list):
        raw_deps.extend(d for d in deps if isinstance(d, str))
    opt_deps = project.get("optional-dependencies")
    if isinstance(opt_deps, dict):
        for group in opt_deps.values():
            if isinstance(group, list):
                raw_deps.extend(d for d in group if isinstance(d, str))

    found: set[str] = set()
    for req in raw_deps:
        match = _DEP_NAME_PATTERN.match(req)
        if not match:
            continue
        pkg = re.sub(r"[-_.]+", "-", match.group(1)).lower()
        if pkg in FORBIDDEN_IMPORTS:
            found.add(f"dep:{pkg}")
    return found


def collect_violations(repo_root: Path) -> dict[str, frozenset[str]]:
    found: dict[str, set[str]] = {}

    def record(rel: str, items: set[str]) -> None:
        if items:
            found.setdefault(rel, set()).update(items)

    record("pyproject.toml", _pyproject_dep_violations(repo_root))

    src_dir = repo_root / "src/agentkit/chat"
    if src_dir.is_dir():
        for path in sorted(src_dir.rglob("*.py")):
            if _is_skipped_path(path):
                continue
            rel = path.relative_to(repo_root).as_posix()
            record(rel, _python_import_violations(path.read_text(encoding="utf-8")))

    for path in _iter_shipped_files(repo_root):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        names = {
            "name:" + re.sub(r"[. ]", "-", m.group(1).lower())
            for m in _NAME_PATTERN.finditer(text)
        }
        record(path.relative_to(repo_root).as_posix(), names)

    return {rel: frozenset(items) for rel, items in sorted(found.items())}


def assert_layering(
    repo_root: Path, known_violations: Mapping[str, frozenset[str]]
) -> None:
    actual = collect_violations(repo_root)
    expected = dict(known_violations)
    if actual == expected:
        return
    lines = ["Layering violations differ from KNOWN_VIOLATIONS:"]
    for rel in sorted(actual.keys() | expected.keys()):
        extra = sorted(actual.get(rel, frozenset()) - expected.get(rel, frozenset()))
        stale = sorted(expected.get(rel, frozenset()) - actual.get(rel, frozenset()))
        if extra:
            lines.append(f"  unexpected in {rel}: {', '.join(extra)}")
        if stale:
            lines.append(f"  stale allow-list in {rel}: {', '.join(stale)}")
    raise AssertionError("\n".join(lines))


def _write_file(root: Path, rel: str, content: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_repo_layering_boundaries() -> None:
    assert_layering(REPO_ROOT, KNOWN_VIOLATIONS)


def test_rejects_static_imports(tmp_path: Path) -> None:
    _write_file(
        tmp_path,
        "src/agentkit/chat/bad.py",
        "import agentkit.agent\nfrom agentkit.task.sub import Widget\n",
    )
    assert collect_violations(tmp_path) == {
        "src/agentkit/chat/bad.py": frozenset(
            {"import:agentkit-agent", "import:agentkit-task", "name:agentkit-task"}
        )
    }
    with pytest.raises(AssertionError, match="unexpected in src/agentkit/chat/bad.py"):
        assert_layering(tmp_path, {})


def test_rejects_dynamic_imports(tmp_path: Path) -> None:
    _write_file(
        tmp_path,
        "src/agentkit/chat/dyn.py",
        (
            "import importlib\n"
            'importlib.import_module("agentkit.helper.plugin")\n'
            '__import__("agentkit.memory")\n'
            'importlib.import_module(".x", package="agentkit.agent")\n'
        ),
    )
    assert collect_violations(tmp_path) == {
        "src/agentkit/chat/dyn.py": frozenset(
            {
                "import:agentkit-agent",
                "import:agentkit-helper",
                "import:agentkit-memory",
                "name:agentkit-helper",
                "name:agentkit-memory",
            }
        )
    }
    with pytest.raises(AssertionError, match="unexpected in src/agentkit/chat/dyn.py"):
        assert_layering(tmp_path, {})


def test_rejects_pyproject_family_dependencies(tmp_path: Path) -> None:
    _write_file(
        tmp_path,
        "pyproject.toml",
        (
            '[project]\nname = "agentkit-chat"\n'
            'dependencies = ["agentkit-agent>=0.1"]\n'
            "[project.optional-dependencies]\n"
            'extra = ["AgentKit-Task[cli]>=0.2"]\n'
        ),
    )
    assert collect_violations(tmp_path) == {
        "pyproject.toml": frozenset({"dep:agentkit-agent", "dep:agentkit-task"})
    }
    with pytest.raises(AssertionError, match="unexpected in pyproject.toml"):
        assert_layering(tmp_path, {})


def test_rejects_forbidden_name_mentions_and_allows_agentkit_text(
    tmp_path: Path,
) -> None:
    _write_file(tmp_path, "src/agentkit/chat/ok.py", 'CMD = ["agentkit", "run"]\n')
    assert_layering(tmp_path, {})

    _write_file(
        tmp_path,
        "src/agentkit/assets/chat/SKILL.md",
        "Coordinate with agentkit-review.\n",
    )
    assert collect_violations(tmp_path) == {
        "src/agentkit/assets/chat/SKILL.md": frozenset({"name:agentkit-review"})
    }
    with pytest.raises(
        AssertionError, match="unexpected in src/agentkit/assets/chat/SKILL.md"
    ):
        assert_layering(tmp_path, {})


def test_rejects_stale_allow_list_entries(tmp_path: Path) -> None:
    _write_file(tmp_path, "src/agentkit/chat/clean.py", "VALUE = 1\n")
    stale = {"src/agentkit/chat/stale.py": frozenset({"name:agentkit-task"})}
    with pytest.raises(
        AssertionError, match="stale allow-list in src/agentkit/chat/stale.py"
    ):
        assert_layering(tmp_path, stale)
