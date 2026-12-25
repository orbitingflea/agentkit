from __future__ import annotations

import ast
import json
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

FAMILY = frozenset(
    {
        "agentkit",
        "agentkit-helper",
        "agentkit-task",
        "agentkit-chat",
        "agentkit-memory",
        "agentkit-review",
    }
)
ALLOWED_IMPORTS = frozenset({"agentkit"})
ALLOWED_NAMES = frozenset({"agentkit"})
KNOWN_VIOLATIONS: dict[str, frozenset[str]] = {
    "src/agentkit/agent/_view_chat.py": frozenset({"name:agentkit-chat"}),
}

SHIPPED_DIRS = ("src", "abstract", "hooks", "hooks-rs", "sync", "skills")
SHIPPED_FILES = ("README.md",)
SKIP_DIRS = frozenset(
    {"__pycache__", "node_modules", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
)
SKIP_DIR_SUFFIXES = (".egg-info", ".dist-info")
TEST_ONLY_DIRS = frozenset({"hooks", "sync"})

_DEP_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def _is_skipped(rel: Path) -> bool:
    if rel.parts[:2] == ("hooks-rs", "target"):
        return True
    if any(part in SKIP_DIRS or part.endswith(SKIP_DIR_SUFFIXES) for part in rel.parts):
        return True
    return bool(
        rel.parts and rel.parts[0] in TEST_ONLY_DIRS and rel.name.endswith(".test.ts")
    )


def _dynamic_import_targets(node: ast.Call) -> list[str]:
    func = node.func
    if isinstance(func, ast.Name):
        name = func.id
    elif isinstance(func, ast.Attribute):
        name = func.attr
    else:
        return []
    if name not in {"import_module", "__import__"}:
        return []
    exprs: list[ast.expr] = []
    if node.args:
        exprs.append(node.args[0])
    if name == "import_module" and len(node.args) >= 2:
        exprs.append(node.args[1])
    for kw in node.keywords:
        if kw.arg == "name" or (name == "import_module" and kw.arg == "package"):
            exprs.append(kw.value)
    return [
        expr.value
        for expr in exprs
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str)
    ]


def _scan_ast(root: Path, forbidden: frozenset[str]) -> dict[str, set[str]]:
    src_dir = root / "src"
    if not src_dir.is_dir():
        return {}
    violations: dict[str, set[str]] = {}
    if root == REPO_ROOT:
        src_dir = src_dir / "agentkit/agent"
    for path in sorted(src_dir.rglob("*.py")):
        rel = path.relative_to(root)
        if _is_skipped(rel):
            continue
        tree = ast.parse(path.read_bytes(), filename=str(path))
        found: set[str] = set()
        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    targets = [node.module]
            elif isinstance(node, ast.Call):
                targets = _dynamic_import_targets(node)
            for target in targets:
                pkg = target.replace("agentkit.", "agentkit-", 1).split(".", 1)[0]
                if pkg in forbidden:
                    found.add(f"import:{pkg}")
        if found:
            violations[rel.as_posix()] = found
    return violations


def _dep_name(spec: str) -> str | None:
    match = _DEP_NAME_RE.match(spec)
    if match is None:
        return None
    return re.sub(r"[-_.]+", "-", match.group(1)).lower()


def _scan_pyproject(root: Path, forbidden: frozenset[str]) -> dict[str, set[str]]:
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return {}
    data = tomllib.loads(pyproject.read_text("utf-8"))
    specs: list[str] = []
    project = data.get("project")
    if isinstance(project, dict):
        deps = project.get("dependencies")
        if isinstance(deps, list):
            specs.extend(item for item in deps if isinstance(item, str))
        opt = project.get("optional-dependencies")
        if isinstance(opt, dict):
            for group in opt.values():
                if isinstance(group, list):
                    specs.extend(item for item in group if isinstance(item, str))
    build_sys = data.get("build-system")
    if isinstance(build_sys, dict):
        requires = build_sys.get("requires")
        if isinstance(requires, list):
            specs.extend(item for item in requires if isinstance(item, str))
    dep_groups = data.get("dependency-groups")
    if isinstance(dep_groups, dict):
        for group in dep_groups.values():
            if isinstance(group, list):
                specs.extend(item for item in group if isinstance(item, str))
    hits = {
        f"dep:{name}"
        for spec in specs
        if (name := _dep_name(spec)) is not None and name in forbidden
    }
    return {"pyproject.toml": hits} if hits else {}


def _scan_package_json(root: Path, forbidden: frozenset[str]) -> dict[str, set[str]]:
    pkg_json = root / "package.json"
    if not pkg_json.is_file():
        return {}
    data = json.loads(pkg_json.read_text("utf-8"))
    if not isinstance(data, dict):
        return {}
    hits: set[str] = set()
    for section in (
        "dependencies",
        "devDependencies",
        "optionalDependencies",
        "peerDependencies",
    ):
        deps = data.get(section)
        if isinstance(deps, dict):
            for raw_name, raw_spec in deps.items():
                candidates: list[str] = []
                if isinstance(raw_name, str):
                    candidates.append(raw_name)
                if isinstance(raw_spec, str) and raw_spec.startswith("npm:"):
                    target = raw_spec[4:]
                    if target.startswith("@"):
                        slash = target.find("/")
                        if slash != -1:
                            at = target.find("@", slash + 1)
                            target = target if at == -1 else target[:at]
                    else:
                        target = target.split("@", 1)[0]
                    candidates.append(target)
                for candidate in candidates:
                    bare = candidate.rsplit("/", 1)[-1]
                    name = _dep_name(bare)
                    if name is not None and name in forbidden:
                        hits.add(f"dep:{name}")
    return {"package.json": hits} if hits else {}


def _scan_cargo_dep_table(
    table: object, forbidden: frozenset[str], hits: set[str]
) -> None:
    if not isinstance(table, dict):
        return
    for raw_name, raw_spec in table.items():
        candidates: list[str] = []
        if isinstance(raw_name, str):
            candidates.append(raw_name)
        if isinstance(raw_spec, dict):
            pkg = raw_spec.get("package")
            if isinstance(pkg, str):
                candidates.append(pkg)
        for candidate in candidates:
            name = _dep_name(candidate)
            if name is not None and name in forbidden:
                hits.add(f"dep:{name}")


def _scan_cargo_toml(
    root: Path, forbidden: frozenset[str], manifest: str = "hooks-rs/Cargo.toml"
) -> dict[str, set[str]]:
    cargo_toml = root / manifest
    if not cargo_toml.is_file():
        return {}
    data = tomllib.loads(cargo_toml.read_text("utf-8"))
    if not isinstance(data, dict):
        return {}
    hits: set[str] = set()
    dep_sections = ("dependencies", "dev-dependencies", "build-dependencies")
    for section in dep_sections:
        _scan_cargo_dep_table(data.get(section), forbidden, hits)
    workspace = data.get("workspace")
    if isinstance(workspace, dict):
        _scan_cargo_dep_table(workspace.get("dependencies"), forbidden, hits)
    target = data.get("target")
    if isinstance(target, dict):
        for cfg_table in target.values():
            if isinstance(cfg_table, dict):
                for section in dep_sections:
                    _scan_cargo_dep_table(cfg_table.get(section), forbidden, hits)
    return {"hooks-rs/Cargo.toml": hits} if hits else {}


def _scan_names(root: Path, forbidden: frozenset[str]) -> dict[str, set[str]]:
    if not forbidden:
        return {}
    pattern = re.compile(
        r"(?<![A-Za-z0-9])("
        + "|".join(sorted(re.escape(name) for name in forbidden))
        + r")(?![A-Za-z0-9])",
        re.IGNORECASE,
    )
    violations: dict[str, set[str]] = {}
    candidates: list[Path] = []
    directories = (
        (
            "src/agentkit/agent",
            "src/agentkit/_sync",
            "src/agentkit/assets/agent",
            "hooks-rs/agent",
        )
        if root == REPO_ROOT
        else SHIPPED_DIRS
    )
    for dirname in directories:
        base = root / dirname
        if base.is_dir():
            candidates.extend(sorted(base.rglob("*")))
    for filename in (("docs/agent.md",) if root == REPO_ROOT else SHIPPED_FILES):
        file_path = root / filename
        if file_path.is_file():
            candidates.append(file_path)
    for path in candidates:
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if _is_skipped(rel):
            continue
        raw = path.read_bytes()
        if b"\x00" in raw:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        text = re.sub(
            r"agentkit[ _](?=chat|review|helper|memory|task)",
            "agentkit-",
            text,
            flags=re.IGNORECASE,
        )
        found = {f"name:{m.group(1).lower()}" for m in pattern.finditer(text)}
        if found:
            violations[rel.as_posix()] = found
    return violations


def collect_violations(
    root: Path,
    *,
    allowed_imports: frozenset[str] = ALLOWED_IMPORTS,
    allowed_names: frozenset[str] = ALLOWED_NAMES,
) -> dict[str, frozenset[str]]:
    forbidden_imports = FAMILY - allowed_imports
    forbidden_names = FAMILY - allowed_names
    merged: dict[str, set[str]] = {}
    for part in (
        _scan_ast(root, forbidden_imports),
        _scan_pyproject(root, forbidden_imports),
        _scan_package_json(root, forbidden_imports),
        _scan_cargo_toml(root, forbidden_imports),
        _scan_names(root, forbidden_names),
    ):
        for rel, items in part.items():
            merged.setdefault(rel, set()).update(items)
    return {rel: frozenset(items) for rel, items in sorted(merged.items())}


def assert_layering(
    root: Path,
    known: Mapping[str, frozenset[str]] = KNOWN_VIOLATIONS,
) -> None:
    actual = collect_violations(root)
    expected = dict(known)
    if actual == expected:
        return
    unexpected = {
        k: sorted(actual[k] - expected.get(k, frozenset()))
        for k in sorted(actual)
        if actual[k] - expected.get(k, frozenset())
    }
    stale = {
        k: sorted(expected[k] - actual.get(k, frozenset()))
        for k in sorted(expected)
        if k not in actual or (expected[k] - actual[k])
    }
    parts: list[str] = []
    if unexpected:
        parts.append(f"unexpected layering violations: {unexpected}")
    if stale:
        parts.append(f"stale KNOWN_VIOLATIONS entries: {stale}")
    raise AssertionError("; ".join(parts))


def test_repo_layering() -> None:
    assert (REPO_ROOT / "pyproject.toml").is_file()
    assert (REPO_ROOT / "src").is_dir()
    assert_layering(REPO_ROOT, KNOWN_VIOLATIONS)
    forbidden = FAMILY - ALLOWED_IMPORTS
    assert not _scan_package_json(REPO_ROOT / "src/agentkit/_sync", forbidden)
    assert not _scan_cargo_toml(REPO_ROOT, forbidden, "hooks-rs/agent/Cargo.toml")


def test_chat_protocol_only_names_the_executable() -> None:
    source = (REPO_ROOT / "src/agentkit/agent/_view_chat.py").read_text()
    assert [
        line for line in source.splitlines() if "agentkit chat" in line.lower()
    ] == ['CHAT_COMMAND = "agentkit chat"']
