from __future__ import annotations

import ast
import json
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path

import pytest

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


def test_rejects_static_imports(tmp_path: Path) -> None:
    mod = tmp_path / "src" / "agentkit" / "bad.py"
    mod.parent.mkdir(parents=True)
    mod.write_text(
        "import agentkit.task\nfrom agentkit.review.cli import main\n", encoding="utf-8"
    )
    violations = collect_violations(tmp_path)
    assert {"import:agentkit-task", "import:agentkit-review"} <= violations[
        "src/agentkit/bad.py"
    ]
    with pytest.raises(AssertionError, match="unexpected layering violations"):
        assert_layering(tmp_path, {})


def test_rejects_dynamic_imports(tmp_path: Path) -> None:
    mod = tmp_path / "src" / "agentkit" / "dyn.py"
    mod.parent.mkdir(parents=True)
    mod.write_text(
        "import importlib\n"
        'importlib.import_module("agentkit.helper.loop")\n'
        'importlib.import_module(".sub", "agentkit-task")\n'
        '__import__("agentkit-memory")\n',
        encoding="utf-8",
    )
    violations = collect_violations(tmp_path)
    assert {
        "import:agentkit-helper",
        "import:agentkit-task",
        "import:agentkit-memory",
    } <= violations["src/agentkit/dyn.py"]
    with pytest.raises(AssertionError, match="unexpected layering violations"):
        assert_layering(tmp_path, {})


def test_rejects_pyproject_and_package_json_dependencies(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["agentkit-review>=0.1"]\n'
        '[project]\nname = "agentkit"\ndependencies = ["agentkit-task>=0.1"]\n'
        '[project.optional-dependencies]\nextra = ["agentkit-chat"]\n'
        '[dependency-groups]\ndev = ["agentkit-helper>=0.1"]\n',
        encoding="utf-8",
    )
    (tmp_path / "package.json").write_text(
        json.dumps(
            {
                "dependencies": {
                    "agentkit-memory": "^1.0.0",
                    "scheduler": "npm:agentkit-helper@^0.1.0",
                },
                "devDependencies": {"@scope/agentkit-task": "^1.0.0"},
            }
        ),
        encoding="utf-8",
    )
    violations = collect_violations(tmp_path)
    assert violations == {
        "pyproject.toml": frozenset(
            {
                "dep:agentkit-review",
                "dep:agentkit-task",
                "dep:agentkit-chat",
                "dep:agentkit-helper",
            }
        ),
        "package.json": frozenset(
            {"dep:agentkit-memory", "dep:agentkit-helper", "dep:agentkit-task"}
        ),
    }
    with pytest.raises(AssertionError, match="unexpected layering violations"):
        assert_layering(tmp_path, {})


def test_rejects_forbidden_name_mention_and_skips_ignored_files(tmp_path: Path) -> None:
    skill = tmp_path / "skills" / "demo" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("Delegates to agentkit chat for threads.\n", encoding="utf-8")

    abstract_file = tmp_path / "abstract" / "hooks.ts"
    abstract_file.parent.mkdir(parents=True)
    abstract_file.write_text("// AGENTKIT_MEMORY_ORGANIZER\n", encoding="utf-8")

    bom_file = tmp_path / "src" / "agentkit" / "bom.py"
    bom_file.parent.mkdir(parents=True)
    bom_file.write_bytes(b"\xef\xbb\xbfx = 1\n")

    ignored_files = [
        tmp_path / "hooks" / "ok.test.ts",
        tmp_path / "src" / "agentkit.agent.egg-info" / "requires.txt",
        tmp_path / "src" / "__pycache__" / "cached.py",
        tmp_path / "hooks" / "node_modules" / "pkg" / "index.js",
    ]
    for path in ignored_files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('note = "agentkit task agentkit-review"\n', encoding="utf-8")

    binary = tmp_path / "sync" / "blob.bin"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"\x00agentkit-task\xff")

    ok_file = tmp_path / "sync" / "clean.ts"
    ok_file.write_text("const x = 'agentkit myagentkit-taskname';\n", encoding="utf-8")

    violations = collect_violations(tmp_path)
    assert violations == {
        "abstract/hooks.ts": frozenset({"name:agentkit-memory"}),
        "skills/demo/SKILL.md": frozenset({"name:agentkit-chat"}),
    }
    with pytest.raises(AssertionError, match="unexpected layering violations"):
        assert_layering(tmp_path, {})


def test_rejects_cargo_toml_dependencies_and_skips_only_hooks_rs_target(
    tmp_path: Path,
) -> None:
    cargo_toml = tmp_path / "hooks-rs" / "Cargo.toml"
    cargo_toml.parent.mkdir(parents=True)
    cargo_toml.write_text(
        '[package]\nname = "agentkit-hooks-runner"\nversion = "0.1.0"\n'
        '[dependencies]\nagentkit-task = "0.1"\n'
        '[dev-dependencies]\nrenamed = { package = "agentkit-review", version = "0.1" }\n'
        '[build-dependencies]\nagentkit-chat = "0.1"\n'
        '[target."cfg(unix)".dependencies]\nagentkit-helper = "0.1"\n'
        '[target."cfg(target_os = \\"macos\\")".dev-dependencies]\n'
        'alias_mem = { package = "agentkit-memory", version = "0.1" }\n'
        '[workspace.dependencies]\nagentkit_task_ws = { package = "agentkit-task", version = "0.1" }\n',
        encoding="utf-8",
    )
    skipped_target = tmp_path / "hooks-rs" / "target" / "debug" / "note.txt"
    skipped_target.parent.mkdir(parents=True)
    skipped_target.write_text("agentkit-task agentkit-review\n", encoding="utf-8")

    nested_target = tmp_path / "hooks-rs" / "src" / "target" / "bad.rs"
    nested_target.parent.mkdir(parents=True)
    nested_target.write_text('const X: &str = "agentkit-chat";\n', encoding="utf-8")

    src_target = tmp_path / "src" / "agentkit" / "target" / "mod.py"
    src_target.parent.mkdir(parents=True)
    src_target.write_text('NOTE = "agentkit-helper"\n', encoding="utf-8")

    violations = collect_violations(tmp_path)
    assert {
        "dep:agentkit-task",
        "dep:agentkit-review",
        "dep:agentkit-chat",
        "dep:agentkit-helper",
        "dep:agentkit-memory",
    } <= violations["hooks-rs/Cargo.toml"]
    assert violations["hooks-rs/src/target/bad.rs"] == frozenset({"name:agentkit-chat"})
    assert violations["src/agentkit/target/mod.py"] == frozenset(
        {"name:agentkit-helper"}
    )
    assert "hooks-rs/target/debug/note.txt" not in violations


def test_rejects_stale_allow_list_entries(tmp_path: Path) -> None:
    (tmp_path / "src" / "agentkit").mkdir(parents=True)
    (tmp_path / "src" / "agentkit" / "ok.py").write_text("x = 1\n", encoding="utf-8")
    stale = {"src/agentkit/ok.py": frozenset({"import:agentkit-task"})}
    with pytest.raises(AssertionError, match="stale KNOWN_VIOLATIONS"):
        assert_layering(tmp_path, stale)
