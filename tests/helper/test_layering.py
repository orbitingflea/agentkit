"""Layer 1 package boundary lint tests for agentkit-helper."""

from __future__ import annotations

import ast
import os
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

FORBIDDEN_IMPORTS = frozenset(
    {
        "agentkit.task",
        "agentkit.chat",
        "agentkit.memory",
        "agentkit.review",
        "agentkit.store",
    }
)
FORBIDDEN_NAMES = frozenset(name.replace(".", "-") for name in FORBIDDEN_IMPORTS)

KNOWN_VIOLATIONS: dict[str, frozenset[str]] = {}

_SHIPPED_DIRS = ("src/agentkit/helper", "src/agentkit/assets/helper", "hooks-rs/helper")
_SHIPPED_FILES = (
    "examples/helper.toml",
    "systemd/agentkit-helper-sweep.service",
    "systemd/agentkit-helper-sweep.timer",
)
_SKIP_DIRS_ANYWHERE = frozenset(
    {
        "__pycache__",
        ".git",
        ".mypy_cache",
        ".pyrefly",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "node_modules",
    }
)
_SKIP_DIRS_ROOT = frozenset({"build", "dist", "tests"})
_DYN_FUNCS = frozenset({"__import__", "import_module"})
_BINARY_SUFFIXES = frozenset(
    {
        ".dll",
        ".dylib",
        ".gif",
        ".gz",
        ".jpg",
        ".pdf",
        ".png",
        ".pyc",
        ".pyo",
        ".so",
        ".tar",
        ".whl",
        ".zip",
    }
)
_DEP_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_NAME_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    + "|".join(
        re.escape(name).replace(r"\-", r"[-_. ]") for name in sorted(FORBIDDEN_NAMES)
    )
    + r")(?![A-Za-z0-9])",
    re.IGNORECASE | re.ASCII,
)


def _is_skipped_dir(parts: tuple[str, ...]) -> bool:
    if parts and parts[0] in _SKIP_DIRS_ROOT:
        return True
    if len(parts) >= 2 and parts[:2] == ("hooks-rs", "target"):
        return True
    return any(
        part in _SKIP_DIRS_ANYWHERE or part.endswith(".egg-info") for part in parts
    )


def _walk_files(root: Path, base: Path, *, follow_symlinks: bool) -> list[Path]:
    if not base.is_dir():
        return []
    files: list[Path] = []
    seen_dirs: set[tuple[int, int]] = set()
    for dirpath, dirnames, filenames in os.walk(base, followlinks=follow_symlinks):
        cur = Path(dirpath)
        if follow_symlinks:
            try:
                st = cur.stat()
            except OSError:
                dirnames[:] = []
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen_dirs:
                dirnames[:] = []
                continue
            seen_dirs.add(key)
        rel_dir = cur.relative_to(root)
        if _is_skipped_dir(rel_dir.parts):
            dirnames[:] = []
            continue
        dirnames[:] = sorted(
            d for d in dirnames if not _is_skipped_dir((*rel_dir.parts, d))
        )
        for fname in sorted(filenames):
            fpath = cur / fname
            if not follow_symlinks and fpath.is_symlink():
                continue
            if fpath.is_file():
                files.append(fpath)
    return files


def _is_dyn_expr(node: ast.expr, aliases: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in _DYN_FUNCS or node.id in aliases
    if isinstance(node, ast.Attribute):
        return node.attr in _DYN_FUNCS
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
        and node.args[1].value in _DYN_FUNCS
    )


def _collect_dynamic_aliases(tree: ast.AST) -> set[str]:
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module in {"importlib", "builtins"}
        ):
            for alias in node.names:
                if alias.name in _DYN_FUNCS:
                    aliases.add(alias.asname or alias.name)
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and _is_dyn_expr(node.value, aliases):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id not in aliases:
                        aliases.add(target.id)
                        changed = True
            elif (
                isinstance(node, ast.AnnAssign)
                and node.value is not None
                and isinstance(node.target, ast.Name)
                and _is_dyn_expr(node.value, aliases)
                and node.target.id not in aliases
            ):
                aliases.add(node.target.id)
                changed = True
    return aliases


def _module(name: str) -> str:
    return ".".join(name.split(".", 2)[:2])


def _dynamic_import_targets(node: ast.Call, aliases: set[str]) -> list[str]:
    if not _is_dyn_expr(node.func, aliases):
        return []
    targets: list[str] = []
    if (
        node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ):
        first = node.args[0].value
        if first and not first.startswith("."):
            targets.append(_module(first))
        elif (
            first.startswith(".")
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and node.args[1].value
        ):
            targets.append(_module(node.args[1].value))
    for kw in node.keywords:
        if (
            kw.arg in {"name", "package"}
            and isinstance(kw.value, ast.Constant)
            and isinstance(kw.value.value, str)
            and kw.value.value
            and not kw.value.value.startswith(".")
        ):
            targets.append(_module(kw.value.value))
    return targets


def _scan_ast_imports(root: Path) -> dict[str, set[str]]:
    src_dir = root / "src" / "agentkit" / "helper"
    if not src_dir.is_dir():
        return {}
    found: dict[str, set[str]] = {}
    for path in _walk_files(root, src_dir, follow_symlinks=True):
        if path.suffix != ".py":
            continue
        rel = path.relative_to(root)
        tree = ast.parse(path.read_bytes(), filename=str(path))
        aliases = _collect_dynamic_aliases(tree)
        hits: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    pkg = _module(alias.name)
                    if pkg in FORBIDDEN_IMPORTS:
                        hits.add(f"import:{pkg}")
            elif isinstance(node, ast.ImportFrom):
                if node.module == "agentkit" or (node.level == 2 and not node.module):
                    for alias in node.names:
                        if (pkg := f"agentkit.{alias.name}") in FORBIDDEN_IMPORTS:
                            hits.add(f"import:{pkg}")
                elif node.module and node.level in (0, 2):
                    pkg = _module(
                        f"agentkit.{node.module}" if node.level else node.module
                    )
                    if pkg in FORBIDDEN_IMPORTS:
                        hits.add(f"import:{pkg}")
            elif isinstance(node, ast.Call):
                for pkg in _dynamic_import_targets(node, aliases):
                    if pkg in FORBIDDEN_IMPORTS:
                        hits.add(f"import:{pkg}")
        if hits:
            found[rel.as_posix()] = hits
    return found


def _scan_pyproject_deps(root: Path) -> dict[str, set[str]]:
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return {}
    data = tomllib.loads(pyproject.read_text("utf-8"))
    project = data.get("project", {})
    specs: list[str] = list(project.get("dependencies", ()))
    for group in project.get("optional-dependencies", {}).values():
        specs.extend(group)
    hits: set[str] = set()
    for spec in specs:
        match = _DEP_NAME_RE.match(spec)
        if not match:
            continue
        pkg = re.sub(r"[-_.]+", "-", match.group(1)).lower()
        if pkg in FORBIDDEN_NAMES:
            hits.add(f"dep:{pkg}")
    return {"pyproject.toml": hits} if hits else {}


def _scan_cargo_dep_table(table: object, hits: set[str]) -> None:
    if not isinstance(table, Mapping):
        return
    for raw_name, raw_spec in table.items():
        candidates: list[str] = []
        if isinstance(raw_name, str):
            candidates.append(raw_name)
        if isinstance(raw_spec, Mapping):
            pkg = raw_spec.get("package")
            if isinstance(pkg, str):
                candidates.append(pkg)
        for candidate in candidates:
            match = _DEP_NAME_RE.match(candidate)
            if not match:
                continue
            pkg = re.sub(r"[-_.]+", "-", match.group(1)).lower()
            if pkg in FORBIDDEN_NAMES:
                hits.add(f"dep:{pkg}")


def _scan_cargo_deps(root: Path) -> dict[str, set[str]]:
    cargo_toml = root / "hooks-rs" / "helper" / "Cargo.toml"
    if not cargo_toml.is_file():
        return {}
    data = tomllib.loads(cargo_toml.read_text("utf-8"))
    if not isinstance(data, Mapping):
        return {}
    hits: set[str] = set()
    sections = ("dependencies", "dev-dependencies", "build-dependencies")
    for section in sections:
        _scan_cargo_dep_table(data.get(section), hits)
    workspace = data.get("workspace")
    if isinstance(workspace, Mapping):
        _scan_cargo_dep_table(workspace.get("dependencies"), hits)
    target = data.get("target")
    if isinstance(target, Mapping):
        for cfg_table in target.values():
            if isinstance(cfg_table, Mapping):
                for section in sections:
                    _scan_cargo_dep_table(cfg_table.get(section), hits)
    return {"hooks-rs/helper/Cargo.toml": hits} if hits else {}


def _iter_shipped_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for rel_dir in _SHIPPED_DIRS:
        base = root / rel_dir
        for path in _walk_files(root, base, follow_symlinks=True):
            if path.suffix.lower() in _BINARY_SUFFIXES:
                continue
            files.append(path)
    for rel_file in _SHIPPED_FILES:
        path = root / rel_file
        if path.is_file():
            files.append(path)
    return files


def _scan_shipped_names(root: Path) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for path in _iter_shipped_files(root):
        raw = path.read_bytes()
        if b"\x00" in raw:
            continue
        text = raw.decode("utf-8", errors="replace")
        hits = {
            "name:" + re.sub(r"[_. ]", "-", match.group(1).lower())
            for match in _NAME_RE.finditer(text)
        }
        if hits:
            found[path.relative_to(root).as_posix()] = hits
    return found


def scan_repo(root: Path) -> dict[str, frozenset[str]]:
    merged: dict[str, set[str]] = {}
    for partial in (
        _scan_ast_imports(root),
        _scan_pyproject_deps(root),
        _scan_cargo_deps(root),
        _scan_shipped_names(root),
    ):
        for rel_path, items in partial.items():
            merged.setdefault(rel_path, set()).update(items)
    return {path: frozenset(items) for path, items in sorted(merged.items())}


def assert_layering(root: Path, known: Mapping[str, frozenset[str]]) -> None:
    actual = scan_repo(root)
    expected = dict(known)
    if actual == expected:
        return
    lines: list[str] = []
    for path in sorted(set(actual) | set(expected)):
        extra = sorted(actual.get(path, frozenset()) - expected.get(path, frozenset()))
        stale = sorted(expected.get(path, frozenset()) - actual.get(path, frozenset()))
        if extra:
            lines.append(f"unexpected in {path}: {extra}")
        if stale:
            lines.append(f"stale KNOWN_VIOLATIONS in {path}: {stale}")
    assert actual == expected, "\n".join(lines)


def test_repo_layering_matches_known_violations() -> None:
    assert_layering(REPO_ROOT, KNOWN_VIOLATIONS)


def test_rejects_static_dynamic_and_aliased_imports(tmp_path: Path) -> None:
    src = tmp_path / "src" / "agentkit" / "helper"
    src.mkdir(parents=True)
    (src / "ok.py").write_text(
        "import agentkit.agent\nfrom agentkit.helper import Plugin\n",
        encoding="utf-8",
    )
    assert_layering(tmp_path, {})

    (src / "static_imp.py").write_bytes(b"\xef\xbb\xbfimport agentkit.task\n")
    assert scan_repo(tmp_path)["src/agentkit/helper/static_imp.py"] == frozenset(
        {"import:agentkit.task", "name:agentkit-task"}
    )
    (src / "static_imp.py").write_text(
        "from agentkit import chat\nfrom .. import task\nfrom ..memory import tools\n"
    )
    assert scan_repo(tmp_path)["src/agentkit/helper/static_imp.py"] == frozenset(
        {"import:agentkit.task", "import:agentkit.chat", "import:agentkit.memory"}
    )
    (src / "static_imp.py").unlink()

    (src / "latin1_imp.py").write_bytes(
        b"# -*- coding: latin-1 -*-\n# caf\xe9\nfrom agentkit.review.cli import main\n"
    )
    assert scan_repo(tmp_path)["src/agentkit/helper/latin1_imp.py"] == frozenset(
        {"import:agentkit.review", "name:agentkit-review"}
    )
    (src / "latin1_imp.py").unlink()

    (src / "dyn_imp.py").write_text(
        "import importlib as il\n"
        "from importlib import import_module as im\n"
        "imp = il.import_module\n"
        'im(".sub", "agentkit.task")\n'
        'imp("agentkit.chat.bot")\n'
        'getattr(il, "import_module")(name=".x", package="agentkit.memory")\n'
        '__import__("agentkit.review.cli")\n',
        encoding="utf-8",
    )
    assert scan_repo(tmp_path)["src/agentkit/helper/dyn_imp.py"] == frozenset(
        {
            "import:agentkit.task",
            "import:agentkit.chat",
            "import:agentkit.memory",
            "import:agentkit.review",
            "name:agentkit-task",
            "name:agentkit-chat",
            "name:agentkit-memory",
            "name:agentkit-review",
        }
    )


def test_rejects_forbidden_pyproject_dependencies(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "agentkit-helper"\ndependencies = ["agentkit>=0.1"]\n',
        encoding="utf-8",
    )
    assert_layering(tmp_path, {})

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "agentkit-helper"\ndependencies = ["agentkit-task>=0.1"]\n'
        '[project.optional-dependencies]\nextra = ["agentkit-review @ git+https://example.com/r.git"]\n',
        encoding="utf-8",
    )
    assert scan_repo(tmp_path) == {
        "pyproject.toml": frozenset({"dep:agentkit-review", "dep:agentkit-task"})
    }
    with pytest.raises(AssertionError, match="dep:agentkit-task"):
        assert_layering(tmp_path, {})


def test_underscore_boundaries_skip_rules_symlinks_and_example_config(
    tmp_path: Path,
) -> None:
    for skipped in (
        tmp_path / "src" / "agentkit" / "helper" / "__pycache__" / "x.py",
        tmp_path / "src" / "agentkit.helper.egg-info" / "PKG-INFO",
        tmp_path / "src" / "agentkit" / "helper" / ".git" / "x.py",
        tmp_path / "src" / "agentkit" / "helper" / ".venv" / "x.py",
        tmp_path / "src" / "agentkit" / "helper" / "node_modules" / "x.js",
        tmp_path / "build" / "x.py",
        tmp_path / "dist" / "x.py",
        tmp_path / "tests" / "test_x.py",
    ):
        skipped.parent.mkdir(parents=True, exist_ok=True)
        skipped.write_text("import agentkit.task\nagentkit-chat\n", encoding="utf-8")
    (tmp_path / "src" / "agentkit" / "helper" / "bin.dat").write_bytes(
        b"\x00agentkit-chat\x00"
    )
    (tmp_path / "src" / "agentkit" / "helper" / "ok.py").write_text(
        'MSG = "magentkit-tasks allowed"\n', encoding="utf-8"
    )
    assert_layering(tmp_path, {})

    # build/tests inside src/ are NOT skipped, and underscore-adjacent names ARE caught.
    (tmp_path / "src" / "agentkit" / "helper" / "build").mkdir(parents=True)
    (tmp_path / "src" / "agentkit" / "helper" / "build" / "mod.py").write_text(
        'ENV = "AGENTKIT_TASK_ROOT"\n', encoding="utf-8"
    )
    # Symlinked module inside src/ is followed, and symlink cycles terminate safely.
    ext = tmp_path / "external_pkg"
    ext.mkdir()
    (ext / "linked.py").write_text("import agentkit.memory\n", encoding="utf-8")
    (tmp_path / "src" / "agentkit" / "helper" / "linked_dir").symlink_to(ext)
    (ext / "loop").symlink_to(ext)
    (tmp_path / "examples").mkdir()
    (tmp_path / "examples/helper.toml").write_text(
        'entry = "my_agentkit_chat_plugin"\n', encoding="utf-8"
    )

    assert scan_repo(tmp_path) == {
        "examples/helper.toml": frozenset({"name:agentkit-chat"}),
        "src/agentkit/helper/build/mod.py": frozenset({"name:agentkit-task"}),
        "src/agentkit/helper/linked_dir/linked.py": frozenset(
            {"import:agentkit.memory", "name:agentkit-memory"}
        ),
    }


def test_rejects_stale_known_violations(tmp_path: Path) -> None:
    stale = {
        "src/agentkit/helper/plugins/agentkit.task.py": frozenset(
            {"name:agentkit-task"}
        )
    }
    with pytest.raises(AssertionError, match="stale KNOWN_VIOLATIONS"):
        assert_layering(tmp_path, stale)


def test_scans_hooks_rs_and_cargo_deps_skipping_target(tmp_path: Path) -> None:
    (tmp_path / "hooks-rs" / "helper" / "src").mkdir(parents=True)
    (tmp_path / "hooks-rs" / "target" / "debug").mkdir(parents=True)
    (tmp_path / "hooks-rs" / "target" / "debug" / "gen.rs").write_text(
        "// agentkit task ignored inside target\n", encoding="utf-8"
    )
    (tmp_path / "hooks-rs" / "helper" / "Cargo.toml").write_text(
        '[package]\nname = "h"\n[dependencies]\n'
        'alias = { package = "agentkit-task", version = "0.1" }\n'
        '[target."cfg(unix)".dev-dependencies]\nagentkit-review = "0.1"\n',
        encoding="utf-8",
    )
    (tmp_path / "hooks-rs" / "helper" / "src" / "main.rs").write_text(
        "// touches agentkit-memory\n", encoding="utf-8"
    )

    assert scan_repo(tmp_path) == {
        "hooks-rs/helper/Cargo.toml": frozenset(
            {
                "dep:agentkit-review",
                "dep:agentkit-task",
                "name:agentkit-review",
                "name:agentkit-task",
            }
        ),
        "hooks-rs/helper/src/main.rs": frozenset({"name:agentkit-memory"}),
    }
