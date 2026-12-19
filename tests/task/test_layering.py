from __future__ import annotations

import ast
import os
import re
import tomllib
from collections.abc import Mapping, Sequence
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
ALLOWED_IMPORTS = frozenset({"agentkit-task"})
ALLOWED_NAMES = frozenset({"agentkit-task"})

FORBIDDEN_IMPORTS = FAMILY - ALLOWED_IMPORTS
FORBIDDEN_NAMES = (FAMILY - ALLOWED_NAMES) | frozenset({"T3CODE_THREAD_ID"})

SHIPPED_DIRS = ("src/agentkit/task", "src/agentkit/assets/task")

KNOWN_VIOLATIONS: dict[str, frozenset[str]] = {}

SKIP_DIRS = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pyrefly",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "node_modules",
    }
)
ROOT_SKIP_DIRS = frozenset({"build", "dist", "tests"})

_CANONICAL_NAMES = {name.lower(): name for name in FORBIDDEN_NAMES}
_FORBIDDEN_NAME_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    + "|".join(
        re.escape(name).replace(r"\-", r"[-_. ]") for name in sorted(FORBIDDEN_NAMES)
    )
    + r")(?![A-Za-z0-9])",
    re.IGNORECASE | re.ASCII,
)
_PEP508_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def _skipped(relative: Path) -> bool:
    if relative.parts and relative.parts[0] in ROOT_SKIP_DIRS:
        return True
    return any(
        part in SKIP_DIRS or part.endswith(".egg-info") for part in relative.parts
    )


def _iter_shipped_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for dirname in SHIPPED_DIRS:
        base = root / dirname
        if not base.is_dir():
            continue
        seen_dirs: set[tuple[int, int]] = set()
        for dirpath, dirnames, filenames in os.walk(base, followlinks=True):
            current_dir = Path(dirpath)
            try:
                st = current_dir.stat()
            except OSError:
                dirnames[:] = []
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen_dirs:
                dirnames[:] = []
                continue
            seen_dirs.add(key)

            rel_dir = current_dir.relative_to(root)
            dirnames[:] = sorted(
                name for name in dirnames if not _skipped(rel_dir / name)
            )
            for name in sorted(filenames):
                path = current_dir / name
                if _skipped(path.relative_to(root)) or not path.is_file():
                    continue
                files.append(path)
    return sorted(files)


def _string_arg(call: ast.Call, pos: int, kw_name: str) -> str | None:
    expr: ast.expr | None = None
    if len(call.args) > pos:
        expr = call.args[pos]
    else:
        for kw in call.keywords:
            if kw.arg == kw_name:
                expr = kw.value
                break
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    return None


def _iter_assigned_pairs(
    targets: Sequence[ast.expr], value: ast.expr
) -> list[tuple[str, ast.expr]]:
    pairs: list[tuple[str, ast.expr]] = []
    for target in targets:
        if isinstance(target, ast.Name):
            pairs.append((target.id, value))
        elif (
            isinstance(target, (ast.Tuple, ast.List))
            and isinstance(value, (ast.Tuple, ast.List))
            and len(target.elts) == len(value.elts)
        ):
            for sub_t, sub_v in zip(target.elts, value.elts, strict=True):
                pairs.extend(_iter_assigned_pairs([sub_t], sub_v))
    return pairs


def _propagate_aliases(
    nodes: list[ast.AST],
    importlib_names: set[str],
    import_module_names: set[str],
    builtins_names: set[str],
    dunder_import_names: set[str],
) -> None:
    buckets = (
        importlib_names,
        import_module_names,
        builtins_names,
        dunder_import_names,
    )
    changed = True
    while changed:
        changed = False
        for node in nodes:
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = [node.target], node.value
            else:
                continue
            for name, val in _iter_assigned_pairs(targets, value):
                if isinstance(val, ast.Name):
                    for bucket in buckets:
                        if val.id in bucket and name not in bucket:
                            bucket.add(name)
                            changed = True
                elif isinstance(val, ast.Attribute) and isinstance(val.value, ast.Name):
                    if (
                        val.attr == "import_module"
                        and val.value.id in importlib_names
                        and name not in import_module_names
                    ):
                        import_module_names.add(name)
                        changed = True
                    elif (
                        val.attr == "__import__"
                        and val.value.id in builtins_names
                        and name not in dunder_import_names
                    ):
                        dunder_import_names.add(name)
                        changed = True


def _top_package(module_name: str) -> str:
    return "-".join(module_name.split(".")[:2])


def _forbidden_imports_in_python(path: Path) -> set[str]:
    tree = ast.parse(path.read_bytes(), filename=str(path))
    nodes = list(ast.walk(tree))
    found: set[str] = set()

    importlib_names = {"importlib"}
    import_module_names = {"import_module"}
    builtins_names = {"builtins"}
    dunder_import_names = {"__import__"}

    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = _top_package(alias.name)
                if top in FORBIDDEN_IMPORTS:
                    found.add(f"import:{top}")
                if alias.name == "importlib":
                    importlib_names.add(alias.asname or "importlib")
                elif alias.name == "builtins":
                    builtins_names.add(alias.asname or "builtins")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            top = _top_package(node.module)
            if top in FORBIDDEN_IMPORTS:
                found.add(f"import:{top}")
            if node.module == "agentkit":
                for alias in node.names:
                    pkg = f"agentkit-{alias.name}"
                    if pkg in FORBIDDEN_IMPORTS:
                        found.add(f"import:{pkg}")
            elif node.module == "importlib":
                for alias in node.names:
                    if alias.name == "import_module":
                        import_module_names.add(alias.asname or "import_module")
            elif node.module == "builtins":
                for alias in node.names:
                    if alias.name == "__import__":
                        dunder_import_names.add(alias.asname or "__import__")

    _propagate_aliases(
        nodes,
        importlib_names,
        import_module_names,
        builtins_names,
        dunder_import_names,
    )

    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_import_module = (
            isinstance(func, ast.Attribute)
            and func.attr == "import_module"
            and isinstance(func.value, ast.Name)
            and func.value.id in importlib_names
        ) or (isinstance(func, ast.Name) and func.id in import_module_names)
        is_dunder_import = (
            isinstance(func, ast.Attribute)
            and func.attr == "__import__"
            and isinstance(func.value, ast.Name)
            and func.value.id in builtins_names
        ) or (isinstance(func, ast.Name) and func.id in dunder_import_names)

        if not (is_import_module or is_dunder_import):
            continue

        target = _string_arg(node, 0, "name")
        if target and not target.startswith("."):
            top = _top_package(target)
            if top in FORBIDDEN_IMPORTS:
                found.add(f"import:{top}")
        elif is_import_module and target and target.startswith("."):
            package = _string_arg(node, 1, "package")
            if package:
                top = _top_package(package)
                if top in FORBIDDEN_IMPORTS:
                    found.add(f"import:{top}")

    return found


def _forbidden_pyproject_deps(root: Path) -> set[str]:
    pyproject = root / "pyproject.toml"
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

    found: set[str] = set()
    for spec in specs:
        match = _PEP508_NAME_RE.match(spec)
        if not match:
            continue
        pkg = re.sub(r"[-_.]+", "-", match.group(1)).lower()
        if pkg in FORBIDDEN_IMPORTS:
            found.add(f"dep:{pkg}")
    return found


def _forbidden_names_in_text(path: Path) -> set[str]:
    raw = path.read_bytes()
    if b"\0" in raw[:8192]:
        return set()
    text = raw.decode("utf-8", errors="replace")
    found: set[str] = set()
    for match in _FORBIDDEN_NAME_RE.finditer(text):
        token = _CANONICAL_NAMES[
            re.sub(r"^agentkit[_. ]", "agentkit-", match.group(1).lower())
        ]
        found.add(f"name:{token}")
    return found


def collect_violations(root: Path) -> dict[str, frozenset[str]]:
    found: dict[str, set[str]] = {}

    deps = _forbidden_pyproject_deps(root)
    if deps:
        found.setdefault("pyproject.toml", set()).update(deps)

    for path in _iter_shipped_files(root):
        rel = path.relative_to(root).as_posix()
        hits = _forbidden_names_in_text(path)
        if path.suffix == ".py":
            hits |= _forbidden_imports_in_python(path)
        if hits:
            found.setdefault(rel, set()).update(hits)

    return {rel: frozenset(hits) for rel, hits in sorted(found.items())}


def assert_layering(
    root: Path, known: Mapping[str, frozenset[str]] = KNOWN_VIOLATIONS
) -> None:
    actual = collect_violations(root)
    expected = {rel: frozenset(hits) for rel, hits in known.items()}
    if actual == expected:
        return

    unexpected: list[str] = []
    stale: list[str] = []
    for rel in sorted(actual.keys() | expected.keys()):
        act = actual.get(rel, frozenset())
        exp = expected.get(rel, frozenset())
        extra = sorted(act - exp)
        missing = sorted(exp - act)
        if extra:
            unexpected.append(f"  {rel}: {', '.join(extra)}")
        if missing:
            stale.append(f"  {rel}: {', '.join(missing)}")
        elif rel in expected and not exp:
            stale.append(f"  {rel}: (empty entry)")

    parts: list[str] = []
    if unexpected:
        parts.append("Unexpected layering violations:\n" + "\n".join(unexpected))
    if stale:
        parts.append(
            "Stale KNOWN_VIOLATIONS entries (remove them):\n" + "\n".join(stale)
        )
    raise AssertionError("\n".join(parts))


def test_repo_respects_layering_boundaries() -> None:
    assert_layering(REPO_ROOT, KNOWN_VIOLATIONS)


def test_rejects_static_aliased_dynamic_and_non_utf8_imports(tmp_path: Path) -> None:
    src = tmp_path / "src" / "agentkit" / "task"
    src.mkdir(parents=True)

    (src / "static_imp.py").write_text(
        "import agentkit.chat\nfrom agentkit.helper.plugin import x\n", encoding="utf-8"
    )
    (src / "dyn_imp.py").write_text(
        "import importlib as il\n"
        "from importlib import import_module as im\n"
        "loader = il.import_module\n"
        'loader(name="agentkit.agent.cli")\n'
        'im(".sub", "agentkit.memory")\n'
        'im(name=".sub", package="agentkit.review")\n'
        "raw_imp = __import__\n"
        'raw_imp("agentkit.chat")\n',
        encoding="utf-8",
    )
    (src / "latin1_imp.py").write_bytes(
        b"# -*- coding: latin-1 -*-\n# caf\xe9\nimport agentkit.helper\n"
    )

    with pytest.raises(AssertionError) as exc_info:
        assert_layering(tmp_path, {})

    msg = str(exc_info.value)
    assert "src/agentkit/task/static_imp.py" in msg
    assert "import:agentkit-chat" in msg
    assert "import:agentkit-helper" in msg
    assert "src/agentkit/task/dyn_imp.py" in msg
    assert "import:agentkit-agent" in msg
    assert "import:agentkit-memory" in msg
    assert "import:agentkit-review" in msg
    assert "src/agentkit/task/latin1_imp.py" in msg


def test_rejects_forbidden_pyproject_dependencies(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "agentkit-task"\ndependencies = ["agentkit-agent>=0.1"]\n'
        '[project.optional-dependencies]\nextra = ["agentkit-review[all]"]\n',
        encoding="utf-8",
    )

    with pytest.raises(AssertionError) as exc_info:
        assert_layering(tmp_path, {})

    msg = str(exc_info.value)
    assert "pyproject.toml" in msg
    assert "dep:agentkit-agent" in msg
    assert "dep:agentkit-review" in msg


def test_rejects_forbidden_names_underscore_unicode_and_plugin_prose(
    tmp_path: Path,
) -> None:
    skill = tmp_path / "src/agentkit/assets/task/skills" / "agentkit-task"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "Use foo_agentkit_chat_bar, 使用agentkit-memory工具, or MY_T3CODE_THREAD_ID.\n"
        "Allowed: agentkit task and t3_thread_id.\n",
        encoding="utf-8",
    )

    src = tmp_path / "src" / "agentkit" / "task"
    src.mkdir(parents=True)
    (src / "helper_plugin.py").write_text(
        '"""Protocol plugin for agentkit-helper."""\n', encoding="utf-8"
    )

    with pytest.raises(AssertionError) as exc_info:
        assert_layering(tmp_path, {})

    msg = str(exc_info.value)
    assert "src/agentkit/assets/task/skills/agentkit-task/SKILL.md" in msg
    assert "name:agentkit-chat" in msg
    assert "name:agentkit-memory" in msg
    assert "name:T3CODE_THREAD_ID" in msg
    assert "src/agentkit/task/helper_plugin.py" in msg
    assert "name:agentkit-helper" in msg


def test_follows_symlinks_and_scopes_root_only_skips(tmp_path: Path) -> None:
    src = tmp_path / "src" / "agentkit" / "task"
    src.mkdir(parents=True)

    outside_file = tmp_path / "ext_mod.py"
    outside_file.write_text("import agentkit.chat\n", encoding="utf-8")
    (src / "linked.py").symlink_to(outside_file)

    outside_dir = tmp_path / "ext_dir"
    outside_dir.mkdir()
    (outside_dir / "nested.py").write_text("import agentkit.review\n", encoding="utf-8")
    (src / "linked_dir").symlink_to(outside_dir)
    (src / "loop").symlink_to(src)

    for nested_name in ("build", "dist", "tests"):
        nested = src / nested_name
        nested.mkdir()
        (nested / "leak.py").write_text("x = 'agentkit agent'\n", encoding="utf-8")

    for skipped in ("__pycache__", "agentkit.task.egg-info", "node_modules", ".venv"):
        d = src / skipped
        d.mkdir()
        (d / "ignored.py").write_text("import agentkit.helper\n", encoding="utf-8")

    for root_skip in ("build", "dist", "tests"):
        d = tmp_path / root_skip
        d.mkdir()
        (d / "ignored.py").write_text("import agentkit.helper\n", encoding="utf-8")

    actual = collect_violations(tmp_path)
    assert "src/agentkit/task/linked.py" in actual
    assert "import:agentkit-chat" in actual["src/agentkit/task/linked.py"]
    assert "src/agentkit/task/linked_dir/nested.py" in actual
    assert "import:agentkit-review" in actual["src/agentkit/task/linked_dir/nested.py"]
    assert "src/agentkit/task/build/leak.py" in actual
    assert "src/agentkit/task/dist/leak.py" in actual
    assert "src/agentkit/task/tests/leak.py" in actual
    for rel in actual:
        assert "__pycache__" not in rel
        assert ".egg-info" not in rel
        assert "node_modules" not in rel
        assert ".venv" not in rel
        assert not rel.startswith(("build/", "dist/", "tests/"))


def test_rejects_stale_known_violations(tmp_path: Path) -> None:
    stale = {
        "src/agentkit/assets/task/skills/agentkit-task/SKILL.md": frozenset(
            {"name:agentkit-chat"}
        )
    }
    with pytest.raises(AssertionError, match="Stale KNOWN_VIOLATIONS"):
        assert_layering(tmp_path, stale)
