"""Enforce Layer 2 package boundaries for `agentkit-memory`."""

from __future__ import annotations

import ast
import os
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path

FAMILY: frozenset[str] = frozenset(
    {
        "agentkit-agent",
        "agentkit-helper",
        "agentkit-task",
        "agentkit-chat",
        "agentkit-memory",
        "agentkit-review",
    }
)
ALLOWED_IMPORTS: frozenset[str] = frozenset({"agentkit-memory", "agentkit-agent"})
ALLOWED_NAMES: frozenset[str] = frozenset({"agentkit-memory", "agentkit-agent"})
ALLOWED_FILE_NAMES: Mapping[str, frozenset[str]] = {}
ALLOWED_FILE_TOKENS: Mapping[str, frozenset[str]] = {
    "src/agentkit/memory/helper_plugin.py": frozenset({"agentkit_helper_control"}),
}
SHIPPED_DIRS: tuple[str, ...] = (
    "src/agentkit/memory",
    "src/agentkit/assets/memory",
    "hooks-rs/memory",
    "tools/rebuild_v3",
)

# Exact map of pre-existing violations to burn down to empty.
# Format: relative POSIX path -> frozenset of "<kind>:<pkg>" tags.
KNOWN_VIOLATIONS: dict[str, frozenset[str]] = {}

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SKIP_DIRS: frozenset[str] = frozenset(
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
_ROOT_SKIP_DIRS: frozenset[str] = frozenset({"build", "dist", "tests"})
_PEP508_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_PEP503_SEP_RE = re.compile(r"[-_.]+")
_FORBIDDEN_IMPORTS: frozenset[str] = FAMILY - ALLOWED_IMPORTS
_FORBIDDEN_NAMES: frozenset[str] = FAMILY - ALLOWED_NAMES
_FORBIDDEN_NAME_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    + "|".join(
        re.escape(name).replace(r"\-", r"[-_. ]") for name in sorted(_FORBIDDEN_NAMES)
    )
    + r")(?![A-Za-z0-9])",
    re.IGNORECASE | re.ASCII,
)


def _is_skipped(rel_parts: tuple[str, ...]) -> bool:
    if rel_parts and rel_parts[0] in _ROOT_SKIP_DIRS:
        return True
    if rel_parts[:3] == ("hooks-rs", "memory", "target"):
        return True
    return any(part in _SKIP_DIRS or part.endswith(".egg-info") for part in rel_parts)


def _walk_files(repo_root: Path, root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        cur = Path(dirpath)
        rel_parts = cur.relative_to(repo_root).parts
        if _is_skipped(rel_parts):
            dirnames[:] = []
            continue
        dirnames[:] = sorted(d for d in dirnames if not _is_skipped((*rel_parts, d)))
        for fname in sorted(filenames):
            fpath = cur / fname
            if fpath.is_file():
                files.append(fpath)
    return files


def _is_text_file(path: Path) -> bool:
    with path.open("rb") as fh:
        return b"\x00" not in fh.read(8192)


def _top_package(module_name: str) -> str:
    return "-".join(module_name.split(".")[:2])


def _collect_import_aliases(tree: ast.AST) -> set[str]:
    aliases = {"import_module", "__import__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in {
            "importlib",
            "builtins",
        }:
            for alias in node.names:
                if alias.name in {"import_module", "__import__"}:
                    aliases.add(alias.asname or alias.name)
    return aliases


def _call_target_modules(node: ast.Call, import_aliases: set[str]) -> list[str]:
    func = node.func
    call_name: str | None = None
    if isinstance(func, ast.Name) and func.id in import_aliases:
        call_name = func.id
    elif isinstance(func, ast.Attribute) and func.attr in {
        "import_module",
        "__import__",
    }:
        call_name = func.attr
    if call_name is None:
        return []

    targets: list[str] = []
    for arg in node.args[:2]:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            targets.append(arg.value)
    for kw in node.keywords:
        if (
            kw.arg in {"name", "package"}
            and isinstance(kw.value, ast.Constant)
            and isinstance(kw.value.value, str)
        ):
            targets.append(kw.value.value)
    return targets


def _scan_python_imports(
    repo_root: Path,
    *,
    forbidden_imports: frozenset[str] = _FORBIDDEN_IMPORTS,
) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for path in (p for root in SHIPPED_DIRS for p in (repo_root / root).rglob("*.py")):
        rel_parts = path.relative_to(repo_root).parts
        if _is_skipped(rel_parts) or not path.is_file():
            continue
        tree = ast.parse(path.read_bytes(), filename=str(path))
        import_aliases = _collect_import_aliases(tree)
        tags: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    pkg = _top_package(alias.name)
                    if pkg in forbidden_imports:
                        tags.add(f"import:{pkg}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    if node.module == "agentkit":
                        for alias in node.names:
                            pkg = f"agentkit-{alias.name}"
                            if pkg in forbidden_imports:
                                tags.add(f"import:{pkg}")
                    pkg = _top_package(node.module)
                    if pkg in forbidden_imports:
                        tags.add(f"import:{pkg}")
            elif isinstance(node, ast.Call):
                for target in _call_target_modules(node, import_aliases):
                    pkg = _top_package(target)
                    if pkg in forbidden_imports:
                        tags.add(f"import:{pkg}")
        if tags:
            found[path.relative_to(repo_root).as_posix()] = tags
    return found


def _normalize_dist_name(spec: str) -> str | None:
    match = _PEP508_NAME_RE.match(spec)
    if match is None:
        return None
    return _PEP503_SEP_RE.sub("-", match.group(1)).lower()


def _scan_pyproject_deps(
    repo_root: Path,
    *,
    forbidden_imports: frozenset[str] = _FORBIDDEN_IMPORTS,
) -> dict[str, set[str]]:
    pyproject = repo_root / "pyproject.toml"
    if not pyproject.is_file():
        return {}

    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    project = data.get("project")
    if not isinstance(project, Mapping):
        return {}

    specs: list[str] = []
    deps = project.get("dependencies")
    if isinstance(deps, list):
        specs.extend(item for item in deps if isinstance(item, str))
    opt_deps = project.get("optional-dependencies")
    if isinstance(opt_deps, Mapping):
        for group in opt_deps.values():
            if isinstance(group, list):
                specs.extend(item for item in group if isinstance(item, str))

    tags: set[str] = set()
    for spec in specs:
        name = _normalize_dist_name(spec)
        if name is not None and name in forbidden_imports:
            tags.add(f"dep:{name}")
    return {"pyproject.toml": tags} if tags else {}


def _scan_cargo_dep_table(
    table: object,
    forbidden: frozenset[str],
    tags: set[str],
) -> None:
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
            name = _normalize_dist_name(candidate)
            if name is not None and name in forbidden:
                tags.add(f"dep:{name}")


def _scan_cargo_deps(
    repo_root: Path,
    *,
    forbidden_imports: frozenset[str] = _FORBIDDEN_IMPORTS,
) -> dict[str, set[str]]:
    cargo_toml = repo_root / "hooks-rs/memory" / "Cargo.toml"
    if not cargo_toml.is_file():
        return {}
    data = tomllib.loads(cargo_toml.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        return {}
    tags: set[str] = set()
    sections = ("dependencies", "dev-dependencies", "build-dependencies")
    for section in sections:
        _scan_cargo_dep_table(data.get(section), forbidden_imports, tags)
    workspace = data.get("workspace")
    if isinstance(workspace, Mapping):
        _scan_cargo_dep_table(workspace.get("dependencies"), forbidden_imports, tags)
    target = data.get("target")
    if isinstance(target, Mapping):
        for cfg_table in target.values():
            if isinstance(cfg_table, Mapping):
                for section in sections:
                    _scan_cargo_dep_table(
                        cfg_table.get(section), forbidden_imports, tags
                    )
    return {"hooks-rs/memory/Cargo.toml": tags} if tags else {}


def _enclosing_ident(text: str, start: int, end: int) -> str:
    lo, hi = start, end
    while lo > 0 and (text[lo - 1].isalnum() or text[lo - 1] == "_"):
        lo -= 1
    while hi < len(text) and (text[hi].isalnum() or text[hi] == "_"):
        hi += 1
    return text[lo:hi].lower()


def _scan_shipped_text(
    repo_root: Path,
    *,
    allowed_file_names: Mapping[str, frozenset[str]] = ALLOWED_FILE_NAMES,
    allowed_file_tokens: Mapping[str, frozenset[str]] = ALLOWED_FILE_TOKENS,
    shipped_dirs: tuple[str, ...] = SHIPPED_DIRS,
) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for dirname in shipped_dirs:
        root = repo_root / dirname
        for path in _walk_files(repo_root, root):
            if not _is_text_file(path):
                continue
            rel = path.relative_to(repo_root).as_posix()
            allowed_here = allowed_file_names.get(rel, frozenset())
            allowed_toks = allowed_file_tokens.get(rel, frozenset())
            text = path.read_text(encoding="utf-8", errors="replace")
            tags = {
                f"text:{name}"
                for match in _FORBIDDEN_NAME_RE.finditer(text)
                if (name := re.sub(r"[_. ]", "-", match.group(1).lower()))
                not in allowed_here
                and _enclosing_ident(text, match.start(), match.end())
                not in allowed_toks
            }
            if tags:
                found[rel] = tags
    return found


def scan_layering_violations(
    repo_root: Path,
    *,
    allowed_file_names: Mapping[str, frozenset[str]] = ALLOWED_FILE_NAMES,
) -> dict[str, frozenset[str]]:
    merged: dict[str, set[str]] = {}
    for partial in (
        _scan_python_imports(repo_root),
        _scan_pyproject_deps(repo_root),
        _scan_cargo_deps(repo_root),
        _scan_shipped_text(repo_root, allowed_file_names=allowed_file_names),
    ):
        for rel, tags in partial.items():
            merged.setdefault(rel, set()).update(tags)
    return {rel: frozenset(tags) for rel, tags in sorted(merged.items())}


def _format_violation_diff(
    actual: Mapping[str, frozenset[str]],
    expected: Mapping[str, frozenset[str]],
) -> str:
    unexpected: list[str] = []
    stale: list[str] = []
    for rel in sorted(set(actual) | set(expected)):
        act_tags = actual.get(rel, frozenset())
        exp_tags = expected.get(rel, frozenset())
        for tag in sorted(act_tags - exp_tags):
            unexpected.append(f"  + {rel}: {tag}")
        for tag in sorted(exp_tags - act_tags):
            stale.append(f"  - {rel}: {tag}")

    lines = ["Layering violations differ from KNOWN_VIOLATIONS:"]
    if unexpected:
        lines.append("Unexpected violations (remove forbidden dependency or mention):")
        lines.extend(unexpected)
    if stale:
        lines.append("Stale KNOWN_VIOLATIONS entries (prune fixed entries):")
        lines.extend(stale)
    return "\n".join(lines)


def assert_layering_matches(
    repo_root: Path,
    expected: Mapping[str, frozenset[str]],
) -> None:
    actual = scan_layering_violations(repo_root)
    assert actual == dict(expected), _format_violation_diff(actual, expected)


def test_repo_layering_boundaries() -> None:
    assert_layering_matches(_REPO_ROOT, KNOWN_VIOLATIONS)


def test_detects_static_imports_and_pyproject_deps(tmp_path: Path) -> None:
    pkg = tmp_path / "src" / "agentkit" / "memory"
    pkg.mkdir(parents=True)
    (pkg / "bad.py").write_text(
        "import agentkit.agent\nimport agentkit.task\nfrom agentkit.chat.api import send\n",
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "agentkit-memory"\ndependencies = ["agentkit", "agentkit-task>=0.1"]\n'
        '[project.optional-dependencies]\nextra = ["agentkit-review"]\n',
        encoding="utf-8",
    )

    actual = scan_layering_violations(tmp_path)
    assert actual == {
        "pyproject.toml": frozenset({"dep:agentkit-review", "dep:agentkit-task"}),
        "src/agentkit/memory/bad.py": frozenset(
            {
                "import:agentkit-chat",
                "import:agentkit-task",
                "text:agentkit-chat",
                "text:agentkit-task",
            }
        ),
    }


def test_detects_dynamic_importlib_and_dunder_import(tmp_path: Path) -> None:
    pkg = tmp_path / "src" / "agentkit" / "memory"
    pkg.mkdir(parents=True)
    (pkg / "helper_plugin.py").write_text(
        '"""Background helper protocol adapter."""\n'
        "from importlib import import_module as load_mod\n"
        'mod = load_mod(".sub", "agentkit.helper")\n'
        'peer = __import__("agentkit.review.cli")\n',
        encoding="utf-8",
    )

    actual = scan_layering_violations(tmp_path)
    assert actual == {
        "src/agentkit/memory/helper_plugin.py": frozenset(
            {
                "import:agentkit-helper",
                "import:agentkit-review",
                "text:agentkit-helper",
                "text:agentkit-review",
            }
        ),
    }


def test_detects_forbidden_name_mentions(tmp_path: Path) -> None:
    (tmp_path / "src/agentkit/assets/memory/skills" / "agentkit-memory").mkdir(
        parents=True
    )
    (
        tmp_path / "src/agentkit/assets/memory/skills" / "agentkit-memory" / "SKILL.md"
    ).write_text(
        "Use agentkit hooks; avoid magentkit-tasks; leak AGENTKIT_TASK_ROOT here.\n",
        encoding="utf-8",
    )
    (tmp_path / "src/agentkit/assets/memory/hooks").mkdir(parents=True)
    (tmp_path / "src/agentkit/assets/memory/hooks" / "run.json").write_text(
        '{"cmd": "agentkit-chat-notify"}\n',
        encoding="utf-8",
    )
    (tmp_path / "src" / "agentkit" / "memory").mkdir(parents=True)
    (tmp_path / "src" / "agentkit" / "memory" / "helper_plugin.py").write_text(
        '"""Protocol-only background helper plugin."""\n',
        encoding="utf-8",
    )

    actual = scan_layering_violations(tmp_path)
    assert actual == {
        "src/agentkit/assets/memory/hooks/run.json": frozenset({"text:agentkit-chat"}),
        "src/agentkit/assets/memory/skills/agentkit-memory/SKILL.md": frozenset(
            {"text:agentkit-task"}
        ),
    }


def test_stale_known_violations_entry_fails(tmp_path: Path) -> None:
    (tmp_path / "src" / "agentkit" / "memory").mkdir(parents=True)
    (tmp_path / "src" / "agentkit" / "memory" / "clean.py").write_text(
        "import agentkit.agent\n",
        encoding="utf-8",
    )

    stale = {"src/agentkit/memory/clean.py": frozenset({"import:agentkit-helper"})}
    try:
        assert_layering_matches(tmp_path, stale)
    except AssertionError as exc:
        msg = str(exc)
        assert "Stale KNOWN_VIOLATIONS" in msg
        assert "src/agentkit/memory/clean.py: import:agentkit-helper" in msg
    else:
        raise AssertionError("Expected stale KNOWN_VIOLATIONS entry to fail")


def test_scans_hooks_rs_and_cargo_deps_skipping_target(tmp_path: Path) -> None:
    (tmp_path / "hooks-rs/memory" / "src").mkdir(parents=True)
    (tmp_path / "hooks-rs/memory" / "target" / "debug").mkdir(parents=True)
    (tmp_path / "hooks-rs/memory" / "target" / "debug" / "gen.rs").write_text(
        "// agentkit task ignored inside target\n", encoding="utf-8"
    )
    (tmp_path / "hooks-rs/memory" / "Cargo.toml").write_text(
        '[package]\nname = "g"\n[dependencies]\n'
        'alias = { package = "agentkit-task", version = "0.1" }\n'
        '[target."cfg(unix)".dev-dependencies]\nagentkit-review = "0.1"\n',
        encoding="utf-8",
    )
    (tmp_path / "hooks-rs/memory" / "src" / "main.rs").write_text(
        "// touches agentkit-chat\n", encoding="utf-8"
    )

    actual = scan_layering_violations(tmp_path)
    assert actual == {
        "hooks-rs/memory/Cargo.toml": frozenset(
            {
                "dep:agentkit-review",
                "dep:agentkit-task",
                "text:agentkit-review",
                "text:agentkit-task",
            }
        ),
        "hooks-rs/memory/src/main.rs": frozenset({"text:agentkit-chat"}),
    }


def test_allowed_file_token_permits_only_protocol_attr_in_helper_plugin(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "src" / "agentkit" / "memory"
    pkg.mkdir(parents=True)
    (pkg / "helper_plugin.py").write_text(
        'class _More:\n    agentkit_helper_control: str = "more_requests"\n',
        encoding="utf-8",
    )
    assert scan_layering_violations(tmp_path) == {}

    (pkg / "other.py").write_text(
        'agentkit_helper_control = "more_requests"\n',
        encoding="utf-8",
    )
    assert scan_layering_violations(tmp_path) == {
        "src/agentkit/memory/other.py": frozenset({"text:agentkit-helper"}),
    }
