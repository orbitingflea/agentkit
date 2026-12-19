"""Structural guards: file-size cap, acyclic module layers, and S2 single-writer."""

from __future__ import annotations

import ast
import os
from collections.abc import Mapping
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_FILE_BYTES = 20_480

# Temporary pre-W0b/W2b allowlist for the 5 existing oversized test files.
KNOWN_OVERSIZED: frozenset[str] = frozenset()

# Target acyclic layer table (strictly downward: importer layer > imported layer).
MODULE_LAYERS: dict[str, int] = {
    "__init__": 0,
    "_fs": 1,
    "_config": 1,
    "_launch": 1,
    "_reply": 1,
    "_transcript": 2,
    "_root": 2,
    "_slots": 2,
    "_agent": 2,
    "_deliver": 2,
    "_batch": 3,
    "_stateful": 4,
    "_stateless": 4,
    "_cli": 5,
}

KNOWN_LAYER_VIOLATIONS: frozenset[tuple[str, str]] = frozenset()

# S2 single-writer owners: Batch (_batch.py) and Root.save / Root.scan (_root.py).
_S2_ALLOWED_MODULES: frozenset[str] = frozenset({"_batch"})
_S2_ALLOWED_OWNERS: frozenset[tuple[str, str]] = frozenset(
    {
        ("_root", "Root.save"),
        ("_root", "Root.scan"),
    }
)
KNOWN_S2_VIOLATIONS: frozenset[tuple[str, str]] = frozenset()

_SIZE_SCAN_DIRS = (
    "src/agentkit/helper",
    "tests/helper",
    "hooks-rs/helper",
    "src/agentkit/assets/helper",
)
_SIZE_SUFFIXES = frozenset(
    {".py", ".rs", ".json", ".toml", ".md", ".service", ".timer"}
)
_SIZE_SKIP_FILES = frozenset({"Cargo.lock"})
_SKIP_DIRS = frozenset(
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
_STATE_WRITE_CALLS = frozenset({"save_state", "save"})
_RAW_WRITE_CALLS = frozenset(
    {
        "_atomic_write_json",
        "atomic_write_json",
        "open",
        "replace",
        "write_bytes",
        "write_text",
    }
)
_STATE_FILENAMES = frozenset({"state.json", "state.tmp"})


def _iter_checked_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for rel_dir in _SIZE_SCAN_DIRS:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            cur = Path(dirpath)
            rel_parts = cur.relative_to(root).parts
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in _SKIP_DIRS
                and not d.endswith(".egg-info")
                and (*rel_parts, d) != ("hooks-rs", "target")
            )
            for fname in sorted(filenames):
                if fname in _SIZE_SKIP_FILES:
                    continue
                path = cur / fname
                if path.suffix.lower() in _SIZE_SUFFIXES and path.is_file():
                    found.append(path)
    return found


def find_oversized_files(
    root: Path,
    *,
    max_bytes: int = MAX_FILE_BYTES,
    allowed: frozenset[str] = KNOWN_OVERSIZED,
) -> dict[str, int]:
    violations: dict[str, int] = {}
    for path in _iter_checked_files(root):
        rel = path.relative_to(root).as_posix()
        size = path.stat().st_size
        if size > max_bytes and rel not in allowed:
            violations[rel] = size
    return violations


def _internal_imports(
    tree: ast.AST,
    present_modules: frozenset[str],
) -> set[str]:
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "agentkit.helper":
                    targets.add("__init__")
                elif alias.name.startswith("agentkit.helper."):
                    targets.add(alias.name.split(".", 3)[2])
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                if node.module:
                    targets.add(node.module.split(".", 1)[0])
                else:
                    for alias in node.names:
                        if alias.name in present_modules:
                            targets.add(alias.name)
                        else:
                            targets.add("__init__")
            elif node.module == "agentkit.helper":
                for alias in node.names:
                    if alias.name in present_modules:
                        targets.add(alias.name)
                    else:
                        targets.add("__init__")
            elif node.module and node.module.startswith("agentkit.helper."):
                targets.add(node.module.split(".", 3)[2])
    return targets


def find_layer_violations(
    pkg_dir: Path,
    *,
    layers: Mapping[str, int] = MODULE_LAYERS,
    allowed: frozenset[tuple[str, str]] = KNOWN_LAYER_VIOLATIONS,
) -> list[str]:
    py_files = sorted(pkg_dir.glob("*.py"))
    present = frozenset(p.stem for p in py_files)
    violations: list[str] = []
    for path in py_files:
        mod = path.stem
        if mod not in layers:
            violations.append(f"undeclared module layer: {mod}")
            continue
        tree = ast.parse(path.read_bytes(), filename=str(path))
        for dst in sorted(_internal_imports(tree, present)):
            if dst == mod:
                continue
            if dst not in layers:
                violations.append(f"undeclared import target: {mod} -> {dst}")
                continue
            if layers[mod] <= layers[dst] and (mod, dst) not in allowed:
                violations.append(
                    f"layer violation: {mod}(L{layers[mod]}) -> {dst}(L{layers[dst]})"
                )
    return violations


def _expr_has_state_filename(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and sub.value in _STATE_FILENAMES:
            return True
    return False


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


class _StateWriteVisitor(ast.NodeVisitor):
    def __init__(self, mod: str) -> None:
        self.mod = mod
        self.scope: list[str] = []
        self.writes: list[tuple[str, int, str]] = []

    def _qualname(self) -> str:
        return ".".join(self.scope) if self.scope else "<module>"

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_Call(self, node: ast.Call) -> None:
        name = _call_name(node)
        if name in _STATE_WRITE_CALLS:
            self.writes.append((self._qualname(), node.lineno, name))
        elif name in _RAW_WRITE_CALLS and _expr_has_state_filename(node):
            is_read_open = (
                name == "open"
                and (
                    len(node.args) < 2
                    or (
                        isinstance(node.args[1], ast.Constant)
                        and isinstance(node.args[1].value, str)
                        and "r" in node.args[1].value
                        and "+" not in node.args[1].value
                    )
                )
                and not any(
                    kw.arg == "mode"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                    and any(ch in kw.value.value for ch in ("w", "a", "x", "+"))
                    for kw in node.keywords
                )
            )
            if not is_read_open:
                self.writes.append((self._qualname(), node.lineno, f"raw:{name}"))
        self.generic_visit(node)


def find_s2_violations(
    pkg_dir: Path,
    *,
    allowed: frozenset[tuple[str, str]] = KNOWN_S2_VIOLATIONS,
) -> list[str]:
    violations: list[str] = []
    for path in sorted(pkg_dir.glob("*.py")):
        mod = path.stem
        tree = ast.parse(path.read_bytes(), filename=str(path))
        visitor = _StateWriteVisitor(mod)
        visitor.visit(tree)
        for qualname, lineno, kind in visitor.writes:
            if mod in _S2_ALLOWED_MODULES:
                continue
            if (mod, qualname) in _S2_ALLOWED_OWNERS:
                continue
            if (mod, qualname) in allowed:
                continue
            violations.append(f"{mod}:{qualname}:{lineno} ({kind})")
    return violations


def test_file_sizes_within_20k_cap() -> None:
    violations = find_oversized_files(REPO_ROOT)
    assert not violations, f"files exceeding {MAX_FILE_BYTES} bytes: {violations}"


def test_module_layers_acyclic_and_downward() -> None:
    violations = find_layer_violations(REPO_ROOT / "src" / "agentkit" / "helper")
    assert not violations, "\n".join(violations)


def test_s2_single_state_writer_guard() -> None:
    violations = find_s2_violations(REPO_ROOT / "src" / "agentkit" / "helper")
    assert not violations, "S2 state-write violations:\n" + "\n".join(violations)


def test_file_size_guard_rejects_oversized_file(tmp_path: Path) -> None:
    src = tmp_path / "src" / "agentkit" / "helper"
    src.mkdir(parents=True)
    (src / "small.py").write_bytes(b"x" * 100)
    (src / "big.py").write_bytes(b"x" * (MAX_FILE_BYTES + 1))
    assert find_oversized_files(tmp_path, allowed=frozenset()) == {
        "src/agentkit/helper/big.py": MAX_FILE_BYTES + 1
    }


def test_layer_guard_rejects_upward_cycle_and_unknown_module(tmp_path: Path) -> None:
    pkg = tmp_path / "helper"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "_fs.py").write_text("from agentkit.helper import _cli\n", encoding="utf-8")
    (pkg / "_cli.py").write_text(
        "from agentkit.helper._fs import x\n", encoding="utf-8"
    )
    (pkg / "_rogue.py").write_text("", encoding="utf-8")
    violations = find_layer_violations(pkg, allowed=frozenset())
    assert any("_fs(L1) -> _cli(L5)" in v for v in violations)
    assert any("undeclared module layer: _rogue" in v for v in violations)


def test_s2_guard_rejects_unauthorized_state_writes(tmp_path: Path) -> None:
    pkg = tmp_path / "helper"
    pkg.mkdir()
    (pkg / "_batch.py").write_text(
        "class Batch:\n    def commit(self):\n        self.root.save(self._state)\n",
        encoding="utf-8",
    )
    (pkg / "_root.py").write_text(
        "class Root:\n"
        "    def save(self, st):\n"
        "        atomic_write_json(self.path / 'state.json', st)\n"
        "    def scan(self):\n"
        "        self.save({})\n"
        "    def sneaky(self):\n"
        "        self.save({})\n",
        encoding="utf-8",
    )
    (pkg / "_deliver.py").write_text(
        "def send(root, st):\n"
        "    save_state(root, st)\n"
        "    (root / 'state.json').write_text('{}')\n",
        encoding="utf-8",
    )
    violations = find_s2_violations(pkg, allowed=frozenset())
    assert any("_root:Root.sneaky:" in v for v in violations)
    assert any("_deliver:send:" in v and "(save_state)" in v for v in violations)
    assert any("_deliver:send:" in v and "(raw:write_text)" in v for v in violations)
    assert not any("_batch:" in v for v in violations)
    assert not any(
        "_root:Root.save:" in v or "_root:Root.scan:" in v for v in violations
    )
    with pytest.raises(AssertionError):
        assert not violations
