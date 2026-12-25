"""Structural guards: file-size cap, acyclic module layers, and S2 single-writer."""

from __future__ import annotations

import ast
import os
from collections.abc import Mapping
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_FILE_BYTES = 20_480

# Target acyclic layer table (strictly downward: importer layer > imported layer).
MODULE_LAYERS: dict[str, int] = {
    "__init__": 0,
    "_fs": 0,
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

# S2 single-writer owners: Batch (_batch.py) and Root.save / Root.scan (_root.py).
_S2_ALLOWED_MODULES: frozenset[str] = frozenset({"_batch"})
_S2_ALLOWED_OWNERS: frozenset[tuple[str, str]] = frozenset(
    {
        ("_root", "Root.save"),
        ("_root", "Root.scan"),
    }
)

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
) -> dict[str, int]:
    violations: dict[str, int] = {}
    for path in _iter_checked_files(root):
        rel = path.relative_to(root).as_posix()
        size = path.stat().st_size
        if size > max_bytes:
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
            if layers[mod] <= layers[dst]:
                violations.append(
                    f"layer violation: {mod}(L{layers[mod]}) -> {dst}(L{layers[dst]})"
                )
    return violations


def _expr_references_state(node: ast.AST, state_vars: frozenset[str]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and sub.value in _STATE_FILENAMES:
            return True
        if isinstance(sub, ast.Attribute) and sub.attr == "state_path":
            return True
        if isinstance(sub, ast.Name) and (
            sub.id == "state_path" or sub.id in state_vars
        ):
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
        self.state_vars: list[set[str]] = [set()]
        self.writes: list[tuple[str, int, str]] = []

    def _qualname(self) -> str:
        return ".".join(self.scope) if self.scope else "<module>"

    def _current_state_vars(self) -> frozenset[str]:
        return frozenset().union(*self.state_vars)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.scope.append(node.name)
        self.state_vars.append(set())
        self.generic_visit(node)
        self.state_vars.pop()
        self.scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.scope.append(node.name)
        self.state_vars.append(set())
        self.generic_visit(node)
        self.state_vars.pop()
        self.scope.pop()

    def _record_target(self, target: ast.AST, value: ast.AST) -> None:
        if isinstance(target, ast.Name):
            if _expr_references_state(value, self._current_state_vars()):
                self.state_vars[-1].add(target.id)
            else:
                self.state_vars[-1].discard(target.id)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.generic_visit(node)
        for target in node.targets:
            self._record_target(target, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.generic_visit(node)
        if node.value is not None:
            self._record_target(node.target, node.value)

    def visit_Call(self, node: ast.Call) -> None:
        name = _call_name(node)
        if name in _STATE_WRITE_CALLS:
            self.writes.append((self._qualname(), node.lineno, name))
        elif name in _RAW_WRITE_CALLS and _expr_references_state(
            node, self._current_state_vars()
        ):
            mode_arg = (
                node.args[0]
                if isinstance(node.func, ast.Attribute) and node.args
                else (node.args[1] if len(node.args) >= 2 else None)
            )
            kw_mode = next((kw.value for kw in node.keywords if kw.arg == "mode"), None)
            mode_val = kw_mode if kw_mode is not None else mode_arg
            is_read_open = name == "open" and (
                mode_val is None
                or (
                    isinstance(mode_val, ast.Constant)
                    and isinstance(mode_val.value, str)
                    and "r" in mode_val.value
                    and not any(ch in mode_val.value for ch in ("w", "a", "x", "+"))
                )
            )
            if not is_read_open:
                self.writes.append((self._qualname(), node.lineno, f"raw:{name}"))
        self.generic_visit(node)


def find_s2_violations(pkg_dir: Path) -> list[str]:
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
            violations.append(f"{mod}:{qualname}:{lineno} ({kind})")
    return violations


def test_file_sizes_within_20k_cap() -> None:
    violations = find_oversized_files(REPO_ROOT)
    assert not violations, f"files exceeding {MAX_FILE_BYTES} bytes: {violations}"


def test_module_layers_acyclic_and_downward() -> None:
    violations = find_layer_violations(REPO_ROOT / "src" / "agentkit" / "helper")
    assert not violations, "\n".join(violations)


def test_s2_single_state_writer_guard(tmp_path: Path) -> None:
    violations = find_s2_violations(REPO_ROOT / "src" / "agentkit" / "helper")
    assert not violations, "S2 state-write violations:\n" + "\n".join(violations)
    rogue = tmp_path / "_rogue.py"
    rogue.write_text(
        "def bad(root, state):\n"
        "    atomic_write_json(root.state_path, state)\n"
        "def aliased(root):\n"
        "    p = root.state_path\n"
        "    p.write_text('{}')\n"
        "def opened(root):\n"
        "    root.state_path.open('w')\n",
        encoding="utf-8",
    )
    found = find_s2_violations(tmp_path)
    assert len(found) == 3
    assert (
        any("bad" in v for v in found)
        and any("aliased" in v for v in found)
        and any("opened" in v for v in found)
    )
