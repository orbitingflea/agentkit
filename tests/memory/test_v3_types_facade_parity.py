"""Export parity and leaf-module boundary tests for the v3 types facade split."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import agentkit.memory
from agentkit.memory import _types

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_public_all_exports_exist_and_are_unique() -> None:
    assert agentkit.memory.__all__
    assert len(set(agentkit.memory.__all__)) == len(agentkit.memory.__all__)
    for name in agentkit.memory.__all__:
        assert hasattr(
            agentkit.memory, name
        ), f"agentkit memory missing __all__ export {name!r}"


def test_types_reexports_preserve_object_identity() -> None:
    init_path = _REPO_ROOT / "src" / "agentkit" / "memory" / "__init__.py"
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    reexported: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "agentkit.memory._types":
            reexported.extend(alias.asname or alias.name for alias in node.names)
    assert reexported
    for name in reexported:
        assert hasattr(_types, name), f"agentkit.memory._types missing {name!r}"
        assert hasattr(
            agentkit.memory, name
        ), f"agentkit memory missing re-export {name!r}"
        assert getattr(agentkit.memory, name) is getattr(_types, name)


def test_types_module_has_no_internal_agentkit_memory_imports() -> None:
    types_path = _REPO_ROOT / "src" / "agentkit" / "memory" / "_types.py"
    tree = ast.parse(types_path.read_text(encoding="utf-8"), filename=str(types_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("agentkit.memory")
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert node.module is None or not node.module.startswith("agentkit.memory")


def test_submodule_first_imports_succeed_without_cycles() -> None:
    src_dir = str(_REPO_ROOT / "src")
    existing = os.environ.get("PYTHONPATH")
    env = {
        **os.environ,
        "PYTHONPATH": f"{src_dir}{os.pathsep}{existing}" if existing else src_dir,
    }
    for mod_name in (
        "agentkit.memory._types",
        "agentkit.memory._config",
        "agentkit.memory._store",
        "agentkit.memory._compactor",
        "agentkit.memory._publish",
    ):
        proc = subprocess.run(
            [sys.executable, "-c", f"import {mod_name}"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc.returncode == 0, f"import {mod_name} failed: {proc.stderr}"


def test_extracted_types_preserve_hierarchy_and_properties(tmp_path: Path) -> None:
    assert issubclass(agentkit.memory.GateError, agentkit.memory.ValidationError)
    assert issubclass(
        agentkit.memory.ValidationError, agentkit.memory.AgentKitMemoryError
    )
    assert issubclass(agentkit.memory.ConfigError, agentkit.memory.AgentKitMemoryError)
    assert issubclass(
        agentkit.memory.ConflictError, agentkit.memory.AgentKitMemoryError
    )
    assert issubclass(
        agentkit.memory.ExternalMutationError, agentkit.memory.AgentKitMemoryError
    )

    synced = tmp_path / "synced"
    local = tmp_path / "local"
    layout = agentkit.memory.StoreLayout(synced=synced, local=local)
    assert layout.is_configured is True
    assert layout.pool_root(agentkit.memory.Pool.SYNCED) == synced
    assert layout.pool_root(agentkit.memory.Pool.LOCAL) == local

    rev = agentkit.memory.RevisionMarker(mtime_ns=1, size=2, sha256="abc")
    entry = agentkit.memory.CatalogEntry(
        id="s-0123456789a",
        pool=agentkit.memory.Pool.SYNCED,
        keywords="k1, k2",
        summary="sum",
        revision=rev,
    )
    assert entry.catalog_line == "k1, k2 | sum"
    assert agentkit.memory.LintReport(pools=(), items_checked=0, issues=()).ok is True
    assert agentkit.memory.ReadFreshness("s1", (), ()).has_changes is False
    assert agentkit.memory.ReadFreshness("s1", (entry,), ()).has_changes is True
