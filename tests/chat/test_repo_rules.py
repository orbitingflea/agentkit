"""Repository structural ratchets: file size cap, cross-test imports, private attrs."""

from __future__ import annotations

import ast
import importlib.util
from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest

from agentkit.chat import Core, Router

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_FILE_BYTES = 20_480
_IMPORT_CALL_NAMES = frozenset({"import_module", "__import__"})

OVERSIZED_ALLOWLIST: dict[str, int] = {}

CROSS_TEST_IMPORT_ALLOWLIST: dict[str, frozenset[str]] = {}

PRIVATE_ATTR_BUDGET: dict[str, int] = {}

# Exact module names override prefix rules ending with `*` (longest prefix wins).
MODULE_LAYERS: dict[str, int] = {
    # 0: shared leaves
    "_validate": 0,
    "_bounded": 0,
    "_lifecycle": 0,
    "_fsio": 0,
    "_subprocess": 0,
    "_rpc": 0,
    "_attachments": 0,
    "_leak_guard": 0,
    # 1: types & pure helpers
    "_types": 1,
    "_listing": 1,
    "_prompts": 1,
    "_repost_guard": 1,
    "_voice_segmenter": 1,
    "testing": 1,
    # 2: storage & adapter port
    "_log": 2,
    "_store": 2,
    "_store_*": 2,
    "_adapter_port": 2,
    "_runtime_port": 2,
    "_voice_connector": 2,
    # 3: core
    "_core": 3,
    "_core_*": 3,
    # 4: router, ipc, external, commands, session, cli
    "_ipc": 4,
    "_external": 4,
    "_router": 4,
    "_router_*": 4,
    "_commands": 4,
    "_session": 4,
    "router": 4,
    "_cli": 4,
    "__main__": 4,
    # 5: frontends
    "_t3_*": 5,
    "t3code": 5,
    "_names": 5,
    "_names_*": 5,
    "_discord_*": 5,
    "_taskboard": 5,
    "discord": 5,
    "discord_voice": 5,
    "_web_*": 5,
    "web": 5,
    "_zulip_*": 5,
    "zulip": 5,
    "_wecom_*": 5,
    "wecom": 5,
    "_meeting_*": 5,
    "meeting": 5,
    "_zoom_web_*": 5,
    "zoom_web": 5,
    "_status_feed": 5,
    "_autotitle_*": 5,
    "autotitle": 5,
    # 6: app wiring, CLIs & package facade
    "_app": 6,
    "_app_*": 6,
    "_discord_cli": 6,
    "_discord_voice_cli": 6,
    "_web_cli": 6,
    "_zulip_cli": 6,
    "_wecom_cli": 6,
    "_meeting_cli": 6,
    "_zoom_web_cli": 6,
    "__init__": 6,
}

# Lazy `cli_entrypoint` re-exports in public frontend facades.
LAZY_ENTRYPOINT_IMPORTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("discord", "_discord_cli"),
        ("discord_voice", "_discord_voice_cli"),
        ("web", "_web_cli"),
        ("zulip", "_zulip_cli"),
        ("wecom", "_wecom_cli"),
        ("meeting", "_meeting_cli"),
        ("zoom_web", "_zoom_web_cli"),
    }
)

UNGATED_CORE_PUBLIC = frozenset({"close"})
UNGATED_ROUTER_PUBLIC = frozenset(
    {"close", "match_external", "snapshot", "subscribers_of", "subscriptions_for"}
)


def _is_skipped_path(path: Path) -> bool:
    return (
        "__pycache__" in path.parts
        or path.suffix in {".pyc", ".pyo"}
        or any(part.endswith(".egg-info") for part in path.parts)
    )


def _iter_sized_files(repo_root: Path) -> Iterator[Path]:
    for dirname in ("src/agentkit/chat", "tests/chat"):
        base = repo_root / dirname
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            if path.is_file() and not _is_skipped_path(path):
                yield path
    readme = repo_root / "docs/chat.md"
    if readme.is_file():
        yield readme


def _iter_test_files(repo_root: Path) -> Iterator[Path]:
    tests_dir = repo_root / "tests/chat"
    if not tests_dir.is_dir():
        return
    for path in sorted(tests_dir.rglob("*.py")):
        if path.is_file() and not _is_skipped_path(path):
            yield path


def _test_module_name(target: str) -> str | None:
    return next((p for p in target.split(".") if p.startswith("test_")), None)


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
        pkg = _string_arg(call, 1, "package")
        if pkg:
            try:
                return importlib.util.resolve_name(target, pkg)
            except (ImportError, ValueError):
                return None
        return target.lstrip(".") or None
    return target


def collect_oversized_files(
    repo_root: Path, *, max_bytes: int = MAX_FILE_BYTES
) -> dict[str, int]:
    """Return `{rel_path: size}` for every tracked file exceeding `max_bytes`."""
    found: dict[str, int] = {}
    for path in _iter_sized_files(repo_root):
        size = path.stat().st_size
        if size > max_bytes:
            found[path.relative_to(repo_root).as_posix()] = size
    return found


def collect_cross_test_imports(repo_root: Path) -> dict[str, frozenset[str]]:
    """Return `{rel_path: frozenset(test_modules)}` for imports of `test_*` in `tests/`."""
    found: dict[str, frozenset[str]] = {}
    for path in _iter_test_files(repo_root):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        targets: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mod = _test_module_name(alias.name)
                    if mod is not None:
                        targets.add(mod)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    mod = _test_module_name(node.module)
                    if mod is not None:
                        targets.add(mod)
                if node.module in ("tests", "tests.chat") or (
                    node.level > 0 and not node.module
                ):
                    for alias in node.names:
                        mod = _test_module_name(alias.name)
                        if mod is not None:
                            targets.add(mod)
            elif isinstance(node, ast.Call):
                raw = _dynamic_import_target(node)
                if raw is not None:
                    mod = _test_module_name(raw)
                    if mod is not None:
                        targets.add(mod)
        if targets:
            found[path.relative_to(repo_root).as_posix()] = frozenset(targets)
    return found


def count_private_attrs(source: str) -> int:
    """Count `obj._attr` reads/writes excluding `self`, `cls`, and `__dunder__`."""
    tree = ast.parse(source)
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("_") and not (
                attr.startswith("__") and attr.endswith("__")
            ):
                if isinstance(node.value, ast.Name) and node.value.id in (
                    "self",
                    "cls",
                ):
                    continue
                count += 1
    return count


def collect_private_attrs(repo_root: Path) -> dict[str, int]:
    """Return `{rel_path: count}` for every file under `tests/` with private attrs."""
    found: dict[str, int] = {}
    for path in _iter_test_files(repo_root):
        count = count_private_attrs(path.read_text(encoding="utf-8"))
        if count:
            found[path.relative_to(repo_root).as_posix()] = count
    return found


def assert_file_size_cap(
    repo_root: Path,
    allowlist: Mapping[str, int],
    *,
    max_bytes: int = MAX_FILE_BYTES,
) -> None:
    oversized = collect_oversized_files(repo_root, max_bytes=max_bytes)
    violations: list[str] = []
    for rel, size in sorted(oversized.items()):
        cap = allowlist.get(rel)
        if cap is None:
            violations.append(f"  {rel}: {size} bytes > {max_bytes}")
        elif size > cap:
            violations.append(f"  {rel}: {size} bytes > allowlist cap {cap}")
    for rel in sorted(allowlist):
        if rel not in oversized:
            violations.append(f"  stale OVERSIZED_ALLOWLIST entry: {rel}")
    if violations:
        raise AssertionError("File size cap violations:\n" + "\n".join(violations))


def assert_cross_test_imports(
    repo_root: Path, allowlist: Mapping[str, frozenset[str]]
) -> None:
    actual = collect_cross_test_imports(repo_root)
    violations: list[str] = []
    for rel in sorted(actual.keys() | allowlist.keys()):
        got = actual.get(rel, frozenset())
        allowed = allowlist.get(rel, frozenset())
        if rel in allowlist and not allowed:
            violations.append(
                f"  stale CROSS_TEST_IMPORT_ALLOWLIST in {rel}: empty set"
            )
        extra = sorted(got - allowed)
        stale = sorted(allowed - got)
        if extra:
            violations.append(f"  {rel}: {', '.join(extra)}")
        if stale:
            violations.append(
                f"  stale CROSS_TEST_IMPORT_ALLOWLIST in {rel}: {', '.join(stale)}"
            )
    if violations:
        raise AssertionError(
            "Cross-test import ratchet violations:\n" + "\n".join(violations)
        )


def assert_private_attr_budget(repo_root: Path, budgets: Mapping[str, int]) -> None:
    actual = collect_private_attrs(repo_root)
    violations: list[str] = []
    for rel in sorted(actual.keys() | budgets.keys()):
        count = actual.get(rel, 0)
        budget = budgets.get(rel, 0)
        if rel in budgets and budget <= 0:
            violations.append(
                f"  stale PRIVATE_ATTR_BUDGET in {rel}: budget {budget} <= 0"
            )
        if count > budget:
            violations.append(f"  {rel}: {count} private attrs > budget {budget}")
        elif rel in budgets and count < budget:
            violations.append(
                f"  stale PRIVATE_ATTR_BUDGET in {rel}: actual {count} < budget {budget}"
            )
    if violations:
        raise AssertionError(
            "Private attribute budget violations:\n" + "\n".join(violations)
        )


def _runtime_internal_imports(source: str) -> set[str]:
    """Return `agentkit.chat.<mod>` targets imported outside `if TYPE_CHECKING:` blocks."""
    tree = ast.parse(source)
    deps: set[str] = set()
    for top in tree.body:
        if (
            isinstance(top, ast.If)
            and isinstance(top.test, ast.Name)
            and top.test.id == "TYPE_CHECKING"
        ):
            continue
        for node in ast.walk(top):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("agentkit.chat."):
                        deps.add(alias.name.split(".")[2])
            elif (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and node.module
                and node.module.startswith("agentkit.chat.")
            ):
                deps.add(node.module.split(".")[2])
    return deps


def _resolve_module_layers(
    modules: set[str], layers: Mapping[str, int]
) -> tuple[dict[str, int], list[str]]:
    """Resolve each module to a layer using exact keys first, then longest `prefix*`."""
    exact = {k: v for k, v in layers.items() if not k.endswith("*")}
    prefixes = sorted(
        ((k[:-1], k, v) for k, v in layers.items() if k.endswith("*")),
        key=lambda item: -len(item[0]),
    )
    resolved: dict[str, int] = {}
    used_rules: set[str] = set()
    violations: list[str] = []
    for mod in sorted(modules):
        if mod in exact:
            resolved[mod] = exact[mod]
            used_rules.add(mod)
            continue
        matched = next(
            (
                (rule_key, layer)
                for pfx, rule_key, layer in prefixes
                if mod.startswith(pfx)
            ),
            None,
        )
        if matched is None:
            violations.append(f"  unmapped module in MODULE_LAYERS: {mod}")
        else:
            rule_key, layer = matched
            resolved[mod] = layer
            used_rules.add(rule_key)
    for rule_key in sorted(layers.keys() - used_rules):
        violations.append(f"  stale MODULE_LAYERS entry: {rule_key}")
    return resolved, violations


def assert_import_layer_order(
    repo_root: Path,
    layers: Mapping[str, int],
    *,
    lazy_exceptions: frozenset[tuple[str, str]] = LAZY_ENTRYPOINT_IMPORTS,
) -> None:
    pkg_dir = repo_root / "src" / "agentkit" / "chat"
    modules = {
        path.stem: path
        for path in sorted(pkg_dir.glob("*.py"))
        if path.is_file() and not _is_skipped_path(path)
    }
    resolved, violations = _resolve_module_layers(set(modules), layers)
    for mod, path in sorted(modules.items()):
        src_layer = resolved.get(mod)
        if src_layer is None:
            continue
        for dep in sorted(_runtime_internal_imports(path.read_text(encoding="utf-8"))):
            if dep == mod or (mod, dep) in lazy_exceptions:
                continue
            dep_layer = resolved.get(dep)
            if dep_layer is not None and dep_layer > src_layer:
                violations.append(
                    f"  upward import: {mod} (L{src_layer}) -> {dep} (L{dep_layer})"
                )
    if violations:
        raise AssertionError("Import layer violations:\n" + "\n".join(violations))


def _write(root: Path, rel: str, content: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_repo_file_size_cap() -> None:
    assert_file_size_cap(REPO_ROOT, OVERSIZED_ALLOWLIST)


def test_repo_cross_test_import_ratchet() -> None:
    assert_cross_test_imports(REPO_ROOT, CROSS_TEST_IMPORT_ALLOWLIST)


def test_repo_private_attr_ratchet() -> None:
    assert_private_attr_budget(REPO_ROOT, PRIVATE_ATTR_BUDGET)


def test_repo_import_layer_order() -> None:
    assert_import_layer_order(REPO_ROOT, MODULE_LAYERS)


def test_repo_public_core_and_router_methods_are_gated() -> None:
    for cls, exempt in ((Core, UNGATED_CORE_PUBLIC), (Router, UNGATED_ROUTER_PUBLIC)):
        ungated = [
            name
            for name in dir(cls)
            if not name.startswith("_")
            and name not in exempt
            and not isinstance(getattr(cls, name), property)
            and callable(getattr(cls, name))
            and getattr(getattr(cls, name), "__gated__", False) is not True
        ]
        assert ungated == [], f"Ungated public methods on {cls.__name__}: {ungated}"


def test_file_size_cap_rejects_unlisted_growth_and_stale_entries(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "src/agentkit/chat/big.py", "x = 1\n" * 4000)
    _write(tmp_path, "src/agentkit/chat/small.py", "x = 1\n")
    big_size = (tmp_path / "src/agentkit/chat/big.py").stat().st_size
    with pytest.raises(AssertionError, match="src/agentkit/chat/big.py"):
        assert_file_size_cap(tmp_path, {})
    with pytest.raises(AssertionError, match="allowlist cap"):
        assert_file_size_cap(tmp_path, {"src/agentkit/chat/big.py": big_size - 1})
    with pytest.raises(AssertionError, match="stale OVERSIZED_ALLOWLIST"):
        assert_file_size_cap(
            tmp_path,
            {
                "src/agentkit/chat/big.py": big_size,
                "src/agentkit/chat/small.py": 25_000,
            },
        )
    assert_file_size_cap(tmp_path, {"src/agentkit/chat/big.py": big_size})


def test_cross_test_import_ratchet_rejects_static_and_dynamic(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "tests/chat/test_a.py",
        (
            "import importlib\n"
            "from test_b import helper\n"
            "from tests.chat import test_d\n"
            "from . import test_e\n"
            "from .test_f import x\n"
            'importlib.import_module("tests.test_c")\n'
            'importlib.import_module(".test_g", package="tests")\n'
            'importlib.import_module("..test_h", package="tests.support")\n'
            'importlib.import_module("..test_bad", package="tests")\n'
        ),
    )
    _write(tmp_path, "tests/chat/test_ok.py", "from support.chat import chat\n")
    expected = frozenset(
        {"test_b", "test_c", "test_d", "test_e", "test_f", "test_g", "test_h"}
    )
    assert collect_cross_test_imports(tmp_path) == {"tests/chat/test_a.py": expected}
    with pytest.raises(
        AssertionError,
        match="tests/chat/test_a.py: test_b, test_c, test_d, test_e, test_f, test_g, test_h",
    ):
        assert_cross_test_imports(tmp_path, {})
    with pytest.raises(AssertionError, match="stale CROSS_TEST_IMPORT_ALLOWLIST"):
        assert_cross_test_imports(
            tmp_path, {"tests/chat/test_a.py": expected | {"test_stale"}}
        )
    with pytest.raises(AssertionError, match="empty set"):
        assert_cross_test_imports(
            tmp_path,
            {"tests/chat/test_a.py": expected, "tests/chat/test_ok.py": frozenset()},
        )
    assert_cross_test_imports(tmp_path, {"tests/chat/test_a.py": expected})


def test_private_attr_ratchet_counts_non_self_and_enforces_budget(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path,
        "tests/chat/test_sample.py",
        (
            "class C:\n"
            "    def m(self, cls, other):\n"
            "        _ = self._ok\n"
            "        _ = cls._ok\n"
            "        _ = other.__dunder__\n"
            "        return (other._one, other._two)\n"
        ),
    )
    assert collect_private_attrs(tmp_path) == {"tests/chat/test_sample.py": 2}
    with pytest.raises(AssertionError, match="2 private attrs > budget 1"):
        assert_private_attr_budget(tmp_path, {"tests/chat/test_sample.py": 1})
    with pytest.raises(AssertionError, match="stale PRIVATE_ATTR_BUDGET"):
        assert_private_attr_budget(tmp_path, {"tests/chat/test_sample.py": 3})
    with pytest.raises(AssertionError, match="budget 0 <= 0"):
        assert_private_attr_budget(
            tmp_path, {"tests/chat/test_sample.py": 2, "tests/chat/test_clean.py": 0}
        )
    with pytest.raises(AssertionError, match="budget -1 <= 0"):
        assert_private_attr_budget(
            tmp_path, {"tests/chat/test_sample.py": 2, "tests/chat/test_clean.py": -1}
        )
    assert_private_attr_budget(tmp_path, {"tests/chat/test_sample.py": 2})


def test_import_layer_order_rejects_upward_and_unmapped(tmp_path: Path) -> None:
    _write(tmp_path, "src/agentkit/chat/_leaf.py", "from agentkit.chat._top import X\n")
    _write(tmp_path, "src/agentkit/chat/_top.py", "X = 1\n")
    with pytest.raises(AssertionError, match="upward import: _leaf"):
        assert_import_layer_order(
            tmp_path, {"_leaf": 0, "_top": 1}, lazy_exceptions=frozenset()
        )
    with pytest.raises(AssertionError, match="unmapped module"):
        assert_import_layer_order(tmp_path, {"_top": 1}, lazy_exceptions=frozenset())


def test_import_layer_order_prefix_rules_and_overrides(tmp_path: Path) -> None:
    _write(tmp_path, "src/agentkit/chat/_core_a.py", "X = 1\n")
    _write(
        tmp_path,
        "src/agentkit/chat/_discord_io.py",
        "from agentkit.chat._core_a import X\n",
    )
    _write(
        tmp_path,
        "src/agentkit/chat/_discord_cli.py",
        "from agentkit.chat._discord_io import X\n",
    )
    rules = {"_core_*": 3, "_discord_*": 5, "_discord_cli": 6}
    assert_import_layer_order(tmp_path, rules, lazy_exceptions=frozenset())

    with pytest.raises(AssertionError, match="stale MODULE_LAYERS entry: _unused_\\*"):
        assert_import_layer_order(
            tmp_path, {**rules, "_unused_*": 2}, lazy_exceptions=frozenset()
        )

    _write(
        tmp_path,
        "src/agentkit/chat/_discord_io.py",
        "from agentkit.chat._discord_cli import X\n",
    )
    with pytest.raises(
        AssertionError,
        match=r"upward import: _discord_io \(L5\) -> _discord_cli \(L6\)",
    ):
        assert_import_layer_order(tmp_path, rules, lazy_exceptions=frozenset())
