"""Repository structural ratchets: file size cap, cross-test imports, private attrs."""

from __future__ import annotations

import ast
import functools
from pathlib import Path

from agentkit.chat import Core, Router

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_FILE_BYTES = 20_480

# Exact module names override prefix rules ending with `*` (longest prefix wins).
MODULE_LAYERS: dict[str, int] = {
    # 0: shared leaves
    "_constants": 0,
    "_validate": 0,
    "_outbound_text": 0,
    "_bounded": 0,
    "_lifecycle": 0,
    "_fsio": 0,
    "_subprocess": 0,
    "_rpc": 0,
    "_attachments": 0,
    "_leak_guard": 0,
    "_voice_part": 0,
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


def _python_files(directory: str) -> list[Path]:
    return sorted((REPO_ROOT / directory).rglob("*.py"))


@functools.cache
def _parsed_tests() -> dict[str, ast.Module]:
    return {
        path.relative_to(REPO_ROOT).as_posix(): ast.parse(path.read_text("utf-8"))
        for path in _python_files("tests/chat")
    }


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


def _imported_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        names = [node.module or ""]
        if node.module in ("tests", "tests.chat", None):
            names += [alias.name for alias in node.names]
        return names
    if isinstance(node, ast.Call):
        func = node.func
        callee = getattr(func, "id", None) or getattr(func, "attr", None)
        if callee in ("import_module", "__import__"):
            return [_string_arg(node, 0, "name") or ""]
    return []


def _is_foreign_private(node: ast.Attribute) -> bool:
    return (
        node.attr.startswith("_")
        and not (node.attr.startswith("__") and node.attr.endswith("__"))
        and not (isinstance(node.value, ast.Name) and node.value.id in ("self", "cls"))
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


def _layer_rule(module: str) -> str | None:
    """Return the exact rule for `module`, else its longest `prefix*` rule."""
    if module in MODULE_LAYERS:
        return module
    prefixes = [
        rule
        for rule in MODULE_LAYERS
        if rule.endswith("*") and module.startswith(rule[:-1])
    ]
    return max(prefixes, key=len, default=None)


def test_repo_file_size_cap() -> None:
    files = [
        *_python_files("src/agentkit/chat"),
        *_python_files("tests/chat"),
        REPO_ROOT / "docs/chat.md",
    ]
    assert [str(path) for path in files if path.stat().st_size > MAX_FILE_BYTES] == []


def test_repo_tests_do_not_import_other_tests() -> None:
    assert [
        f"{path}: {name}"
        for path, tree in _parsed_tests().items()
        for node in ast.walk(tree)
        for name in _imported_names(node)
        if any(part.startswith("test_") for part in name.split("."))
    ] == []


def test_repo_tests_do_not_use_private_attributes() -> None:
    assert [
        f"{path}:{node.lineno}: {node.attr}"
        for path, tree in _parsed_tests().items()
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and _is_foreign_private(node)
    ] == []


def test_repo_import_layer_order() -> None:
    modules = {path.stem: path for path in _python_files("src/agentkit/chat")}
    rules = {name: _layer_rule(name) for name in modules}
    assert [name for name, rule in rules.items() if rule is None] == []
    assert set(MODULE_LAYERS) - set(rules.values()) == set()
    layers = {name: MODULE_LAYERS[rule] for name, rule in rules.items() if rule}
    assert [
        f"{name} (L{layers[name]}) -> {dep} (L{layers[dep]})"
        for name, path in modules.items()
        for dep in sorted(_runtime_internal_imports(path.read_text("utf-8")))
        if (name, dep) not in LAZY_ENTRYPOINT_IMPORTS
        and layers.get(dep, 0) > layers[name]
    ] == []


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
