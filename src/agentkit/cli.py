"""Single command for agentkit. Import optional adapters only on demand."""

import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path

from agentkit import __version__
from agentkit.modules import MODULES, enabled, is_background_command

SETTINGS = {
    "sync": "Apply agent settings.",
    "check": "Check agent settings.",
    "hooks": "Manage hooks and session inboxes.",
}


def _settings(command: str, args: list[str]) -> int:
    root = Path(__file__).resolve().parent
    env = os.environ.copy()
    runner = shutil.which("agentkit-hooks-runner")
    if runner:
        env.setdefault("AGENTKIT_HOOKS_RUNNER_BIN", runner)
    node = shutil.which("node")
    if not node:
        raise ValueError("install Node.js 24 to manage agent settings")
    if command == "hooks":
        script = root / "_sync/hooks/cli.ts"
    else:
        env["AGENTKIT_ASSETS_DIR"] = str(root / "assets")
        script = root / "_sync/sync/cli.ts"
        args = [command, *args]
    return subprocess.call([node, str(script), *args], env=env)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args == ["--version"]:
        print(__version__)
        return 0
    name = args[0] if args else ""
    try:
        if name in SETTINGS:
            return _settings(name, args[1:])
        active = enabled(Path.home())
    except (TypeError, ValueError) as exc:
        print(f"agentkit: {exc}", file=sys.stderr)
        return 2
    if name not in MODULES:
        from agentkit.agent._cli import main as run

        commands = {k: v for k, v in MODULES.items() if k in active}
        return run(args, extra_commands=commands | SETTINGS)
    rest = args[1:]
    if name not in active:
        if is_background_command(name, rest):
            return 0
        print(f"agentkit: {name} is disabled", file=sys.stderr)
        return 2
    module = import_module(f"agentkit.{name}._cli")
    if name in ("helper", "chat", "review"):
        return module.entrypoint(rest)
    return module.main(rest)
