"""Single command for agentkit. Import optional adapters only on demand."""

import sys
from collections.abc import Sequence
from pathlib import Path

from agentkit import __version__

SETTINGS = {
    "sync": "Apply agent settings.",
    "check": "Check agent settings.",
    "hooks": "Manage hooks and session inboxes.",
}
UTILITIES = {
    "doctor": "Diagnose config, runtimes, sync, helpers, and agents.",
}


def _settings(command: str, args: list[str]) -> int:
    import os
    import subprocess

    from agentkit.agent import _platform as platform_mod

    root = Path(__file__).resolve().parent
    env = os.environ.copy()
    runner = platform_mod.find_command("agentkit-hooks-runner")
    if runner:
        env.setdefault("AGENTKIT_HOOKS_RUNNER_BIN", runner)
    node = platform_mod.find_command("node")
    if not node:
        raise ValueError("install Node.js 24 to manage agent settings")
    if platform_mod.IS_WINDOWS:
        git_path = platform_mod.find_command("git", is_windows=True)
        env["PATH"] = platform_mod.clean_windows_path(
            env.get("PATH", ""),
            prepend_dir=os.path.dirname(git_path) if git_path else None,
        )
        env["NoDefaultCurrentDirectoryInExePath"] = "1"
    if command == "hooks":
        script = root / "_sync/hooks/cli.ts"
    else:
        env["AGENTKIT_ASSETS_DIR"] = str(root / "assets")
        script = root / "_sync/sync/cli.ts"
        args = [command, *args]
    return subprocess.call([node, str(script), *args], env=env)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if sys.platform == "win32" and argv is None:
        program = Path(sys.argv[0])
        if program.stem.lower() == "git":
            from agentkit.review._git_windows import run_as_git

            return run_as_git(args, program.parent)
    if args == ["--version"]:
        print(__version__)
        return 0
    name = args[0] if args else ""
    from agentkit.modules import (
        MODULES,
        WINDOWS_MODULES,
        enabled,
        is_background_command,
    )

    commands = MODULES | SETTINGS | UTILITIES
    if sys.platform == "win32":
        unsupported = {"hooks", *MODULES} - WINDOWS_MODULES
        if name in unsupported:
            print(f"agentkit: {name} is not supported on Windows", file=sys.stderr)
            return 1
        commands = {k: v for k, v in commands.items() if k not in unsupported}
    if name == "doctor":
        if sys.platform == "win32":
            from agentkit.agent._cli import use_utf8_streams

            use_utf8_streams()
        from agentkit._doctor import main as run_doctor

        return run_doctor(args[1:])
    try:
        if name in SETTINGS:
            return _settings(name, args[1:])
        active = enabled(Path.home())
    except (TypeError, ValueError) as exc:
        print(f"agentkit: {exc}", file=sys.stderr)
        return 2
    if name not in MODULES:
        from agentkit.agent._cli import main as run

        available = active | SETTINGS.keys() | UTILITIES.keys()
        commands = {k: v for k, v in commands.items() if k in available}
        return run(args, extra_commands=commands)
    rest = args[1:]
    if name not in active:
        if is_background_command(name, rest):
            return 0
        print(f"agentkit: {name} is disabled", file=sys.stderr)
        return 2
    if sys.platform == "win32":
        from agentkit.agent._cli import use_utf8_streams

        use_utf8_streams()
    from importlib import import_module

    module = import_module(f"agentkit.{name}._cli")
    if name in ("helper", "chat", "review"):
        return module.entrypoint(rest)
    return module.main(rest)
