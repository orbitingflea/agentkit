"""Read-only code and Git tools that built-in reviewers call inside the sandbox."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path, PurePosixPath
from typing import IO, Any, BinaryIO

import agentkit
from agentkit._mcp import McpToolReply, McpToolSpec, object_schema, serve_stdio_mcp
from agentkit.agent import find_program
from agentkit.review import CODE_MOUNT
from agentkit.review._git import git_program

SERVER_NAME = "review"
_TOOLS_MOUNT = PurePosixPath("/agentkit-tools")
_RG = _TOOLS_MOUNT / "rg"
_PACKAGE = _TOOLS_MOUNT / "agentkit"
_PYTHON = _TOOLS_MOUNT / "python"
_GIT = _TOOLS_MOUNT / "git"
# Load the package by its own path: on Windows its parent folder is not readable.
_BOOTSTRAP = (
    "import sys, importlib.util as util; package = sys.argv[1]; "
    "spec = util.spec_from_file_location('agentkit', package + '/__init__.py', "
    "submodule_search_locations=[package]); "
    "sys.modules['agentkit'] = root = util.module_from_spec(spec); "
    "spec.loader.exec_module(root); "
    "from agentkit.review._inspect import main; main(*sys.argv[2:])"
)
# agy cuts the middle out of tool results above about 10,000 bytes, and Codex above
# about 10,000 tokens, so longer output is paged.
PAGE_BYTES = 9_000
_CHUNK_BYTES = 65_536
_BINARY_PROBE_BYTES = 8_192
_ERROR_BYTES = 4_000
_NO_OUTPUT = "(no output)"

_STR = {"type": "string"}
_BOOL = {"type": "boolean"}
_COUNT = {"type": "integer", "minimum": 0}
_LINE = {"type": "integer", "minimum": 1}
_CURSOR = {**_COUNT, "description": "Continue a long result from this position."}
_PATHS = {
    "type": "array",
    "items": _STR,
    "description": "Limit the result to these Git pathspecs.",
}


class _ToolError(Exception):
    pass


def _page(chunks: Iterable[bytes], cursor: int) -> str:
    """Return the output from byte ``cursor`` on, with a note when more follows."""
    skip = cursor
    buf = bytearray()
    for chunk in chunks:
        buf += chunk[skip:]
        skip = max(0, skip - len(chunk))
        if len(buf) > PAGE_BYTES:
            break
    if len(buf) <= PAGE_BYTES:
        return buf.decode("utf-8", "replace") or _NO_OUTPUT
    cut = buf.rfind(b"\n", 0, PAGE_BYTES) + 1
    if not cut:
        # Step back to the start of a UTF-8 character, which is at most 4 bytes long.
        cut = next(
            (i for i in range(PAGE_BYTES, PAGE_BYTES - 4, -1) if buf[i] & 0xC0 != 0x80),
            PAGE_BYTES,
        )
    text = buf[:cut].decode("utf-8", "replace")
    return (
        f"{text}\n[More output follows. Repeat this call with cursor={cursor + cut}.]"
    )


def _numbered(handle: BinaryIO, first: int, count: int | None) -> Iterator[bytes]:
    line, line_start = 1, True
    while piece := handle.readline(_CHUNK_BYTES):
        if count is not None and line >= first + count:
            return
        if line >= first:
            yield b"%d\t%s" % (line, piece) if line_start else piece
        line_start = piece.endswith(b"\n")
        line += line_start


def _renamed(stream: IO[bytes], root: Path, name: str) -> Iterator[bytes]:
    """Replace ``root`` with ``name`` in the path that starts a line."""
    old, new = os.fsencode(root.as_posix()), os.fsencode(name)
    line_start = True
    while piece := stream.readline(_CHUNK_BYTES):
        renames = line_start and piece.startswith(old)
        yield new + piece.removeprefix(old) if renames else piece
        line_start = piece.endswith(b"\n")


class Inspector:
    """Tools over the read-only mounts of one review.

    ``roots`` maps the name of each mount in the prompt to its folder or file, with the
    code first. Both are the same path, except on Windows, which has no mount names.
    """

    def __init__(self, roots: Mapping[str, Path], *, rg: str, git: str = "git") -> None:
        self.roots = {
            name: Path(os.path.realpath(root)) for name, root in roots.items()
        }
        self.code = next(iter(self.roots.values()))
        self.rg = rg
        self.git = git

    def _resolve(self, path: str) -> tuple[Path, str]:
        """Return the real path of ``path`` and the name of the mount that holds it."""
        joined = self.code / path
        for name, root in self.roots.items():
            if path == name or path.startswith(f"{name}/"):
                joined = root / path[len(name) + 1 :]
        real = Path(os.path.realpath(joined))
        mount = next((n for n, r in self.roots.items() if real.is_relative_to(r)), None)
        if mount is None:
            raise _ToolError(f"path is outside the review input: {path}")
        if not real.exists():
            raise _ToolError(f"path does not exist: {path}")
        return real, mount

    def _run(
        self,
        argv: list[str],
        cursor: int,
        *,
        cwd: Path,
        ok: tuple[int, ...] = (0,),
        rename: tuple[Path, str] | None = None,
    ) -> str:
        env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"}
        with (
            tempfile.TemporaryFile() as errors,
            subprocess.Popen(
                argv,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=errors,
            ) as proc,
        ):
            assert proc.stdout is not None
            stdout = proc.stdout
            ended = False

            def chunks() -> Iterator[bytes]:
                nonlocal ended
                if rename is not None:
                    yield from _renamed(stdout, *rename)
                while chunk := stdout.read(_CHUNK_BYTES):
                    yield chunk
                ended = True

            text = _page(chunks(), cursor)
            if not ended:
                proc.kill()
                return text
            if proc.wait() in ok:
                return text
            errors.seek(0)
            detail = errors.read(_ERROR_BYTES).decode("utf-8", "replace").strip()
        # Keep partial results: rg also fails when only some files are unreadable.
        partial = "" if text == _NO_OUTPUT else f"{text}\n"
        raise _ToolError(f"{partial}{detail or f'exit status {proc.returncode}'}")

    def _rg(self, args: list[str], path: str, glob: str | None, cursor: int) -> str:
        target, mount = self._resolve(path)
        root = self.roots[mount]
        argv = [self.rg, "--no-config", "--hidden", "--no-ignore", "--sort=path"]
        if os.sep != "/":
            argv.append("--path-separator=/")
        argv += ["--color=never", *args]
        if glob is not None:
            argv.append(f"--glob={glob}")
        argv += ["--glob=!.git", "--", target.as_posix()]
        # rg matches a glob that contains "/" from its working directory.
        cwd = target if target.is_dir() else target.parent
        rename = None if root.as_posix() == mount else (root, mount)
        return self._run(argv, cursor, cwd=cwd, ok=(0, 1), rename=rename)

    def _git(
        self,
        command: str,
        options: list[str],
        cursor: int,
        *,
        revs: Iterable[str | None] = (),
        paths: Iterable[str] = (),
    ) -> str:
        argv = [self.git, "--no-pager", "-c", "core.quotePath=false"]
        argv += ["-c", "core.fsmonitor=false", command, *options]
        for rev in revs:
            if rev is None:
                continue
            if rev.startswith("-"):
                raise _ToolError(f"not a revision: {rev}")
            argv.append(rev)
        return self._run([*argv, "--", *paths], cursor, cwd=self.code)

    def _patch(
        self,
        command: str,
        options: list[str],
        cursor: int,
        *,
        revs: Iterable[str | None],
        paths: Iterable[str],
    ) -> str:
        text = self._git(command, options, cursor, revs=revs, paths=paths)
        if text == _NO_OUTPUT:
            raise _ToolError("no changes found")
        return text

    def read_file(
        self,
        path: str,
        start_line: int = 1,
        line_count: int | None = None,
        cursor: int = 0,
    ) -> str:
        target, _ = self._resolve(path)
        if not target.is_file():
            raise _ToolError(f"not a file: {path}")
        with target.open("rb") as handle:
            if b"\0" in handle.read(_BINARY_PROBE_BYTES):
                return f"(binary file, {target.stat().st_size} bytes)"
            handle.seek(0)
            return _page(_numbered(handle, start_line, line_count), cursor)

    def list_directory(self, path: str = ".", cursor: int = 0) -> str:
        target, _ = self._resolve(path)
        if not target.is_dir():
            raise _ToolError(f"not a directory: {path}")
        names = sorted(
            os.fsencode(entry.name) + (b"/\n" if entry.is_dir() else b"\n")
            for entry in os.scandir(target)
        )
        return _page(names, cursor)

    def find_files(self, glob: str, path: str = ".", cursor: int = 0) -> str:
        return self._rg(["--files"], path, glob, cursor)

    def search_text(
        self,
        pattern: str,
        path: str = ".",
        glob: str | None = None,
        ignore_case: bool = False,
        fixed_string: bool = False,
        files_only: bool = False,
        context_lines: int = 0,
        cursor: int = 0,
    ) -> str:
        args = ["--line-number", "--with-filename", "--no-heading"]
        args += [f"--context={context_lines}", f"--regexp={pattern}"]
        args += ["--ignore-case"] if ignore_case else []
        args += ["--fixed-strings"] if fixed_string else []
        args += ["--files-with-matches"] if files_only else []
        return self._rg(args, path, glob, cursor)

    def git_diff(
        self,
        base: str = "HEAD",
        target: str | None = None,
        paths: Iterable[str] = (),
        context_lines: int = 3,
        stat: bool = False,
        cursor: int = 0,
    ) -> str:
        options = [*_PATCH_OPTIONS, "--ignore-submodules=none"]
        # --unified would add the patch to the summary.
        options += ["--stat"] if stat else [f"--unified={context_lines}"]
        options += ["--cached"] if target is None else []
        return self._patch("diff", options, cursor, revs=(base, target), paths=paths)

    def git_show(self, object: str, paths: Iterable[str] = (), cursor: int = 0) -> str:
        return self._patch("show", _PATCH_OPTIONS, cursor, revs=(object,), paths=paths)

    def git_log(
        self,
        revision: str = "HEAD",
        paths: Iterable[str] = (),
        max_count: int = 30,
        cursor: int = 0,
    ) -> str:
        options = ["--no-color", "--stat", f"--max-count={max_count}"]
        return self._git("log", options, cursor, revs=(revision,), paths=paths)

    def git_status(self, cursor: int = 0) -> str:
        options = ["--short", "--ignore-submodules=none"]
        return self._git("status", options, cursor)


_PATCH_OPTIONS = ["--no-color", "--no-ext-diff", "--no-textconv"]

TOOL_SPECS: tuple[McpToolSpec, ...] = (
    McpToolSpec(
        "read_file",
        "Read a text file with line numbers.",
        object_schema(
            {
                "path": _STR,
                "start_line": _LINE,
                "line_count": _LINE,
                "cursor": _CURSOR,
            },
            required=("path",),
        ),
    ),
    McpToolSpec(
        "list_directory",
        "List the entries of one directory. Directories end with '/'.",
        object_schema({"path": _STR, "cursor": _CURSOR}),
    ),
    McpToolSpec(
        "find_files",
        "List files below a directory whose path matches a glob, such as '**/*.py'.",
        object_schema(
            {"glob": _STR, "path": _STR, "cursor": _CURSOR}, required=("glob",)
        ),
    ),
    McpToolSpec(
        "search_text",
        "Search file contents with a ripgrep regular expression.",
        object_schema(
            {
                "pattern": _STR,
                "path": _STR,
                "glob": {**_STR, "description": "Search only files that match."},
                "ignore_case": _BOOL,
                "fixed_string": _BOOL,
                "files_only": {**_BOOL, "description": "List only the file paths."},
                "context_lines": _COUNT,
                "cursor": _CURSOR,
            },
            required=("pattern",),
        ),
    ),
    McpToolSpec(
        "git_diff",
        "Show a Git diff. By default, show the staged change against HEAD.",
        object_schema(
            {
                "base": {**_STR, "description": "Revision to compare from."},
                "target": {
                    **_STR,
                    "description": "Revision to compare to, instead of the index.",
                },
                "paths": _PATHS,
                "context_lines": _COUNT,
                "stat": {**_BOOL, "description": "Show only a summary per file."},
                "cursor": _CURSOR,
            }
        ),
    ),
    McpToolSpec(
        "git_show",
        "Show a Git object, such as a commit or 'HEAD:path/to/file'.",
        object_schema(
            {"object": _STR, "paths": _PATHS, "cursor": _CURSOR}, required=("object",)
        ),
    ),
    McpToolSpec(
        "git_log",
        "Show commit history, newest first.",
        object_schema(
            {
                "revision": {**_STR, "description": "Revision or range."},
                "paths": _PATHS,
                "max_count": _LINE,
                "cursor": _CURSOR,
            }
        ),
    ),
    McpToolSpec(
        "git_status",
        "Show the Git status in short format.",
        object_schema({"cursor": _CURSOR}),
    ),
)
TOOL_NAMES: tuple[str, ...] = tuple(spec.name for spec in TOOL_SPECS)
CONTENT_TOOL_NAMES = ("read_file", "git_diff", "git_show")
_SCHEMAS = {spec.name: spec.input_schema for spec in TOOL_SPECS}


def _check_arguments(schema: Mapping[str, Any], arguments: Mapping[str, Any]) -> None:
    for name in schema.get("required", ()):
        if name not in arguments:
            raise _ToolError(f"missing argument: {name}")
    for name, value in arguments.items():
        rule = schema["properties"].get(name)
        if rule is None:
            raise _ToolError(f"unknown argument: {name}")
        kind = rule["type"]
        valid = {
            "string": isinstance(value, str) and "\0" not in value,
            "boolean": isinstance(value, bool),
            "integer": type(value) is int and value >= rule.get("minimum", value),
            "array": isinstance(value, list)
            and all(isinstance(item, str) and "\0" not in item for item in value),
        }[kind]
        if not valid:
            raise _ToolError(f"invalid {kind} for argument: {name}")


def call_tool(
    inspector: Inspector, name: str, arguments: Mapping[str, Any]
) -> McpToolReply:
    """Check ``arguments`` against the schema of tool ``name`` and run it."""
    try:
        _check_arguments(_SCHEMAS[name], arguments)
        handler: Callable[..., str] = getattr(inspector, name)
        return McpToolReply(handler(**arguments))
    except (_ToolError, OSError) as exc:
        return McpToolReply(str(exc), is_error=True)


def main(rg: str, git: str, *roots: str) -> None:
    """Serve the tools over stdio for the mounts ``roots``, with the code first.

    ``roots`` alternates the name of a mount and its path.
    """
    named = zip(roots[::2], map(Path, roots[1::2]), strict=True)
    inspector = Inspector(dict(named), rg=rg, git=git)
    serve_stdio_mcp(
        server_name=SERVER_NAME,
        tools=TOOL_SPECS,
        call_tool=lambda name, arguments: call_tool(inspector, name, arguments),
    )


def _windows_git_home() -> tuple[Path, str]:
    """Return the Git for Windows folder and the path of git.exe in it."""
    # The git.exe on PATH only starts this one, and can be a shim in another folder.
    command = [git_program(), "--exec-path"]
    try:
        proc = subprocess.run(command, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise FileNotFoundError(f"cannot run Git: {exc}") from exc
    exec_path = Path(os.path.realpath(os.fsdecode(proc.stdout).strip()))
    git = exec_path.parents[1] / "bin" / "git.exe"
    if not git.is_file():
        raise FileNotFoundError(f"not a Git for Windows installation: {exec_path}")
    return exec_path.parents[2], str(git)


def server_launch(
    mounts: Mapping[PurePosixPath, Path],
) -> tuple[tuple[str, ...], dict[PurePosixPath, Path]]:
    """Return the command that starts the tool server inside the sandbox of a review
    with ``mounts``, and the extra read-only mounts that the server needs."""
    # A virtual environment keeps its interpreter elsewhere; the server needs only that one.
    base = os.path.realpath(getattr(sys, "_base_executable", None) or sys.executable)
    package = Path(agentkit.__file__).parent
    if sys.platform == "win32":
        rg = find_program("rg")
    else:
        # Prefer the system rg: an rg earlier on PATH can be a wrapper script.
        rg = shutil.which("rg", path=os.defpath) or shutil.which("rg")
    if rg is None:
        raise FileNotFoundError("rg (ripgrep) not found; built-in reviewers need it")
    extra = {_RG: Path(rg), _PACKAGE: package}
    names = [CODE_MOUNT, *sorted(mount for mount in mounts if mount != CODE_MOUNT)]
    if sys.platform != "win32":
        roots = [str(name) for name in names for _ in range(2)]
        paths = (str(_PACKAGE), str(_RG), "git")
    else:
        # The Windows sandbox shows every mount at its host path.
        git_home, git = _windows_git_home()
        extra |= {_PYTHON: Path(sys.base_prefix), _GIT: git_home}
        extra = {name: Path(os.path.realpath(path)) for name, path in extra.items()}
        roots = [arg for name in names for arg in (str(name), str(mounts[name]))]
        paths = (str(extra[_PACKAGE]), str(extra[_RG]), git)
    return (base, "-IBc", _BOOTSTRAP, *paths, *roots), extra
