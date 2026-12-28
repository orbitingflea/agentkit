"""Read-only code and Git tools that built-in reviewers call inside the sandbox."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

import agentkit
from agentkit._mcp import McpToolReply, McpToolSpec, object_schema, serve_stdio_mcp
from agentkit.review import CODE_MOUNT, ConfigError

SERVER_NAME = "review"
_TOOLS_MOUNT = PurePosixPath("/agentkit-tools")
_RG = _TOOLS_MOUNT / "rg"
_BOOTSTRAP = (
    f"import sys; sys.path.insert(0, '{_TOOLS_MOUNT}'); "
    "from agentkit.review._inspect import main; main(sys.argv[1:])"
)
# agy cuts the middle out of tool results above about 10,000 bytes, and Codex above
# about 10,000 tokens, so longer output is paged.
PAGE_BYTES = 9_000
_CHUNK_BYTES = 65_536
_BINARY_PROBE_BYTES = 8_192
_ERROR_BYTES = 4_000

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
        return buf.decode("utf-8", "replace") or "(no output)"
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


class Inspector:
    """Tools over the read-only mounts of one review; ``roots[0]`` holds the code."""

    def __init__(self, roots: Iterable[Path], *, rg: str) -> None:
        self.roots = tuple(Path(os.path.realpath(root)) for root in roots)
        self.code = self.roots[0]
        self.rg = rg

    def _resolve(self, path: str) -> Path:
        real = Path(os.path.realpath(self.code / path))
        if not any(real.is_relative_to(root) for root in self.roots):
            raise _ToolError(f"path is outside the review input: {path}")
        if not real.exists():
            raise _ToolError(f"path does not exist: {path}")
        return real

    def _run(
        self, argv: list[str], cursor: int, *, cwd: Path, ok: tuple[int, ...] = (0,)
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
        partial = "" if text == "(no output)" else f"{text}\n"
        raise _ToolError(f"{partial}{detail or f'exit status {proc.returncode}'}")

    def _rg(self, args: list[str], path: str, glob: str | None, cursor: int) -> str:
        target = self._resolve(path)
        argv = [self.rg, "--no-config", "--hidden", "--no-ignore", "--sort=path"]
        argv += ["--color=never", *args]
        if glob is not None:
            argv.append(f"--glob={glob}")
        argv += ["--glob=!.git", "--", str(target)]
        # rg matches a glob that contains "/" from its working directory.
        cwd = target if target.is_dir() else target.parent
        return self._run(argv, cursor, cwd=cwd, ok=(0, 1))

    def _git(
        self,
        command: str,
        options: list[str],
        cursor: int,
        *,
        revs: Iterable[str | None] = (),
        paths: Iterable[str] = (),
    ) -> str:
        argv = ["git", "--no-pager", "-c", "core.quotePath=false"]
        argv += ["-c", "core.fsmonitor=false", command, *options]
        for rev in revs:
            if rev is None:
                continue
            if rev.startswith("-"):
                raise _ToolError(f"not a revision: {rev}")
            argv.append(rev)
        return self._run([*argv, "--", *paths], cursor, cwd=self.code)

    def read_file(
        self,
        path: str,
        start_line: int = 1,
        line_count: int | None = None,
        cursor: int = 0,
    ) -> str:
        target = self._resolve(path)
        if not target.is_file():
            raise _ToolError(f"not a file: {path}")
        with target.open("rb") as handle:
            if b"\0" in handle.read(_BINARY_PROBE_BYTES):
                return f"(binary file, {target.stat().st_size} bytes)"
            handle.seek(0)
            return _page(_numbered(handle, start_line, line_count), cursor)

    def list_directory(self, path: str = ".", cursor: int = 0) -> str:
        target = self._resolve(path)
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
        return self._git("diff", options, cursor, revs=(base, target), paths=paths)

    def git_show(self, object: str, paths: Iterable[str] = (), cursor: int = 0) -> str:
        return self._git("show", _PATCH_OPTIONS, cursor, revs=(object,), paths=paths)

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


def main(roots: list[str]) -> None:
    """Serve the tools over stdio for the mounts ``roots``, with the code first."""
    inspector = Inspector(map(Path, roots), rg=str(_RG))
    serve_stdio_mcp(
        server_name=SERVER_NAME,
        tools=TOOL_SPECS,
        call_tool=lambda name, arguments: call_tool(inspector, name, arguments),
    )


def server_command(mounts: Iterable[PurePosixPath]) -> tuple[str, ...]:
    """Return the command that starts the tool server inside the sandbox."""
    # A virtual environment keeps its interpreter elsewhere; the server needs only that one.
    base = getattr(sys, "_base_executable", None) or sys.executable
    others = sorted(str(mount) for mount in mounts if mount != CODE_MOUNT)
    return (os.path.realpath(base), "-IBc", _BOOTSTRAP, str(CODE_MOUNT), *others)


def server_mounts() -> dict[PurePosixPath, Path]:
    """Return the extra read-only mounts that the tool server needs."""
    # Prefer the system rg: an rg earlier on PATH can be a wrapper script.
    rg = shutil.which("rg", path=os.defpath) or shutil.which("rg")
    if rg is None:
        raise ConfigError("rg (ripgrep) not found; built-in reviewers need it")
    package = Path(agentkit.__file__).parent
    return {_RG: Path(rg), _TOOLS_MOUNT / "agentkit": package}
