"""Clean git command execution stripped of inherited hook environment variables."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from agentkit.review import InputError


class BlobTooLargeError(InputError):
    """Raised when a git blob exceeds the caller's byte limit."""


class NonRegularBlobError(InputError):
    """Raised when a git path exists at a commit but is not a regular blob."""


_GIT_ENV_STRIP: frozenset[str] = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_ATTR_SOURCE",
        "GIT_COMMON_DIR",
        "GIT_CONFIG",
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_NOSYSTEM",
        "GIT_CONFIG_PARAMETERS",
        "GIT_CONFIG_SYSTEM",
        "GIT_DIR",
        "GIT_EXTERNAL_DIFF",
        "GIT_GLOB_PATHSPECS",
        "GIT_ICASE_PATHSPECS",
        "GIT_INDEX_FILE",
        "GIT_LITERAL_PATHSPECS",
        "GIT_NAMESPACE",
        "GIT_NOGLOB_PATHSPECS",
        "GIT_OBJECT_DIRECTORY",
        "GIT_PREFIX",
        "GIT_SHALLOW_FILE",
        "GIT_WORK_TREE",
    }
)
_SAFE_CONFIG: tuple[str, ...] = tuple(
    arg
    for kv in (
        "core.hooksPath=/dev/null",
        "core.fsmonitor=false",
        "core.autocrlf=false",
        "core.eol=lf",
        "core.symlinks=true",
        "gc.auto=0",
        "pack.threads=1",
    )
    for arg in ("-c", kv)
)
_MAX_ALTERNATE_DEPTH = 5
_C_UNQUOTE_ESCAPES: dict[int, int] = {
    ord("a"): 0x07,
    ord("b"): 0x08,
    ord("f"): 0x0C,
    ord("n"): 0x0A,
    ord("r"): 0x0D,
    ord("t"): 0x09,
    ord("v"): 0x0B,
    ord("\\"): ord("\\"),
    ord('"'): ord('"'),
}
COMMIT_HEX = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")
_REPO_OWNER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_REPO_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_GITHUB_REMOTE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^https?://(?:[^/@]+@)?github\.com/([^/]+)/([^/]+?)(?:\.git)?/?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^ssh://(?:[^/@]+@)?github\.com(?::\d+)?/([^/]+)/([^/]+?)(?:\.git)?/?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:[^/@:]+@)?github\.com:([^/]+)/([^/]+?)(?:\.git)?/?$",
        re.IGNORECASE,
    ),
)


def parse_repo_slug(raw: str) -> str:
    """Validate and lowercase a GitHub owner/repo slug, raising ValueError on invalid input."""
    if "\0" in raw or "/" not in raw:
        raise ValueError(f"expected 'owner/repo' slug: {raw!r}")
    owner, sep, repo = raw.partition("/")
    if (
        not sep
        or "/" in repo
        or owner in {".", ".."}
        or repo in {".", ".."}
        or not _REPO_OWNER_RE.fullmatch(owner)
        or not _REPO_NAME_RE.fullmatch(repo)
    ):
        raise ValueError(f"expected 'owner/repo' slug: {raw!r}")
    return f"{owner.lower()}/{repo.lower()}"


def infer_github_repo_slug(git_dir: Path) -> str | None:
    """Infer lowercase owner/repo from remote.origin.url when it points to github.com."""
    proc = run_git(git_dir, "config", "--get", "remote.origin.url", check=False)
    if proc.returncode != 0:
        return None
    url = proc.stdout.decode("utf-8", "replace").strip()
    if not url:
        return None
    for pat in _GITHUB_REMOTE_PATTERNS:
        match = pat.fullmatch(url)
        if match is not None:
            try:
                return parse_repo_slug(f"{match.group(1)}/{match.group(2)}")
            except ValueError:
                return None
    return None


def clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return a subprocess environment isolated from inherited GIT_* hook vars."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in _GIT_ENV_STRIP
        and not k.startswith("GIT_CONFIG_KEY_")
        and not k.startswith("GIT_CONFIG_VALUE_")
    }
    env["LC_ALL"] = "C"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_PAGER"] = "cat"
    env["GIT_ATTR_NOSYSTEM"] = "1"
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["XDG_CONFIG_HOME"] = os.devnull
    if extra:
        env.update(extra)
    return env


def run_git(
    where: Path,
    *args: str,
    stdin: bytes | None = None,
    extra_env: dict[str, str] | None = None,
    safe_config: bool = True,
    check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    """Run git in `where` with stripped hook variables and no stdin by default."""
    cmd = ["git", "-C", str(where)]
    if safe_config:
        cmd.extend(_SAFE_CONFIG)
    cmd.extend(args)
    try:
        proc = subprocess.run(
            cmd,
            input=stdin if stdin is not None else b"",
            capture_output=True,
            env=clean_env(extra_env),
            check=False,
        )
    except OSError as exc:
        raise InputError(f"failed to run git in {where}: {exc}") from exc
    if check and proc.returncode != 0:
        detail = (
            proc.stderr.decode("utf-8", "replace").strip() or f"exit {proc.returncode}"
        )
        raise InputError(f"git {' '.join(args[:3])} failed in {where}: {detail}")
    return proc


def resolve_commit(repo: Path, rev: str) -> str:
    """Resolve `rev` (branch, tag, or sha) to its peeled full commit hash."""
    if not rev or "\0" in rev:
        raise InputError(f"invalid git revision: {rev!r}")
    step = run_git(
        repo, "rev-parse", "-q", "--verify", "--end-of-options", rev, check=False
    )
    if step.returncode != 0:
        raise InputError(f"revision {rev!r} not found in {repo}")
    oid = step.stdout.decode("ascii", "replace").strip()
    peel = run_git(
        repo,
        "rev-parse",
        "-q",
        "--verify",
        "--end-of-options",
        f"{oid}^{{commit}}",
        check=False,
    )
    if peel.returncode != 0:
        raise InputError(f"revision {rev!r} does not resolve to a commit in {repo}")
    commit = peel.stdout.decode("ascii", "replace").strip()
    if not COMMIT_HEX.fullmatch(commit):
        raise InputError(f"unexpected commit oid {commit!r}")
    return commit


def is_ancestor(repo: Path, ancestor: str, descendant: str) -> bool:
    """Return True iff `ancestor` equals or is an ancestor of `descendant`."""
    proc = run_git(
        repo,
        "merge-base",
        "--is-ancestor",
        "--",
        ancestor,
        descendant,
        check=False,
    )
    return proc.returncode == 0


def merge_base(repo: Path, base: str, target: str) -> str:
    """Return the merge-base commit id of two commits."""
    proc = run_git(repo, "merge-base", "--", base, target, check=False)
    if proc.returncode != 0:
        raise InputError(f"commits {base} and {target} share no merge-base")
    oid = proc.stdout.decode("ascii", "replace").strip()
    if not COMMIT_HEX.fullmatch(oid):
        raise InputError(f"unexpected merge-base oid {oid!r}")
    return oid


def read_blob(
    repo: Path,
    commit: str,
    rel_path: str,
    max_bytes: int,
    *,
    reject_non_regular: bool = False,
) -> bytes | None:
    """Read a regular git blob (never a symlink) at commit:rel_path up to max_bytes."""
    if (
        not rel_path
        or rel_path == "."
        or rel_path.endswith(("/", "/."))
        or "\0" in rel_path
    ):
        return None
    rel = PurePosixPath(rel_path)
    if rel.is_absolute() or ".." in rel.parts:
        return None
    norm_rel = rel.as_posix()
    tree = run_git(
        repo,
        "ls-tree",
        "-l",
        "-z",
        "--full-tree",
        commit,
        "--",
        f":(literal){norm_rel}",
    )
    entries = [e for e in tree.stdout.split(b"\0") if e]
    if not entries:
        return None
    if len(entries) != 1:
        if reject_non_regular:
            raise NonRegularBlobError(f"{commit}:{norm_rel} is not a regular file")
        return None
    meta, sep, path_bytes = entries[0].partition(b"\t")
    if not sep or path_bytes != os.fsencode(norm_rel):
        return None
    parts = meta.split()
    if len(parts) != 4:
        return None
    mode, obj_type, oid_b, size_b = parts
    if obj_type != b"blob" or mode not in (b"100644", b"100755"):
        if reject_non_regular:
            raise NonRegularBlobError(f"{commit}:{norm_rel} is not a regular file")
        return None
    try:
        size = int(size_b)
    except ValueError as exc:
        raise InputError(
            f"unexpected blob size {size_b!r} for {commit}:{norm_rel}"
        ) from exc
    if size > max_bytes:
        raise BlobTooLargeError(
            f"{commit}:{norm_rel} is {size} bytes, exceeding limit {max_bytes}"
        )
    oid = oid_b.decode("ascii", "replace")
    return run_git(repo, "cat-file", "blob", oid).stdout


@dataclass(frozen=True, slots=True)
class RepoInfo:
    """Resolved layout of a source git repository."""

    given: Path
    work_tree: Path | None
    git_dir: Path
    common_dir: Path
    object_format: str
    has_alternates: bool
    shallow: Path | None


def discover_repo(path: Path) -> RepoInfo:
    """Inspect a git repository directory read-only."""
    resolved = Path(os.path.realpath(path))
    if not resolved.exists():
        raise InputError(f"repository path does not exist: {path}")
    info = run_git(
        resolved,
        "rev-parse",
        "--is-inside-work-tree",
        "--show-object-format",
        "--path-format=absolute",
        "--git-dir",
        "--git-common-dir",
    )
    lines = info.stdout.decode("utf-8", "replace").splitlines()
    if len(lines) < 4:
        raise InputError(f"cannot inspect git repository at {path}")
    inside, obj_fmt, git_dir_s, common_s = lines[:4]
    work_tree: Path | None = None
    if inside == "true":
        top = run_git(resolved, "rev-parse", "--show-toplevel").stdout
        work_tree = Path(os.path.realpath(os.fsdecode(top.rstrip(b"\r\n"))))
    git_dir = Path(os.path.realpath(git_dir_s))
    common_dir = Path(os.path.realpath(common_s))
    alternates = common_dir / "objects" / "info" / "alternates"
    has_alt = alternates.is_file() and bool(alternates.read_bytes().strip())
    shallow = common_dir / "shallow"
    return RepoInfo(
        given=resolved,
        work_tree=work_tree,
        git_dir=git_dir,
        common_dir=common_dir,
        object_format=obj_fmt.strip() or "sha1",
        has_alternates=has_alt,
        shallow=shallow if shallow.is_file() else None,
    )


def format_alternate_entry(objects_dir: Path) -> str:
    """Format an object directory path for git objects/info/alternates."""
    raw = str(objects_dir)
    if (
        not raw
        or raw[0] in ("#", '"')
        or any(ch in raw for ch in ("\n", "\r", '"', "\\"))
    ):
        escaped = (
            raw.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\n", "\\n")
            .replace("\r", "\\r")
        )
        return f'"{escaped}"'
    return raw


def _unquote_c_path(raw: bytes) -> bytes | None:
    if len(raw) < 2 or raw[0] != ord('"') or raw[-1] != ord('"'):
        return None
    out = bytearray()
    i = 1
    end = len(raw) - 1
    while i < end:
        byte = raw[i]
        if byte != ord("\\"):
            if byte == ord('"'):
                return None
            out.append(byte)
            i += 1
            continue
        i += 1
        if i >= end:
            return None
        esc = raw[i]
        if esc in _C_UNQUOTE_ESCAPES:
            out.append(_C_UNQUOTE_ESCAPES[esc])
            i += 1
        elif ord("0") <= esc <= ord("7") and i + 2 < end:
            oct_digits = raw[i : i + 3]
            if not all(ord("0") <= d <= ord("7") for d in oct_digits):
                return None
            val = int(oct_digits, 8)
            if val > 255:
                return None
            out.append(val)
            i += 3
        else:
            return None
    return bytes(out)


def _object_dirs(common_dir: Path) -> list[Path] | None:
    root = Path(os.path.realpath(common_dir / "objects"))
    try:
        root_st = root.stat()
    except OSError:
        return None
    if not os.path.isdir(root):
        return None
    seen: set[tuple[int, int]] = {(root_st.st_dev, root_st.st_ino)}
    dirs: list[Path] = [root]
    queue: list[tuple[Path, int]] = [(root, 0)]
    while queue:
        obj_dir, depth = queue.pop(0)
        alt_file = obj_dir / "info" / "alternates"
        if not alt_file.is_file():
            continue
        try:
            raw_lines = alt_file.read_bytes().splitlines()
        except OSError:
            return None
        for raw in raw_lines:
            if not raw or raw.startswith(b"#"):
                continue
            if depth >= _MAX_ALTERNATE_DEPTH:
                return None
            if raw.startswith(b'"'):
                unquoted = _unquote_c_path(raw)
                if unquoted is None:
                    return None
                entry = Path(os.fsdecode(unquoted))
            else:
                entry = Path(os.fsdecode(raw))
            if not entry.is_absolute():
                entry = obj_dir / entry
            resolved = Path(os.path.realpath(entry))
            try:
                st = resolved.stat()
            except OSError:
                return None
            if not os.path.isdir(resolved):
                return None
            key = (st.st_dev, st.st_ino)
            if key not in seen:
                seen.add(key)
                dirs.append(resolved)
                queue.append((resolved, depth + 1))
    return dirs


def _own_packs(pack_dir: Path) -> list[Path]:
    if not pack_dir.is_dir():
        return []
    by_stem: dict[str, list[Path]] = {}
    for p in sorted(pack_dir.glob("pack-*")):
        if p.suffix in (".pack", ".idx", ".rev"):
            by_stem.setdefault(p.stem, []).append(p)
    packs: list[Path] = []
    for group in by_stem.values():
        suffixes = {p.suffix for p in group}
        if ".pack" in suffixes and ".idx" in suffixes:
            packs.extend(group)
    return packs


def _copy_pack_batch(packs: list[Path], dst_packs: Path) -> tuple[bool, bool]:
    cp_cmd = ["cp", "--reflink=always", "--preserve=mode,timestamps"]
    cp_cmd += ["-t", str(dst_packs), "--", *(str(p) for p in packs)]
    try:
        if subprocess.run(cp_cmd, capture_output=True, check=False).returncode == 0:
            return True, True
    except OSError:
        pass
    for src in packs:
        (dst_packs / src.name).unlink(missing_ok=True)
    for src in packs:
        try:
            shutil.copy2(src, dst_packs / src.name)
        except OSError:
            return False, False
    return True, False


def _pack_into(
    src_where: Path, base_commit: str, dest_git: Path, *, incremental: bool
) -> None:
    pack_cmd = ["git", "-C", str(src_where), *_SAFE_CONFIG]
    pack_cmd += ["pack-objects", "-q", "--revs", "--stdout"]
    if incremental:
        pack_cmd.append("--incremental")
    idx_cmd = ["git", f"--git-dir={dest_git}", *_SAFE_CONFIG, "index-pack", "--stdin"]
    try:
        with (
            tempfile.TemporaryFile(dir=dest_git) as rev_file,
            tempfile.TemporaryFile(dir=dest_git, buffering=0) as pack_file,
        ):
            rev_file.write(f"{base_commit}\n".encode("ascii"))
            rev_file.seek(0)
            proc = subprocess.run(
                pack_cmd,
                stdin=rev_file,
                stdout=pack_file,
                stderr=subprocess.PIPE,
                env=clean_env(),
                check=False,
            )
            if proc.returncode == 0:
                pack_file.seek(0)
                proc = subprocess.run(
                    idx_cmd,
                    stdin=pack_file,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    env=clean_env({"GIT_DIR": str(dest_git)}),
                    check=False,
                )
    except OSError as exc:
        raise InputError(f"failed to pack git history: {exc}") from exc
    if proc.returncode != 0:
        msg = (
            proc.stderr.decode("utf-8", "replace").strip() or f"exit {proc.returncode}"
        )
        raise InputError(f"failed to pack git history: {msg}")


def copy_history(repo: RepoInfo, base_commit: str, dest_git: Path) -> bool:
    """Copy base_commit history via reflink or direct pack copy when possible, else full pack."""
    dst_packs = dest_git / "objects" / "pack"
    dst_packs.mkdir(parents=True, exist_ok=True)
    reflink_used = False
    packs_copied = False
    obj_dirs = _object_dirs(repo.common_dir)
    if obj_dirs is not None:
        snapshots = [(d / "pack", _own_packs(d / "pack")) for d in obj_dirs]
        seen_names: set[str] = set()
        batches: list[list[Path]] = []
        for _, dir_packs in snapshots:
            unique = [p for p in dir_packs if p.name not in seen_names]
            seen_names.update(p.name for p in unique)
            if unique:
                batches.append(unique)
        if batches:
            copied_ok = True
            for batch in batches:
                ok, batch_reflinked = _copy_pack_batch(batch, dst_packs)
                if not ok:
                    copied_ok = False
                    break
                reflink_used = reflink_used or batch_reflinked
            if copied_ok:
                try:
                    _pack_into(repo.git_dir, base_commit, dest_git, incremental=True)
                except InputError:
                    copied_ok = False
                else:
                    copied_ok = _object_dirs(repo.common_dir) == obj_dirs and all(
                        _own_packs(pack_dir) == dir_packs
                        for pack_dir, dir_packs in snapshots
                    )
            packs_copied = copied_ok
    if not packs_copied:
        reflink_used = False
        for leftover in dst_packs.iterdir():
            leftover.unlink()
        _pack_into(repo.git_dir, base_commit, dest_git, incremental=False)
    if repo.shallow is not None:
        shutil.copyfile(repo.shallow, dest_git / "shallow")
    return reflink_used
