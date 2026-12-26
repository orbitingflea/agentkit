"""Clean git command execution stripped of inherited hook environment variables."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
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


def origin_url(git_dir: Path) -> str | None:
    """Return remote.origin.url stripped, or None if unset."""
    proc = run_git(git_dir, "config", "--get", "remote.origin.url", check=False)
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8", "replace").strip() or None


def infer_github_repo_slug(git_dir: Path) -> str | None:
    """Infer lowercase owner/repo from remote.origin.url when it points to github.com."""
    url = origin_url(git_dir)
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


_USER_CONFIG_ENV: frozenset[str] = frozenset(
    {"GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_SYSTEM"}
)


def clean_env(
    extra: dict[str, str] | None = None, *, preserve_user_config: bool = False
) -> dict[str, str]:
    """Return a subprocess environment isolated from inherited GIT_* hook vars."""
    strip = (
        _GIT_ENV_STRIP - _USER_CONFIG_ENV if preserve_user_config else _GIT_ENV_STRIP
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in strip
        and not k.startswith("GIT_CONFIG_KEY_")
        and not k.startswith("GIT_CONFIG_VALUE_")
    }
    env["LC_ALL"] = "C"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_PAGER"] = "cat"
    if not preserve_user_config:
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
    preserve_user_config: bool = False,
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
            env=clean_env(extra_env, preserve_user_config=preserve_user_config),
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
    resolved = peel.stdout.decode("ascii", "replace").strip()
    if not COMMIT_HEX.fullmatch(resolved):
        raise InputError(f"unexpected commit oid {resolved!r}")
    return resolved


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
    return proc.stdout.decode("ascii", "replace").strip()


_LS_TREE_ARG_BUDGET = 32_768


def _normalize_rel_path(rel_path: str) -> str | None:
    if (
        not rel_path
        or rel_path == "."
        or rel_path.endswith(("/", "/."))
        or "\0" in rel_path
    ):
        return None
    rel = PurePosixPath(rel_path)
    return None if rel.is_absolute() or ".." in rel.parts else rel.as_posix()


def _blob_oid_if_regular(
    commit: str,
    norm_rel: str,
    meta: bytes,
    max_bytes: int,
    *,
    reject_non_regular: bool = False,
) -> str | BlobTooLargeError | None:
    mode, obj_type, oid_b, size_b = meta.split()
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
        return BlobTooLargeError(
            f"{commit}:{norm_rel} is {size} bytes, exceeding limit {max_bytes}"
        )
    return oid_b.decode("ascii", "replace")


def read_blob(
    repo: Path,
    commit: str,
    rel_path: str,
    max_bytes: int,
    *,
    reject_non_regular: bool = False,
) -> bytes | None:
    """Read a regular git blob (never a symlink) at commit:rel_path up to max_bytes."""
    norm_rel = _normalize_rel_path(rel_path)
    if norm_rel is None:
        return None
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
    oid = _blob_oid_if_regular(
        commit,
        norm_rel,
        entries[0].partition(b"\t")[0],
        max_bytes,
        reject_non_regular=reject_non_regular,
    )
    if isinstance(oid, BlobTooLargeError):
        raise oid
    return None if oid is None else run_git(repo, "cat-file", "blob", oid).stdout


def _cat_file_batch(repo: Path, oids: list[str]) -> dict[str, bytes]:
    if not oids:
        return {}
    out = run_git(
        repo, "cat-file", "--batch", stdin="\n".join(oids).encode("ascii") + b"\n"
    ).stdout
    blobs: dict[str, bytes] = {}
    pos, total = 0, len(out)
    for oid in oids:
        nl = out.find(b"\n", pos)
        header = out[pos:nl].split() if nl != -1 else []
        if len(header) != 3 or header[0] != oid.encode("ascii") or header[1] != b"blob":
            raise InputError(f"unexpected cat-file --batch header for {oid}")
        try:
            size = int(header[2])
        except ValueError as exc:
            raise InputError(f"unexpected cat-file --batch size for {oid}") from exc
        end = nl + 1 + size
        if size < 0 or end >= total or out[end : end + 1] != b"\n":
            raise InputError(f"truncated cat-file --batch body for {oid}")
        blobs[oid] = out[nl + 1 : end]
        pos = end + 1
    if pos != total:
        raise InputError("unexpected trailing data in cat-file --batch output")
    return blobs


def read_blobs(
    repo: Path, commit: str, rel_paths: Iterable[str], max_bytes: int
) -> dict[str, bytes | BlobTooLargeError]:
    """Read regular git blobs (never symlinks) at commit for rel_paths in batches."""
    orig_to_raw: dict[str, bytes] = {}
    raw_to_norm: dict[bytes, str] = {}
    for rel_path in rel_paths:
        if rel_path not in orig_to_raw and (norm := _normalize_rel_path(rel_path)):
            raw = os.fsencode(norm)
            orig_to_raw[rel_path] = raw
            raw_to_norm.setdefault(raw, norm)
    if not raw_to_norm:
        return {}

    matched: dict[bytes, str | BlobTooLargeError] = {}
    items = sorted(raw_to_norm.items())
    idx = 0
    while idx < len(items):
        specs: list[str] = []
        used = 0
        while idx < len(items):
            raw, norm = items[idx]
            arg_bytes = len(b":(literal)") + len(raw) + 1
            if specs and used + arg_bytes > _LS_TREE_ARG_BUDGET:
                break
            specs.append(f":(literal){norm}")
            used += arg_bytes
            idx += 1
        tree = run_git(repo, "ls-tree", "-l", "-z", "--full-tree", commit, "--", *specs)
        for entry in tree.stdout.split(b"\0"):
            meta, sep, path_b = entry.partition(b"\t")
            if sep and path_b in raw_to_norm:
                oid = _blob_oid_if_regular(commit, raw_to_norm[path_b], meta, max_bytes)
                if oid is not None:
                    matched[path_b] = oid

    oids = list(dict.fromkeys(v for v in matched.values() if isinstance(v, str)))
    blobs_by_oid = _cat_file_batch(repo, oids)
    return {
        orig: val if isinstance(val, BlobTooLargeError) else blobs_by_oid[val]
        for orig, raw in orig_to_raw.items()
        if (val := matched.get(raw)) is not None
    }


@dataclass(frozen=True, slots=True)
class RepoInfo:
    """Resolved layout of a source git repository."""

    given: Path
    work_tree: Path | None
    git_dir: Path
    common_dir: Path
    object_format: str
    shallow: Path | None


def _require_utf8_path(raw: bytes) -> Path:
    real = os.path.realpath(raw)
    try:
        return Path(real.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise InputError(
            f"repository path is not valid UTF-8: {real.decode('utf-8', 'replace')}"
        ) from exc


def discover_repo(path: Path) -> RepoInfo:
    """Inspect a git repository directory read-only."""
    resolved = _require_utf8_path(os.fsencode(path))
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
    raw_lines = info.stdout.split(b"\n")
    if len(raw_lines) < 4:
        raise InputError(f"cannot inspect git repository at {path}")
    inside_b, obj_fmt_b, git_dir_b, common_b = raw_lines[:4]
    work_tree: Path | None = None
    if inside_b.rstrip(b"\r") == b"true":
        top = run_git(resolved, "rev-parse", "--show-toplevel").stdout
        work_tree = _require_utf8_path(top.rstrip(b"\r\n"))
    git_dir = _require_utf8_path(git_dir_b.rstrip(b"\r"))
    common_dir = _require_utf8_path(common_b.rstrip(b"\r"))
    shallow = common_dir / "shallow"
    return RepoInfo(
        given=resolved,
        work_tree=work_tree,
        git_dir=git_dir,
        common_dir=common_dir,
        object_format=obj_fmt_b.decode("ascii", "replace").strip() or "sha1",
        shallow=shallow if shallow.is_file() else None,
    )


def _object_dirs(repo: RepoInfo) -> list[Path] | None:
    root = Path(os.path.realpath(repo.common_dir / "objects"))
    if not root.is_dir():
        return None
    if not (root / "info" / "alternates").is_file():
        return [root]
    proc = run_git(
        repo.git_dir,
        "-c",
        "core.quotePath=false",
        "count-objects",
        "-v",
        check=False,
    )
    if proc.returncode != 0 or any(
        line.startswith((b"error:", b"fatal:")) for line in proc.stderr.splitlines()
    ):
        return None
    dirs: list[Path] = [root]
    seen: set[Path] = {root}
    for line in proc.stdout.decode("utf-8", "surrogateescape").splitlines():
        if not line.startswith("alternate: "):
            continue
        raw = line.removeprefix("alternate: ")
        if raw.startswith('"'):
            try:
                parsed = json.loads(raw)
            except ValueError:
                return None
            if not isinstance(parsed, str):
                return None
            raw = parsed
        alt = Path(os.path.realpath(raw))
        if not alt.is_dir():
            return None
        if alt not in seen:
            seen.add(alt)
            dirs.append(alt)
    return dirs


def _own_packs(pack_dir: Path) -> list[tuple[str, tuple[Path, ...]]]:
    if not pack_dir.is_dir():
        return []
    by_stem: dict[str, list[Path]] = {}
    for p in sorted(pack_dir.iterdir()):
        if p.suffix in (".pack", ".idx", ".rev") and p.is_file():
            by_stem.setdefault(p.stem, []).append(p)
    return [
        (stem, tuple(group))
        for stem, group in by_stem.items()
        if {".pack", ".idx"}.issubset({p.suffix for p in group})
    ]


def _copy_pack_pairs(
    pairs: list[tuple[Path, Path]], dst_packs: Path
) -> tuple[bool, bool]:
    cp_base = ["cp", "--reflink=always", "--preserve=mode,timestamps"]
    same = [str(src) for src, dst in pairs if dst.name == src.name]
    cmds = [[*cp_base, "-t", str(dst_packs), "--", *same]] if same else []
    cmds.extend(
        [*cp_base, "--", str(src), str(dst)]
        for src, dst in pairs
        if dst.name != src.name
    )
    try:
        if all(
            subprocess.run(cmd, capture_output=True, check=False).returncode == 0
            for cmd in cmds
        ):
            return True, True
    except OSError:
        pass
    for _, dst in pairs:
        dst.unlink(missing_ok=True)
    for src, dst in pairs:
        try:
            shutil.copy2(src, dst)
        except OSError:
            return False, False
    return True, False


def _pack_into(
    src_where: Path, base_commit: str, dest_git: Path, *, incremental: bool
) -> None:
    pack_cmd = ["git", "-C", str(src_where), *_SAFE_CONFIG]
    pack_cmd += ["pack-objects", "-q", "--revs", "--stdout"]
    if incremental:
        pack_cmd += ["--incremental", "--window=1"]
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
    obj_dirs = _object_dirs(repo)
    if obj_dirs is not None:
        snapshots = [(d / "pack", _own_packs(d / "pack")) for d in obj_dirs]
        used_stems: set[str] = set()
        seq = 0
        batches: list[list[tuple[Path, Path]]] = []
        for _, dir_packs in snapshots:
            pairs: list[tuple[Path, Path]] = []
            for stem, group in dir_packs:
                target_stem = stem
                while target_stem in used_stems:
                    seq += 1
                    target_stem = f"alt-{seq}-{stem}"
                used_stems.add(target_stem)
                pairs.extend((p, dst_packs / f"{target_stem}{p.suffix}") for p in group)
            if pairs:
                batches.append(pairs)
        if batches:
            packs_copied = True
            for batch in batches:
                ok, batch_reflinked = _copy_pack_pairs(batch, dst_packs)
                if not ok:
                    packs_copied = False
                    break
                reflink_used = reflink_used or batch_reflinked
            if packs_copied:
                try:
                    _pack_into(repo.git_dir, base_commit, dest_git, incremental=True)
                except InputError:
                    packs_copied = False
                else:
                    packs_copied = _object_dirs(repo) == obj_dirs and all(
                        _own_packs(pack_dir) == dir_packs
                        for pack_dir, dir_packs in snapshots
                    )
    if not packs_copied:
        reflink_used = False
        for leftover in dst_packs.iterdir():
            leftover.unlink()
        _pack_into(repo.git_dir, base_commit, dest_git, incremental=False)
    if repo.shallow is not None:
        shutil.copyfile(repo.shallow, dest_git / "shallow")
    return reflink_used
