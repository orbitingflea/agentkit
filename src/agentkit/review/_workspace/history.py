"""Git packfile and history copying into a staged bare repository."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from agentkit.review import InputError
from agentkit.review._git import (
    _SAFE_CONFIG,
    RepoInfo,
    clean_env,
    git_program,
    run_git,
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
    pack_cmd = [git_program(), "-C", str(src_where), *_SAFE_CONFIG]
    pack_cmd += ["pack-objects", "-q", "--revs", "--stdout"]
    if incremental:
        pack_cmd += ["--incremental", "--window=1"]
    idx_cmd = [git_program(), f"--git-dir={dest_git}", *_SAFE_CONFIG]
    idx_cmd += ["index-pack", "--stdin"]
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
            # Git marks packs read-only, and Windows deletes only writable files.
            os.chmod(leftover, 0o600)
            leftover.unlink()
        _pack_into(repo.git_dir, base_commit, dest_git, incremental=False)
    if repo.shallow is not None:
        shutil.copyfile(repo.shallow, dest_git / "shallow")
    return reflink_used
