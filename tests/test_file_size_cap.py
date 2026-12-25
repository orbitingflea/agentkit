"""Keep tracked text files at 20 KiB or less."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

CAP_BYTES = 20 * 1024
REPO_ROOT = Path(__file__).resolve().parents[1]
ROOTS = (
    "docs/agent.md",
    "docs/memory.md",
    "docs/task.md",
    "hooks-rs/agent",
    "hooks-rs/helper",
    "hooks-rs/memory",
    "hooks-rs/program",
    "src/agentkit/_sync",
    "src/agentkit/agent",
    "src/agentkit/assets/agent",
    "src/agentkit/assets/helper",
    "src/agentkit/assets/memory",
    "src/agentkit/assets/task",
    "src/agentkit/helper",
    "src/agentkit/memory",
    "src/agentkit/task",
    "systemd/agentkit-memory-drain.service",
    "systemd/agentkit-memory-drain.timer",
    "tests/agent",
    "tests/helper",
    "tests/memory",
    "tests/task",
)
LOCKFILES = ("package-lock.json", "pnpm-lock.yaml", "npm-shrinkwrap.json")
GUIDANCE = """\
Keep every file small enough to read cleanly in one pass. Before splitting:
1. Delete or simplify first: remove dead, duplicate, or speculative code and redundant tests.
2. Reflect on responsibilities: ask whether this file is doing more than one job.
3. Split along natural logical seams into focused, cohesive modules with small interfaces.
   For tests, group by behavioral topic and parametrize repetitive cases.
Do not cram, minify, or chop code mechanically just to stay under the byte cap."""


def test_text_files_stay_within_20_kib() -> None:
    # Git hooks and `git rebase --exec` set GIT_ variables that select another repo.
    env = {key: val for key, val in os.environ.items() if not key.startswith("GIT_")}
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
        + ["--", *ROOTS],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split("\0")[:-1]
    assert len(listed) > 100
    oversized = []
    for rel in listed:
        path = REPO_ROOT / rel
        if path.is_symlink() or not path.is_file():
            continue
        if path.name in LOCKFILES or path.suffix == ".lock":
            continue
        size = path.stat().st_size
        if size > CAP_BYTES and b"\0" not in path.read_bytes():
            oversized.append(f"{rel}: {size:,} bytes, {size - CAP_BYTES:,} too many")
    assert not oversized, "\n".join([*oversized, "", GUIDANCE])
