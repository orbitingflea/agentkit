"""Run the external gitleaks secret scanner over in-memory texts."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path

from agentkit.review import ConfigError

_COMMAND = (
    "gitleaks",
    "dir",
    ".",
    "--no-banner",
    "--no-color",
    "--log-level=error",
    "--redact",
    "--ignore-gitleaks-allow",
    "--report-format=json",
    "--report-path=-",
    "--exit-code=0",
)


def scan_gitleaks(
    texts: Iterable[tuple[str, str, str]], *, scratch_dir: Path
) -> tuple[str, ...]:
    """Scan (scope, path, text) entries; return `scope:rule` hits, or raise if the scan fails.

    The scanned input cannot supply its own gitleaks config, ignore file, or allow comment.
    """
    scratch_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="agentkit-review-gitleaks-", dir=scratch_dir
    ) as root:
        for idx, (scope, path, text) in enumerate(texts):
            dst = Path(root, scope, str(idx), path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(text.encode("utf-8", "replace"))
        try:
            proc = subprocess.run(
                _COMMAND,
                cwd=root,
                env={
                    k: v for k, v in os.environ.items() if not k.startswith("GITLEAKS_")
                },
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=False,
            )
        except OSError as exc:
            raise ConfigError(
                f"[privacy_check].gitleaks: cannot run gitleaks: {exc}"
            ) from exc
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip()
        raise ConfigError(
            f"[privacy_check].gitleaks: gitleaks exited with {proc.returncode}: {detail}"
        )
    findings = json.loads(proc.stdout)
    return tuple(
        sorted({f"{f['File'].partition('/')[0]}:{f['RuleID']}" for f in findings})
    )
