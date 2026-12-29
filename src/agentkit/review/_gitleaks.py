"""Run the external gitleaks secret scanner over in-memory texts."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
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
_WINDOWS_UNSAFE_RE = re.compile(r'[\x00-\x1f<>:"|?*\\]|[ .]+$')
_WINDOWS_DEVICE_RE = re.compile(r"(?i)(con|prn|aux|nul|com\S|lpt\S)(\.|$)")


def _safe_parts(path: str) -> list[str]:
    """Return relative path parts that fit any file system and keep the end of each name."""
    parts = [part[-60:] for part in path.split("/") if part.strip(".")] or ["text"]
    if sys.platform == "win32":
        # Windows sends some names elsewhere, such as "a:b" to a stream and "nul" to a device.
        parts = [_WINDOWS_UNSAFE_RE.sub("_", part) for part in parts]
        parts = [f"_{p}" if _WINDOWS_DEVICE_RE.match(p) else p for p in parts]
    return parts


def scan_gitleaks(
    texts: Iterable[tuple[str, str, str]], *, scratch_dir: Path
) -> tuple[str, ...]:
    """Scan (scope, path, text) entries; return `scope:rule` hits, or raise if the scan fails.

    The scanned input cannot supply its own gitleaks config, ignore file, or allow comment.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("GITLEAKS_")}
    try:
        scratch_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="agentkit-review-gitleaks-", dir=scratch_dir
        ) as root:
            for idx, (scope, path, text) in enumerate(texts):
                dst = Path(root, scope, str(idx), *_safe_parts(path))
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(text.encode("utf-8", "replace"))
            proc = subprocess.run(
                _COMMAND,
                cwd=root,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=False,
            )
        if proc.returncode != 0:
            detail = proc.stderr.decode("utf-8", "replace").strip()
            raise OSError(f"exit code {proc.returncode}: {detail}")
        findings = json.loads(proc.stdout)
    except (OSError, ValueError) as exc:
        raise ConfigError(
            f"[privacy_check].gitleaks: scan failed (needs gitleaks 8.24 or later on PATH): {exc}"
        ) from exc
    return tuple(
        sorted({f"{f['File'].partition('/')[0]}:{f['RuleID']}" for f in findings})
    )
