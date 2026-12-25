from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_no_lint_or_type_suppressions() -> None:
    banned = ("# " + "noqa", "# " + "type: ignore", "# " + "pyrefly: ignore")
    files = [
        *(REPO_ROOT / "src/agentkit/agent").rglob("*.py"),
        *(REPO_ROOT / "tests/agent").rglob("*.py"),
    ]
    assert files
    hits = [p.name for p in files if any(b in p.read_text("utf-8") for b in banned)]
    assert not hits
