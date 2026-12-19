"""Design Tree snapshots from the public thread view."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentkit.agent import read_session_view, render_session_view


def test_t3_cli_preserves_markdown_and_limits_only_the_dialogue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree = (
        "## Design Tree\n\n"
        "### User `a`\n\n  **方案**  \n\n```tree-chart\n{}\n```\n\n"
        "### Assistant `b` · Reply to `a`\n\nDetail\n\n"
        "### Assistant `s1` · Consolidates `a`, `b`\n\nFirst\n\n"
        "### User `c` · Reply to `s1`\n\n> one\n> two\n\nQuestion"
    )
    payload = {
        "thread": {"threadId": "demo"},
        "items": [
            {"kind": "user", "text": "ask"},
            {"kind": "assistant", "text": "reply"},
        ],
        "sessionViewV1": {"designTreeMarkdown": tree},
    }
    cli = tmp_path / "t3"
    cli.write_text(
        "#!/bin/sh\n"
        'test "$*" = "thread show --base-dir $HOME --view messages --all --json -- demo" || exit 2\n'
        "printf '%s\\n' '" + json.dumps(payload) + "'\n"
    )
    cli.chmod(0o755)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    view = read_session_view(
        thread_id="demo", base_dir=tmp_path, view="messages", limit=1
    )
    assert [event.text for event in view.events] == ["reply"]
    assert view.design_tree_markdown == tree
    assert render_session_view(view).endswith(tree)
