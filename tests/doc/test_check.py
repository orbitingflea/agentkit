from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agentkit.doc import RepoConfig, check_repo
from agentkit.doc import _check as doc_check
from tests.doc.conftest import git as _git
from tests.doc.conftest import init_repo as _init_repo


def _write(repo: Path, rel: str, text: str) -> None:
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def test_check_valid_okf_page_reserved_and_multiline(tmp_path: Path) -> None:
    repo = tmp_path / "docs"
    _init_repo(repo)
    _write(repo, "index.md", "# Docs\n\n- [Guide](guides/intro.md)\n")
    _write(repo, "log.md", "# Log\n\n## 2026-12-25\n- Init\n")
    _write(repo, "assets/diagram.png", "png")
    _write(
        repo,
        "guides/intro.md",
        (
            "---\n"
            "type: Reference\n"
            "description: >\n"
            "  Don't break on apostrophes or multi-line values.\n"
            "sources:\n"
            '- id: "src-1" # inline comment\n'
            "  resource: https://example.com/a\n"
            "# column-zero comment\n"
            "- { resource: https://example.com/b,\n"
            "    id: src-2 }\n"
            "---\n\n"
            "Claim one.[^src-1]\n\n"
            "[^src-1]: See also [^src-2]\n"
            "[^src-2]: Secondary source\n\n"
            "[![Diagram](/assets/diagram.png)](../index.md#docs)\n"
            "See [External](https://example.com), ```inline``` and `multi\nline [^ignored]`.\n\n"
            "    [indented-code](missing.md) [^indented]\n\n"
            "- ```markdown\n"
            "  [^fenced] [broken](missing.md)\n"
            "  ```\n"
        ),
    )
    _write(
        repo,
        "guides/flow.md",
        (
            "---\n"
            "type: Guide\n"
            "description: Flow sources list.\n"
            "sources: [{id: flow-1, resource: https://example.com/f}]\n"
            "---\n\n"
            "Cited.[^flow-1]\n"
        ),
    )

    result = check_repo(RepoConfig(name="docs", path=repo))
    assert result.ok is True
    assert result.checked_files == 4


def test_check_reports_frontmatter_footnote_and_link_errors(tmp_path: Path) -> None:
    repo = tmp_path / "docs"
    _init_repo(repo)
    _write(repo, "plain.md", "No frontmatter here.\n")
    _write(repo, "unclosed.md", "---\ntype: Guide\n")
    _write(repo, "nulls.md", '---\ntype: null\ndescription: "unclosed\n---\n\nBody.\n')
    _write(
        repo,
        "broken.md",
        (
            "---\n"
            "type: Guide\n"
            "sources:\n"
            "  - id: dup\n"
            "    resource: https://example.com/1\n"
            "  - id: dup\n"
            "    resource: https://example.com/2\n"
            "  - id: unused\n"
            "    resource: https://example.com/3\n"
            "---\n\n"
            "Fact.[^dup] Missing.[^ghost]\n"
            "[![img](nope.png)](../escape.md)\n"
            "[bad](%00.md)\n"
        ),
    )
    _write(repo, ".gitignore", "ignored/\n")
    _write(repo, "ignored/bad.md", "Ignored invalid file.\n")

    result = check_repo(RepoConfig(name="docs", path=repo))
    assert result.ok is False
    by_file = {(i.file, i.code) for i in result.issues}
    assert ("plain.md", "missing_frontmatter") in by_file
    assert ("unclosed.md", "unclosed_frontmatter") in by_file
    assert ("nulls.md", "missing_type") in by_file
    assert ("nulls.md", "missing_description") in by_file
    assert ("broken.md", "missing_description") in by_file
    assert ("broken.md", "duplicate_source_id") in by_file
    assert ("broken.md", "unused_source") in by_file
    assert ("broken.md", "undefined_footnote") in by_file
    broken_links = [
        i.message
        for i in result.issues
        if i.file == "broken.md" and i.code == "broken_link"
    ]
    assert len(broken_links) == 3
    assert all(i.file != "ignored/bad.md" for i in result.issues)


def test_check_scopes_to_subdir_and_skips_ignored_and_variable_links(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "app"
    _init_repo(repo)
    _write(repo, "README.md", "No frontmatter.\n")
    _write(repo, "src/app.py", "")
    _write(repo, "docs/drafts/a.md", "No frontmatter.\n")
    _write(
        repo,
        "docs/index.md",
        "[code](../src/app.py) [root](/src/app.py) [other]($repo/page.md)\n"
        "[missing](../src/gone.py)\n",
    )

    result = check_repo(
        RepoConfig(name="app", path=repo, subdir="docs", ignore=("docs/drafts/**",))
    )
    assert result.checked_files == 1
    assert [(i.file, i.message) for i in result.issues] == [
        ("docs/index.md", "broken internal link: ../src/gone.py")
    ]


def test_check_cli_exit_codes_and_json(tmp_path: Path) -> None:
    repo = tmp_path / "docs"
    _init_repo(repo)
    _write(repo, "bad.md", "# Missing frontmatter\n")
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'[repos.docs]\npath = "{repo}"\n', encoding="utf-8")
    env = {**os.environ, "HOME": str(tmp_path)}

    fail = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentkit",
            "doc",
            "check",
            "--config",
            str(cfg),
            "--json",
        ],
        stdin=subprocess.DEVNULL,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail.returncode == 1
    payload = json.loads(fail.stdout)
    assert payload["ok"] is False
    assert payload["repos"][0]["issues"][0]["code"] == "missing_frontmatter"

    _write(repo, "bad.md", "---\ntype: Note\ndescription: Valid page.\n---\n\nBody.\n")
    ok = subprocess.run(
        [sys.executable, "-m", "agentkit", "doc", "check", "--config", str(cfg)],
        stdin=subprocess.DEVNULL,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0
    assert "docs: ok (1 files)" in ok.stdout


def test_check_skips_escaping_symlinks_keeps_internal_and_handles_missing_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "docs"
    _init_repo(repo)
    _write(repo, "index.md", "# Docs\n")
    _write(
        repo,
        "guides/page.md",
        "---\ntype: Note\ndescription: Valid.\n---\n\nSee [Index](../index.md).\n",
    )
    (repo / "linked").mkdir()
    (repo / "linked/alias.md").symlink_to("../guides/page.md")
    _git(repo, "add", "index.md", "guides/page.md", "linked/alias.md")
    outside = tmp_path / "outside.md"
    outside.write_text("No frontmatter.\n", encoding="utf-8")
    (repo / "link.md").symlink_to(outside)
    (repo / "dangling.md").symlink_to(repo / "missing.md")

    cfg = RepoConfig(name="docs", path=repo)
    ok_res = check_repo(cfg)
    assert ok_res.ok is True
    assert ok_res.checked_files == 3

    monkeypatch.setattr(
        doc_check, "list_markdown_files", lambda _r: ("index.md", "vanished.md")
    )
    missing_res = check_repo(cfg)
    assert missing_res.ok is False
    assert [(i.file, i.code) for i in missing_res.issues] == [
        ("vanished.md", "unreadable_file")
    ]


def test_strip_code_fence_close_matches_edge_cases() -> None:
    body = (
        "before [ok](a.md)\n"
        "````python\n"
        "```\n"
        "````trailing\n"
        "> > ````\n"
        "````\x0b\n"
        "````\u00a0\n"
        "inside [skip](missing.md)\n"
        "  >   `````  \t\n"
        "between [ok2](b.md)\n"
        "~~~\n"
        "still inside [skip2](missing.md)\n"
        "~~~~\n"
        "after `inline [skip3](missing.md)` [ok3](c.md)"
    )
    stripped = doc_check._strip_code(body)
    assert doc_check._extract_links(stripped) == ["a.md", "b.md", "c.md"]

    plain = "no backticks here\n[ok](a.md)\n"
    assert doc_check._strip_code(plain) == ["no backticks here", "[ok](a.md)", ""]


def test_check_repo_link_cache_preserves_symlink_safety_and_freshness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("secret\n", encoding="utf-8")
    (tmp_path / "target.md").write_text("outside target\n", encoding="utf-8")

    repo = tmp_path / "docs"
    _init_repo(repo)
    _write(repo, "target.md", "---\ntype: Note\ndescription: Real.\n---\n\nBody.\n")
    (repo / "escape_dir").symlink_to(outside)
    _write(
        repo,
        "index.md",
        "[t1](target.md) [t2](target.md#sec) [missing](gone.md)\n",
    )
    _write(
        repo,
        "a.md",
        (
            "---\ntype: Note\ndescription: Page A.\n---\n\n"
            "[t](target.md) [miss](gone.md) [esc](escape_dir/../target.md)\n"
        ),
    )
    _write(
        repo,
        "b.md",
        (
            "---\ntype: Note\ndescription: Page B.\n---\n\n"
            "[t](/target.md) [miss](gone.md) [esc2](escape_dir/secret.md)\n"
        ),
    )

    real_resolve = Path.resolve
    resolved_paths: list[Path] = []

    def counting_resolve(self: Path, strict: bool = False) -> Path:
        resolved_paths.append(self)
        return real_resolve(self, strict=strict)

    cfg = RepoConfig(name="docs", path=repo)
    monkeypatch.setattr(Path, "resolve", counting_resolve)
    res1 = check_repo(cfg)
    assert res1.ok is False
    broken = [(i.file, i.message) for i in res1.issues if i.code == "broken_link"]
    assert broken == [
        ("a.md", "broken internal link: gone.md"),
        ("a.md", "broken internal link: escape_dir/../target.md"),
        ("b.md", "broken internal link: gone.md"),
        ("b.md", "broken internal link: escape_dir/secret.md"),
        ("index.md", "broken internal link: gone.md"),
    ]
    repo_resolved = real_resolve(repo)
    target_calls = [p for p in resolved_paths if p == repo_resolved / "target.md"]
    gone_calls = [p for p in resolved_paths if p == repo_resolved / "gone.md"]
    assert len(target_calls) == 1
    assert len(gone_calls) == 1

    monkeypatch.undo()
    _write(
        repo, "gone.md", "---\ntype: Note\ndescription: Added.\n---\n\nNow exists.\n"
    )
    res2 = check_repo(cfg)
    broken2 = [(i.file, i.message) for i in res2.issues if i.code == "broken_link"]
    assert broken2 == [
        ("a.md", "broken internal link: escape_dir/../target.md"),
        ("b.md", "broken internal link: escape_dir/secret.md"),
    ]
