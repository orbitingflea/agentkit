from __future__ import annotations

from pathlib import Path

from agentkit.doc import check_directory


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_valid_okf_bundle_passes(tmp_path: Path) -> None:
    _write(
        tmp_path / "index.md",
        '---\nokf_version: "0.2"\n---\n\n# Docs\n\n* [Guide](guides/setup.md)\n* [Guides](guides/)\n',
    )
    _write(
        tmp_path / "log.md",
        "# Log\n\n## 2026-12-25\n* Added [setup](/guides/setup.md).\n",
    )
    _write(
        tmp_path / "guides/index.md",
        "# Guides\n\n* [Setup](./setup.md#install)\n",
    )
    _write(
        tmp_path / "guides/setup.md",
        """---
type: Guide
title: Setup
description: How to configure the service.
sources:
  - id: cli
    resource: https://example.com/spec
    title: CLI spec
---

Run the setup command.[^cli]

See [external](https://example.com) and [self](#section) and [log](/log.md).

```markdown
Ignore `[^fake]` and [broken](missing.md) inside fenced code.
```

Also ignore `[^inline]` and `[broken](missing.md)` in inline code.

[^cli]: CLI spec
""",
    )
    result = check_directory(tmp_path, repo_name="demo")
    assert result.ok
    assert result.checked_files == 4
    assert result.issues == ()


def test_missing_frontmatter_type_and_description(tmp_path: Path) -> None:
    _write(tmp_path / "plain.md", "# No frontmatter\n")
    _write(
        tmp_path / "no_type.md", "---\ndescription: Has description only.\n---\nBody\n"
    )
    _write(tmp_path / "no_desc.md", "---\ntype: Guide\n---\nBody\n")

    result = check_directory(tmp_path)
    codes = {(i.file, i.code) for i in result.issues}
    assert ("plain.md", "missing_frontmatter") in codes
    assert ("no_type.md", "missing_type") in codes
    assert ("no_desc.md", "missing_description") in codes


def test_reserved_frontmatter_rules(tmp_path: Path) -> None:
    _write(tmp_path / "index.md", '---\nokf_version: "0.2"\ntype: Bad\n---\n# Root\n')
    _write(tmp_path / "sub/index.md", '---\nokf_version: "0.2"\n---\n# Sub\n')
    _write(tmp_path / "log.md", "---\ntype: Log\n---\n# Log\n")

    result = check_directory(tmp_path)
    codes = {(i.file, i.code) for i in result.issues}
    assert ("index.md", "invalid_index_frontmatter") in codes
    assert ("sub/index.md", "unexpected_frontmatter") in codes
    assert ("log.md", "unexpected_frontmatter") in codes


def test_sources_and_footnotes_one_to_one(tmp_path: Path) -> None:
    _write(
        tmp_path / "mismatch.md",
        """---
type: Reference
description: Tests footnote parity.
sources:
  - id: uncited
    resource: https://example.com/a
  - id: no-def
    resource: https://example.com/b
  - id: dup
    resource: https://example.com/c1
  - id: dup
    resource: https://example.com/c2
---

Claim with missing definition.[^no-def]
Claim with unknown source.[^ghost]
Claim for dup.[^dup]

[^ghost]: Ghost definition
[^orphan-def]: Never referenced and not in sources
[^dup]: First dup def
[^dup]: Second dup def
""",
    )
    result = check_directory(tmp_path)
    codes = {i.code for i in result.issues}
    assert {
        "duplicate_source_id",
        "duplicate_footnote_definition",
        "uncited_source",
        "missing_footnote_definition",
        "unknown_footnote_source",
        "unknown_footnote_definition",
        "unused_footnote_definition",
    } <= codes


def test_broken_internal_links_and_escape(tmp_path: Path) -> None:
    outside = tmp_path / "outside.md"
    _write(outside, "secret\n")
    repo = tmp_path / "repo"
    _write(repo / "exists.md", "---\ntype: Guide\ndescription: Valid.\n---\nOK\n")
    _write(
        repo / "page.md",
        """---
type: Guide
description: Tests link resolution.
---

Valid [rel](exists.md) and [abs](/exists.md) and [url](https://example.com/404).
Broken [missing](nope.md).
Broken [abs-missing](/sub/nope.md).
Broken [escape](../outside.md).
Broken [dir-as-file](exists.md/).
Broken [ref-link][r1].

[r1]: missing-ref.md
""",
    )
    result = check_directory(repo)
    broken = [i.message for i in result.issues if i.code == "broken_link"]
    assert len(broken) == 5
    assert any("nope.md" in m for m in broken)
    assert any("/sub/nope.md" in m for m in broken)
    assert any("../outside.md" in m for m in broken)
    assert any("exists.md/" in m for m in broken)
    assert any("missing-ref.md" in m for m in broken)
