"""Tests for single-pass workspace reading in fast privacy checks and _parse_diff fast paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from workspace_support import freeze_workspace

from agentkit.review import (
    Attachment,
    GitTarget,
    PathTarget,
    SeatRequest,
    SeatResult,
    privacy_check,
)
from agentkit.review._config import load_host_config
from agentkit.review._workflow import privacy_fast, privacy_regex
from agentkit.review._workflow.privacy_fast import build_inline_privacy_prompt
from agentkit.review._workflow.privacy_regex import _parse_diff, workspace_texts


def test_fast_privacy_stage_reads_git_diff_once_across_prescans_and_inline(
    git_repo: Any,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = git_repo.path
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    base = git_repo.commit("base")
    (repo / "app.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    head = git_repo.commit("add y")

    host_toml = host_config_writer.privacy(
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            "gitleaks = true\n"
            "[[privacy_check.regex_rules]]\n"
            'name = "tok"\n'
            'pattern = "SECRET_NEVER_MATCH"\n'
        ),
    )

    parse_calls = 0
    orig_parse = privacy_regex._parse_diff

    def spy_parse(diff_text: str) -> Any:
        nonlocal parse_calls
        parse_calls += 1
        return orig_parse(diff_text)

    gitleaks_inputs: list[list[Any]] = []
    prompts: list[str] = []
    monkeypatch.setattr(privacy_regex, "_parse_diff", spy_parse)
    monkeypatch.setattr(
        privacy_fast,
        "scan_gitleaks",
        lambda texts, *, scratch_dir: (gitleaks_inputs.append(list(texts)), ())[1],
    )

    def fake_runner(req: SeatRequest) -> SeatResult:
        prompts.append(req.prompt)
        return SeatResult(reply='{"choice": "clean", "reason": "ok"}')

    res = privacy_check(
        GitTarget(repo=repo, base=base, head=head),
        host_config=host_toml,
        repo_slug="acme/app",
        runner_override={"fake": fake_runner},
    )
    assert res.status == "ok" and res.choice == "clean"
    assert parse_calls == 1
    assert len(gitleaks_inputs) == 1
    assert any(t.scope == "diff" and t.path == "app.py" for t in gitleaks_inputs[0])
    assert len(prompts) == 1 and "+y = 2" in prompts[0]


def test_fast_privacy_stage_reads_paths_and_attachments_once_with_label_parity(
    tmp_path: Path,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = tmp_path / "payload"
    payload.mkdir()
    (payload / "app.py").write_text("val = 1\n", encoding="utf-8")
    patch_body = (
        "diff --git a/sub.py b/sub.py\n"
        "--- a/sub.py\n"
        "+++ b/sub.py\n"
        "@@ -1 +1 @@\n"
        "-old\n"
        "+new_from_patch\n"
    )
    (payload / "change.patch").write_text(patch_body, encoding="utf-8")

    att_file = tmp_path / "extra.diff"
    att_file.write_text(patch_body, encoding="utf-8")
    att_dir = tmp_path / "att_dir"
    att_dir.mkdir()
    (att_dir / "note.txt").write_text("dir note\n", encoding="utf-8")
    (att_dir / "nested.patch").write_text(patch_body, encoding="utf-8")

    attachments = {
        "extra.diff": Attachment(att_file, inspect=True),
        "bundle": Attachment(att_dir, inspect=True),
    }
    host_toml = host_config_writer.privacy(
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            "gitleaks = true\n"
            "[[privacy_check.regex_rules]]\n"
            'name = "tok"\n'
            'pattern = "SECRET_NEVER_MATCH"\n'
        ),
    )

    cfg = load_host_config(host_toml)
    with freeze_workspace(
        PathTarget(payload), staging_dir=tmp_path / "ref_stage", attachments=attachments
    ) as ref_ws:
        expected_texts = workspace_texts(ref_ws)
        expected_prompt = build_inline_privacy_prompt(
            ref_ws, cfg.privacy_check.spec, repo_slug="acme/app"
        )

    read_roots: list[tuple[Path, str]] = []
    orig_iter = privacy_regex.iter_path_texts

    def spy_iter(root: Path, prefix: str = "") -> list[tuple[str, str]]:
        read_roots.append((root, prefix))
        return orig_iter(root, prefix=prefix)

    gitleaks_inputs: list[list[Any]] = []
    prompts: list[str] = []
    monkeypatch.setattr(privacy_regex, "iter_path_texts", spy_iter)
    monkeypatch.setattr(
        privacy_fast,
        "scan_gitleaks",
        lambda texts, *, scratch_dir: (gitleaks_inputs.append(list(texts)), ())[1],
    )

    def fake_runner(req: SeatRequest) -> SeatResult:
        prompts.append(req.prompt)
        return SeatResult(reply='{"choice": "clean", "reason": "ok"}')

    res = privacy_check(
        PathTarget(payload),
        host_config=host_toml,
        attachments=attachments,
        repo_slug="acme/app",
        runner_override={"fake": fake_runner},
    )
    assert res.status == "ok" and res.choice == "clean"
    assert len(read_roots) == 3
    assert len({root for root, _ in read_roots}) == 3
    assert gitleaks_inputs == [expected_texts]
    assert prompts == [expected_prompt]
    assert "/attachments/extra.diff" in prompts[0]
    assert "/attachments/bundle/note.txt" in prompts[0]
    assert "/attachments/bundle/nested.patch" in prompts[0]


def test_fast_privacy_stage_sandbox_without_prescans_skips_reading(
    git_repo: Any,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = git_repo.path
    (repo / "a.py").write_text("a = 1\n", encoding="utf-8")
    base = git_repo.commit("base")
    (repo / "a.py").write_text("a = 2\n", encoding="utf-8")
    head = git_repo.commit("update")

    host_toml = host_config_writer.privacy(
        extra_toml='[privacy_check]\nmode = "sandbox"\nclassifier = "fast"\n'
    )

    parse_calls = 0
    orig_parse = privacy_regex._parse_diff

    def spy_parse(diff_text: str) -> Any:
        nonlocal parse_calls
        parse_calls += 1
        return orig_parse(diff_text)

    monkeypatch.setattr(privacy_regex, "_parse_diff", spy_parse)
    res = privacy_check(
        GitTarget(repo=repo, base=base, head=head),
        host_config=host_toml,
        runner_override={
            "fake": lambda _req: SeatResult(reply='{"choice": "clean", "reason": "ok"}')
        },
    )
    assert res.status == "ok" and res.choice == "clean"
    assert parse_calls == 0


def test_parse_diff_unified_and_combined_edge_cases() -> None:
    diff = (
        "diff --git a/a.py b/a.py\r\n"
        "--- a/a.py\r\n"
        "+++ b/a.py\r\n"
        "@@ -1,3 +1,4 @@ def fn():\r\n"
        " ctx\r\n"
        "-old\r\n"
        "+new\r\n"
        "\r\n"
        "+end\r\n"
        "\\ No newline at end of file\r\n"
        "diff --cc merge.txt\r\n"
        "--- a/merge.txt\r\n"
        "+++ b/merge.txt\r\n"
        "@@@ -1,2 -1,2 +1,2 @@@\r\n"
        "- old1\r\n"
        " -old2\r\n"
        "++merged_add\r\n"
        "  merged_ctx\r\n"
    )
    out, added_by_path, hunk_by_path, outside = _parse_diff(diff)
    assert added_by_path == {"a.py": ["new", "end"], "merge.txt": ["merged_add"]}
    assert hunk_by_path == {
        "a.py": ["def fn():", "ctx", "old", "new", "", "end"],
        "merge.txt": ["old1", "old2", "merged_add", "merged_ctx"],
    }
    assert "\\ No newline at end of file" in outside
    assert "+new" in out and "+end" in out and "++merged_add" in out
    assert "-old" not in out and "- old1" not in out
