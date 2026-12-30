"""Tests for single-turn inline privacy mode and automatic strong-model sandbox fallback."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

import agentkit.agent
from agentkit.agent import (
    DEFAULT_SANDBOX_CWD,
    AllowlistTools,
    CallRecord,
    CallResult,
    SandboxWorkspace,
    TokenUsage,
)
from agentkit.review import (
    CODE_MOUNT,
    Attachment,
    GitTarget,
    PathTarget,
    SeatProfile,
    SeatRequest,
    SeatResult,
    privacy_check,
    privacy_recheck,
)
from agentkit.review._config import ClassifierSpec, ClassifyChoice
from agentkit.review._runner import inspection_tools
from agentkit.review._workflow.privacy_fast import DEFAULT_INLINE_MAX_BYTES
from agentkit.review._workflow.privacy_regex import privacy_rules_digest


def test_inline_single_turn_and_runtime_input_too_large_escalation(
    tmp_path: Path, host_config_writer: Any
) -> None:
    payload = tmp_path / "small"
    payload.mkdir()
    (payload / "a.txt").write_text("alpha clean\n", encoding="utf-8")
    (payload / "b.txt").write_text("beta SECRET_NEEDLE\n", encoding="utf-8")

    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite",
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            'recheck_classifier = "strong"\n'
        ),
    )

    seen_prompts: list[str] = []

    def _runner(req: SeatRequest) -> SeatResult:
        seen_prompts.append(req.prompt)
        assert req.prompt.index("## Rules") < req.prompt.index("## The change")
        if "SECRET_NEEDLE" in req.prompt:
            return SeatResult(reply='{"choice": "leak", "reason": "found needle"}')
        return SeatResult(reply='{"choice": "clean", "reason": "clean"}')

    res = privacy_check(
        PathTarget(payload),
        host_config=host_toml,
        attachments={"note": Attachment("inspected note", inspect=True)},
        repo_slug="acme/small",
        runner_override={"fake": _runner},
    )
    assert len(seen_prompts) == 1
    assert "alpha clean" in seen_prompts[0]
    assert "SECRET_NEEDLE" in seen_prompts[0]
    assert "inspected note" in seen_prompts[0]
    assert res.status == "ok" and res.choice == "leak"
    assert res.verdict_stage == "fast"
    assert res.recheck_hint is not None

    # Runtime input_too_large on the fast inline call escalates automatically to strong sandbox.
    (payload / "b.txt").write_text("beta clean\n", encoding="utf-8")
    calls: list[tuple[str, bool]] = []

    def _escalate_on_too_large(req: SeatRequest) -> SeatResult:
        calls.append((req.seat.name, CODE_MOUNT in req.mounts))
        if req.seat.name == "fast":
            return SeatResult(
                error_kind="input_too_large",
                error_message="estimated tokens exceed limit",
            )
        assert "### File contents" not in req.prompt
        assert "/code" in req.prompt
        return SeatResult(reply='{"choice": "clean", "reason": "strong verified"}')

    res_esc = privacy_check(
        PathTarget(payload),
        host_config=host_toml,
        repo_slug="acme/small",
        runner_override={"fake": _escalate_on_too_large},
    )
    assert res_esc.status == "ok" and res_esc.choice == "clean"
    assert res_esc.verdict_stage == "recheck"
    assert res_esc.recheck_hint is None
    assert calls == [("fast", True), ("strong", True)]
    assert len(res_esc.call_ids) == 2
    assert any(f.error.startswith("input_too_large") for f in res_esc.step_failures)


def test_inline_mode_builtin_runner_uses_tool_free_sandbox_and_escalates_oversized(
    tmp_path: Path, host_config_writer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    payload = tmp_path / "p"
    payload.mkdir()
    (payload / "f.txt").write_text("hello world\n", encoding="utf-8")
    auth_file = tmp_path / "creds.json"
    auth_file.write_text('{"token": "dummy"}\n', encoding="utf-8")
    host_toml = host_config_writer(
        "host.toml",
        runs_database=tmp_path / "runs.sqlite",
        profiles={
            "haiku": ("claude", "claude-haiku-5-5"),
            "opus": ("claude", "claude-opus-5-5"),
        },
        panel={"finders": ["opus"], "voters": ["opus"], "classifier": "opus"},
        extra_toml=(
            "[harnesses.claude]\n"
            f'auth_files = ["{auth_file}"]\n'
            'pass_env = ["CUSTOM_VAR"]\n'
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "haiku"\n'
            'recheck_classifier = "opus"\n'
        ),
    )

    captured_calls: list[dict[str, Any]] = []

    def _fake_agentkit_run(prompt: str, **kwargs: Any) -> CallResult:
        entry = {"prompt": prompt, **kwargs}
        captured_calls.append(entry)
        cfg = kwargs["config"]
        tools = kwargs.get("tools")
        rec = CallRecord(
            call_id=f"c{len(captured_calls)}",
            written=datetime(2026, 12, 13, tzinfo=UTC),
            duration_ms=10,
            source="agentkit-review",
            tags={},
            runner="claude",
            model=cfg.model,
            effort="medium",
            workspace_kind="sandbox",
            tools_kind="allowlist" if isinstance(tools, AllowlistTools) else "full",
            status="ok",
            error_kind=None,
            error_message="",
            usage=TokenUsage(),
            home_isolated=True,
            native_session_id=None,
            prompt=prompt,
            reply='{"choice": "clean", "reason": "ok"}',
            transcript=b"",
        )
        return CallResult(record=rec)

    monkeypatch.setattr(agentkit.agent, "run", _fake_agentkit_run)
    res = privacy_check(PathTarget(payload), host_config=host_toml)
    assert res.status == "ok" and res.choice == "clean"
    assert res.verdict_stage == "fast"
    assert len(captured_calls) == 1
    first = captured_calls[0]
    assert first["config"].model == "claude-haiku-5-5"
    assert isinstance(first["workspace"], SandboxWorkspace)
    assert dict(first["workspace"].mounts) == {}
    assert first["workspace"].cwd == DEFAULT_SANDBOX_CWD
    assert first["workspace"].auth_files == (auth_file.resolve(),)
    assert first["workspace"].pass_env == ("CUSTOM_VAR",)
    assert first["tools"] == AllowlistTools(allow_readonly_builtins=False)
    assert "hello world" in first["prompt"]

    # Exceed Haiku's 95k-token window (still below DEFAULT_INLINE_MAX_BYTES) -> auto-escalates to Opus sandbox!
    big_payload = tmp_path / "big_haiku"
    big_payload.mkdir()
    (big_payload / "big.txt").write_text("a" * 160_000 + "\n", encoding="utf-8")
    res_big = privacy_check(PathTarget(big_payload), host_config=host_toml)
    assert res_big.status == "ok" and res_big.choice == "clean"
    assert res_big.verdict_stage == "recheck"
    assert res_big.recheck_hint is None
    assert len(captured_calls) == 2
    second = captured_calls[1]
    assert second["config"].model == "claude-opus-5-5"
    assert CODE_MOUNT in second["workspace"].mounts
    code = second["workspace"].mounts[CODE_MOUNT]
    assert second["tools"] == inspection_tools({CODE_MOUNT: code})[0]
    assert "### File contents" not in second["prompt"]
    assert "/code" in second["prompt"]

    # Retry hits cached recheck verdict without calling any model again.
    res_cached = privacy_check(PathTarget(big_payload), host_config=host_toml)
    assert res_cached.choice == "clean" and res_cached.verdict_stage == "recheck"
    assert len(captured_calls) == 2


def test_inline_oversized_unknown_model_falls_back_without_recheck_classifiers(
    tmp_path: Path, host_config_writer: Any
) -> None:
    payload = tmp_path / "huge"
    payload.mkdir()
    (payload / "huge.txt").write_text(
        "z" * (DEFAULT_INLINE_MAX_BYTES + 1024) + "\n", encoding="utf-8"
    )
    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite",
        extra_toml='[privacy_check]\nmode = "inline"\nclassifier = "fast"\n',
    )

    seen: list[SeatRequest] = []

    def _runner(req: SeatRequest) -> SeatResult:
        seen.append(req)
        return SeatResult(reply='{"choice": "leak", "reason": "found in sandbox"}')

    res = privacy_check(
        PathTarget(payload),
        host_config=host_toml,
        runner_override={"fake": _runner},
    )
    assert res.status == "ok" and res.choice == "leak"
    assert res.verdict_stage == "fast"
    assert len(seen) == 1
    assert seen[0].seat.name == "fast"
    assert CODE_MOUNT in seen[0].mounts
    assert "### File contents" not in seen[0].prompt
    assert "/code" in seen[0].prompt


@pytest.mark.parametrize("path", ["escalation", "sandbox", "recheck"])
def test_every_sandbox_run_mounts_untruncated_commits(
    tmp_path: Path, git_repo: Any, host_config_writer: Any, path: str
) -> None:
    base_sha = git_repo.commit("base", files={"f.txt": "base\n"})

    long_subject = "long-subject-" + ("x" * 240) + "-SECRET_TAIL"
    size = DEFAULT_INLINE_MAX_BYTES + 1024 if path == "escalation" else 1
    head_sha = git_repo.commit(long_subject, files={"f.txt": "z" * size + "\n"})

    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite",
        extra_toml=(
            "[privacy_check]\n"
            f'mode = "{"sandbox" if path == "sandbox" else "inline"}"\n'
            'classifier = "fast"\n'
            'recheck_classifier = "strong"\n'
        ),
    )

    seen: list[SeatRequest] = []
    commit_lists: list[str] = []

    def _runner(req: SeatRequest) -> SeatResult:
        seen.append(req)
        if commits_file := req.mounts.get(PurePosixPath("/commits.txt")):
            commit_lists.append(commits_file.read_text(encoding="utf-8"))
        return SeatResult(reply='{"choice": "leak", "reason": "secret in commit"}')

    res = privacy_check(
        GitTarget(repo=git_repo.path, base=base_sha, head=head_sha),
        host_config=host_toml,
        runner_override={"fake": _runner},
    )
    if path == "recheck":
        assert res.verdict_stage == "fast" and not commit_lists
        res = privacy_recheck(
            verdict_id=res.verdict_id,
            host_config=host_toml,
            runner_override={"fake": _runner},
        )
    assert res.status == "ok" and res.choice == "leak"
    assert res.verdict_stage == ("fast" if path == "sandbox" else "recheck")
    assert len(commit_lists) == 1 and long_subject in commit_lists[0]
    assert "/commits.txt" in seen[-1].prompt


def test_privacy_rules_digest_v5_invalidates_v4_and_distinguishes_modes() -> None:
    spec = ClassifierSpec(
        name="privacy-check",
        question="Q",
        choices=(ClassifyChoice("clean", "ok"), ClassifyChoice("leak", "no")),
        rules_text="R",
    )
    seat = SeatProfile(name="s", runner="fake", model="m")
    sandbox_digest = privacy_rules_digest(
        spec, secrets_only=False, classifiers=((seat,),), mode="sandbox"
    )
    sandbox_payload = json.dumps(
        {
            "choices": [["clean", "ok"], ["leak", "no"]],
            "classifiers": [["s", "fake", "m", "high"]],
            "min_classifiers": 1,
            "min_recheck_classifiers": 0,
            "mode": "sandbox",
            "question": "Q",
            "recheck_classifiers": [],
            "regex_rules": [],
            "rules_text": "R",
            "secrets_only": False,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    legacy_v4 = hashlib.sha256(
        b"agentkit-review-privacy-rules/4\n" + sandbox_payload
    ).hexdigest()
    expected_v5 = hashlib.sha256(
        b"agentkit-review-privacy-rules/5\n" + sandbox_payload
    ).hexdigest()
    assert sandbox_digest == expected_v5
    assert sandbox_digest != legacy_v4

    inline_digest = privacy_rules_digest(
        spec, secrets_only=False, classifiers=((seat,),), mode="inline"
    )
    assert inline_digest != sandbox_digest

    alt = SeatProfile(name="alt", runner="fake", model="m2")
    chain_digest = privacy_rules_digest(
        spec, secrets_only=False, classifiers=((seat, alt),), mode="sandbox"
    )
    reversed_chain_digest = privacy_rules_digest(
        spec, secrets_only=False, classifiers=((alt, seat),), mode="sandbox"
    )
    assert chain_digest != expected_v5
    assert chain_digest != reversed_chain_digest


def test_inline_window_checks_primary_seat_not_unused_smaller_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fake_limit(
        model: str,
        _system: object,
        _prompt: str,
        *,
        tools: object = None,
        include_cli_overhead: bool = True,
    ) -> str | None:
        return "too large" if model == "small-fallback" else None

    monkeypatch.setattr(
        "agentkit.review._workflow.privacy_fast.check_input_limit", _fake_limit
    )
    host_toml = tmp_path / "host.toml"
    host_toml.write_text(
        "runs_database = false\n"
        "calls_database = false\n"
        "[limits]\n"
        'staging_dir = "/tmp"\n'
        "[retries]\n"
        "waits_seconds = []\n"
        "[profiles.primary]\n"
        'runner = "claude"\n'
        'model = "large-primary"\n'
        "[profiles.fallback]\n"
        'runner = "claude"\n'
        'model = "small-fallback"\n'
        "[profiles.recheck]\n"
        'runner = "claude"\n'
        'model = "recheck-model"\n'
        "[privacy_check]\n"
        'mode = "inline"\n'
        'classifiers = [["primary", "fallback"]]\n'
        'recheck_classifier = "recheck"\n',
        encoding="utf-8",
    )
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    (target_dir / "note.txt").write_text("clean content\n", encoding="utf-8")

    seen: list[str] = []

    def _runner(req: SeatRequest) -> SeatResult:
        seen.append(req.seat.name)
        return SeatResult(reply='{"choice": "clean", "reason": "ok"}')

    res = privacy_check(
        PathTarget(path=target_dir),
        host_config=host_toml,
        runner_override={"claude": _runner},
    )
    assert res.status == "ok" and res.choice == "clean"
    assert seen == ["primary"]


def test_privacy_digest_changes_only_when_tie_outcomes_can_change() -> None:
    seat = (SeatProfile("s", "fake", "m"),)
    clean = ClassifyChoice("clean", "ok")
    leak = ClassifyChoice("leak", "no")

    def digest(spec: ClassifierSpec, fast: int, recheck: int) -> str:
        return privacy_rules_digest(
            spec,
            secrets_only=False,
            classifiers=(seat,) * fast,
            recheck_classifiers=(seat,) * recheck,
        )

    for choices in ((leak, clean), (clean, leak)):
        original = ClassifierSpec("privacy-check", "Q", choices)
        priority = replace(original, tie_priority=frozenset({"leak"}))
        for fast, recheck in ((1, 0), (1, 1), (2, 0), (1, 2)):
            changed = digest(original, fast, recheck) != digest(priority, fast, recheck)
            assert changed == (choices[0] == clean and max(fast, recheck) > 1)


def test_stored_v4_privacy_verdict_is_not_reused_under_v5(
    tmp_path: Path, host_config_writer: Any
) -> None:
    import sqlite3

    from agentkit.review import RefusalError

    target_dir = tmp_path / "target"
    target_dir.mkdir()
    (target_dir / "request.json").write_text('{"ok": true}\n', encoding="utf-8")
    runs_db = tmp_path / "runs.sqlite"
    host_toml = host_config_writer.privacy(
        runs_database=runs_db,
        extra_toml=(
            "[privacy_check]\n"
            'mode = "sandbox"\n'
            'classifier = "fast"\n'
            'recheck_classifier = "strong"\n'
        ),
    )

    calls = 0

    def _first(req: SeatRequest) -> SeatResult:
        nonlocal calls
        calls += 1
        return SeatResult(reply='{"choice": "leak", "reason": "stale"}')

    first = privacy_check(
        PathTarget(path=target_dir),
        host_config=host_toml,
        runner_override={"fake": _first},
    )
    assert first.status == "ok" and first.choice == "leak" and calls == 1
    assert first.verdict_id is not None

    # Rewrite the saved row's rules_digest to simulate a pre-fix v4 cached verdict.
    with sqlite3.connect(runs_db) as con:
        con.execute(
            "UPDATE privacy_verdict SET rules_digest = 'legacy-v4-digest', stage = 'recheck'"
        )
        con.commit()

    with pytest.raises(RefusalError, match="privacy rules changed"):
        privacy_recheck(
            verdict_id=first.verdict_id,
            host_config=host_toml,
            runner_override={"fake": _first},
        )

    def _second(req: SeatRequest) -> SeatResult:
        nonlocal calls
        calls += 1
        return SeatResult(reply='{"choice": "clean", "reason": "verified"}')

    second = privacy_check(
        PathTarget(path=target_dir),
        host_config=host_toml,
        runner_override={"fake": _second},
    )
    assert second.status == "ok" and second.choice == "clean" and calls == 2


def test_privacy_recheck_mcp_setup_failure_blocks_without_retrying_or_fabricating_leak(
    tmp_path: Path, host_config_writer: Any
) -> None:
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    (target_dir / "request.json").write_text('{"ok": true}\n', encoding="utf-8")
    host_toml = host_config_writer.privacy(
        runs_database=tmp_path / "runs.sqlite",
        retries=(0, 0),
        extra_toml=(
            "[privacy_check]\n"
            'mode = "sandbox"\n'
            'classifier = "fast"\n'
            'recheck_classifier = "strong"\n'
        ),
    )
    fast = privacy_check(
        PathTarget(path=target_dir),
        host_config=host_toml,
        runner_override={
            "fake": lambda _req: SeatResult(
                reply='{"choice": "leak", "reason": "fast hit"}'
            )
        },
    )
    assert fast.status == "ok" and fast.choice == "leak" and fast.verdict_id is not None

    calls = 0

    def _setup_failed(_req: SeatRequest) -> SeatResult:
        nonlocal calls
        calls += 1
        return SeatResult(
            error_kind="setup_failed",
            error_message="required MCP servers failed to initialize: review",
        )

    res = privacy_recheck(
        verdict_id=fast.verdict_id,
        host_config=host_toml,
        runner_override={"fake": _setup_failed},
    )
    assert calls == 1
    assert res.status == "failed"
    assert res.choice is None
    assert "required MCP servers failed to initialize" in res.reason
