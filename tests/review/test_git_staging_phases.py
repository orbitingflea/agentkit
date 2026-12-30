"""Regression tests for two-phase GitTarget staging before cache checks."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fakes import claude_tool_call

import agentkit.agent
import agentkit.review._workspace.frozen as frozen_mod
from agentkit.agent import (
    AllowlistTools,
    CallRecord,
    CallResult,
    CustomRunner,
    SandboxWorkspace,
    TokenUsage,
)
from agentkit.review import (
    CODE_MOUNT,
    Attachment,
    GitTarget,
    InputError,
    PathTarget,
    SeatRequest,
    SeatResult,
    privacy_check,
    privacy_recheck,
)
from agentkit.review._workflow.privacy_fast import DEFAULT_INLINE_MAX_BYTES
from agentkit.review._workflow.run import execute_review
from agentkit.review._workspace import freeze_workspace, resolve_inputs


def _spy_materialize(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    calls: list[Path] = []
    real = frozen_mod._materialize_git_tree

    def _wrapped(source: Any, stage_code: Path, diff_bytes: bytes) -> bool:
        calls.append(stage_code)
        return real(source, stage_code, diff_bytes)

    monkeypatch.setattr(frozen_mod, "_materialize_git_tree", _wrapped)
    return calls


def _fake_call_result(
    call_id: str,
    prompt: str,
    model: str,
    tools: object,
    reply: str | None = '{"choice": "clean", "reason": "ok"}',
    *,
    error_kind: Any = None,
    error_message: str = "",
) -> CallResult:
    return CallResult(
        record=CallRecord(
            call_id=call_id,
            written=datetime(2026, 12, 26, tzinfo=UTC),
            duration_ms=5,
            source="agentkit-review",
            tags={},
            runner="claude",
            model=model,
            effort="high",
            workspace_kind="sandbox",
            tools_kind="allowlist" if isinstance(tools, AllowlistTools) else "full",
            status="ok" if error_kind is None else "error",
            error_kind=error_kind,
            error_message=error_message,
            usage=TokenUsage(),
            home_isolated=True,
            native_session_id=None,
            prompt=prompt,
            reply=reply,
            transcript=claude_tool_call("read_file").encode(),
        )
    )


def test_two_phase_git_workspace_preserves_input_id_attachments_and_max_bytes(
    tmp_path: Path, git_repo: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    git_repo.commit("base", files={"app.py": "x = 1\n"})
    git_repo.branch("feat")
    git_repo.commit("feat", files={"app.py": "x = 2\n", "added.txt": "hello\n"})
    att_file = tmp_path / "extra.txt"
    att_file.write_text("attached body\n", encoding="utf-8")
    atts = {
        "extra.txt": att_file,
        "note.txt": Attachment("inspected note\n", inspect=True),
    }
    target = GitTarget(repo=git_repo.path, base="main", head="feat")
    resolved = resolve_inputs(target, atts)
    materialize_calls = _spy_materialize(monkeypatch)

    with freeze_workspace(resolved, staging_dir=tmp_path / "eager") as eager:
        eager_snap = (
            eager.input_id,
            eager.commits,
            eager.changed_paths,
            eager.diff_bytes,
            dict(eager.attachment_digests),
            eager.inspected_attachments,
        )
        assert (eager.mounts[CODE_MOUNT] / "app.py").read_text(
            encoding="utf-8"
        ) == "x = 2\n"
    assert len(materialize_calls) == 1

    materialize_calls.clear()
    with freeze_workspace(
        resolved, staging_dir=tmp_path / "deferred", defer_git_code=True
    ) as deferred:
        assert (
            deferred.input_id,
            deferred.commits,
            deferred.changed_paths,
            deferred.diff_bytes,
            dict(deferred.attachment_digests),
            deferred.inspected_attachments,
        ) == eager_snap
        assert materialize_calls == []
        assert not deferred.mounts[CODE_MOUNT].exists()
        assert (
            deferred.mounts[deferred.attachments["note.txt"]].read_text(
                encoding="utf-8"
            )
            == "inspected note\n"
        )

        deferred.ensure_code()
        deferred.ensure_code()
        assert len(materialize_calls) == 1
        assert (deferred.mounts[CODE_MOUNT] / "app.py").read_text(
            encoding="utf-8"
        ) == "x = 2\n"
        assert (deferred.mounts[CODE_MOUNT] / "added.txt").read_text(
            encoding="utf-8"
        ) == "hello\n"

    # max_bytes still rejects oversized diffs and attachments before /code is built.
    materialize_calls.clear()
    with (
        pytest.raises(InputError, match="diff exceeds max_bytes"),
        freeze_workspace(
            resolved, staging_dir=tmp_path / "tiny", max_bytes=10, defer_git_code=True
        ),
    ):
        pass
    assert materialize_calls == []

    big_att = tmp_path / "big.txt"
    big_att.write_text("z" * 500, encoding="utf-8")
    resolved_big_att = resolve_inputs(target, {"big.txt": big_att})
    with (
        pytest.raises(InputError, match="exceeds max_bytes"),
        freeze_workspace(
            resolved_big_att,
            staging_dir=tmp_path / "tiny_att",
            max_bytes=len(eager_snap[3]) + 10,
            defer_git_code=True,
        ),
    ):
        pass
    assert materialize_calls == []

    # PathTarget keeps its eager staging behavior even when defer_git_code=True.
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "doc.txt").write_text("plain text\n", encoding="utf-8")
    with freeze_workspace(
        resolve_inputs(PathTarget(plain), {}),
        staging_dir=tmp_path / "plain_stage",
        defer_git_code=True,
    ) as pws:
        assert (pws.mounts[CODE_MOUNT] / "doc.txt").read_text(
            encoding="utf-8"
        ) == "plain text\n"
    assert materialize_calls == []


def test_privacy_check_inline_builtin_skips_code_and_escalates_once(
    tmp_path: Path,
    git_repo: Any,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_sha = git_repo.commit("base", files={"app.py": "x = 1\n"})
    head_sha = git_repo.commit("feat", files={"app.py": "x = 2\n"})
    runs_db = tmp_path / "runs.sqlite"
    host_toml = host_config_writer(
        "host.toml",
        runs_database=runs_db,
        profiles={
            "haiku": ("claude", "claude-haiku-5-5"),
            "opus": ("claude", "claude-opus-5-5"),
        },
        panel={"finders": ["opus"], "voters": ["opus"], "classifier": "opus"},
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "haiku"\n'
            'recheck_classifier = "opus"\n'
        ),
    )

    materialize_calls = _spy_materialize(monkeypatch)
    seen_calls: list[dict[str, Any]] = []
    mode = {"behavior": "leak_fast"}

    def _fake_agentkit_run(prompt: str, **kwargs: Any) -> CallResult:
        ws = kwargs["workspace"]
        assert isinstance(ws, SandboxWorkspace)
        seen_calls.append(
            {
                "model": kwargs["config"].model,
                "mounts": dict(ws.mounts),
                "code_text": (
                    (ws.mounts[CODE_MOUNT] / "app.py").read_text(encoding="utf-8")
                    if CODE_MOUNT in ws.mounts
                    else None
                ),
            }
        )
        cid = f"c{len(seen_calls)}"
        if (
            mode["behavior"] == "leak_fast"
            and kwargs["config"].model == "claude-haiku-5-5"
        ):
            return _fake_call_result(
                cid,
                prompt,
                kwargs["config"].model,
                kwargs.get("tools"),
                '{"choice": "leak", "reason": "fast flagged"}',
            )
        if (
            mode["behavior"] == "too_large"
            and kwargs["config"].model == "claude-haiku-5-5"
        ):
            return _fake_call_result(
                cid,
                prompt,
                kwargs["config"].model,
                kwargs.get("tools"),
                None,
                error_kind="input_too_large",
                error_message="prompt exceeded model limit",
            )
        return _fake_call_result(
            cid,
            prompt,
            kwargs["config"].model,
            kwargs.get("tools"),
            '{"choice": "clean", "reason": "verified"}',
        )

    monkeypatch.setattr(agentkit.agent, "run", _fake_agentkit_run)
    target = GitTarget(repo=git_repo.path, base=base_sha, head=head_sha)
    atts = {"note": Attachment("inspected note\n", inspect=True)}

    # 1. Inline built-in cache miss never builds /code and still saves recheck snapshot.
    res = privacy_check(target, host_config=host_toml, attachments=atts)
    assert res.status == "ok" and res.choice == "leak" and res.verdict_id is not None
    assert res.recheck_hint is not None
    assert materialize_calls == []
    assert seen_calls[-1]["mounts"] == {}

    # 2. Cache hit never builds /code or calls the model.
    cached = privacy_check(target, host_config=host_toml, attachments=atts)
    assert cached.verdict_id == res.verdict_id and cached.choice == "leak"
    assert materialize_calls == []
    assert len(seen_calls) == 1

    # 3. privacy_recheck materializes /code once and mounts the real applied tree.
    rechecked = privacy_recheck(verdict_id=res.verdict_id, host_config=host_toml)
    assert rechecked.status == "ok" and rechecked.choice == "clean"
    assert len(materialize_calls) == 1
    assert seen_calls[-1]["code_text"] == "x = 2\n"

    # 4. Already-finalized privacy_recheck by target skips building /code.
    rechecked_again = privacy_recheck(target, host_config=host_toml, attachments=atts)
    assert (
        rechecked_again.choice == "clean" and rechecked_again.verdict_stage == "recheck"
    )
    assert len(materialize_calls) == 1

    # 5. Runtime input_too_large escalates to sandbox fallback and builds /code once.
    head2 = git_repo.commit("feat2", files={"app.py": "x = 3\n"})
    target2 = GitTarget(repo=git_repo.path, base=base_sha, head=head2)
    mode["behavior"] = "too_large"
    materialize_calls.clear()
    esc = privacy_check(target2, host_config=host_toml)
    assert (
        esc.status == "ok" and esc.choice == "clean" and esc.verdict_stage == "recheck"
    )
    assert len(materialize_calls) == 1
    assert seen_calls[-2]["mounts"] == {}
    assert seen_calls[-1]["code_text"] == "x = 3\n"

    # 6. Oversized inline diff escalates before inline run and builds /code once.
    head3 = git_repo.commit(
        "huge",
        files={
            "app.py": "x = 4\n",
            "big.txt": "z" * (DEFAULT_INLINE_MAX_BYTES + 2048) + "\n",
        },
    )
    target3 = GitTarget(repo=git_repo.path, base=base_sha, head=head3)
    mode["behavior"] = "clean"
    materialize_calls.clear()
    huge_res = privacy_check(target3, host_config=host_toml)
    assert huge_res.status == "ok" and huge_res.verdict_stage == "recheck"
    assert len(materialize_calls) == 1
    assert seen_calls[-1]["code_text"] == "x = 4\n"


def test_privacy_check_inline_custom_runner_prescan_and_mixed_fallback(
    tmp_path: Path,
    git_repo: Any,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_sha = git_repo.commit("base", files={"app.py": "x = 1\n"})
    head_sha = git_repo.commit("feat", files={"app.py": "x = 2\n"})
    target = GitTarget(repo=git_repo.path, base=base_sha, head=head_sha)
    runs_db = tmp_path / "runs.sqlite"
    materialize_calls = _spy_materialize(monkeypatch)

    # 1. Custom runner in inline mode gets /code on cache miss, built once even on escalation.
    plug = host_config_writer.write_plugin(
        "custom_inline.py",
        "from agentkit.review import CODE_MOUNT\n"
        "def run(req):\n"
        "    assert CODE_MOUNT in req.mounts\n"
        "    txt = (req.mounts[CODE_MOUNT] / 'app.py').read_text(encoding='utf-8')\n"
        "    assert txt == 'x = 2\\n'\n"
        "    if req.seat.name == 'fast':\n"
        "        return SeatResult(error_kind='input_too_large', error_message='too big')\n"
        '    return SeatResult(reply=\'{"choice": "clean", "reason": "ok"}\')\n',
    )
    host_custom = host_config_writer(
        "custom.toml",
        runs_database=runs_db,
        runners={"myrunner": (plug, "run")},
        profiles={
            "fast": ("myrunner", "m-fast"),
            "strong": ("myrunner", "m-strong"),
        },
        panel={"finders": ["strong"], "voters": ["strong"], "classifier": "strong"},
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            'recheck_classifier = "strong"\n'
        ),
    )
    res_custom = privacy_check(target, host_config=host_custom)
    assert res_custom.status == "ok" and res_custom.choice == "clean"
    assert res_custom.verdict_stage == "recheck"
    assert len(materialize_calls) == 1

    # Cache hit skips /code even when the configured runner is custom.
    res_custom_cached = privacy_check(target, host_config=host_custom)
    assert res_custom_cached.verdict_id == res_custom.verdict_id
    assert len(materialize_calls) == 1

    # 2. Pre-scan block skips /code and still writes a valid recheck snapshot.
    head_leak = git_repo.commit("leak", files={"app.py": "SECRET_TOKEN_12345\n"})
    target_leak = GitTarget(repo=git_repo.path, base=base_sha, head=head_leak)
    host_regex = host_config_writer.privacy(
        "regex.toml",
        runs_database=tmp_path / "regex_runs.sqlite",
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifier = "fast"\n'
            'recheck_classifier = "strong"\n'
            "[[privacy_check.regex_rules]]\n"
            'name = "token"\n'
            'pattern = "SECRET_TOKEN_[0-9]+"\n'
        ),
    )
    materialize_calls.clear()
    res_block = privacy_check(
        target_leak,
        host_config=host_regex,
        runner_override={
            "fake": lambda _: (_ for _ in ()).throw(AssertionError("should not run"))
        },
    )
    assert res_block.choice == "leak" and res_block.recheck_hint is not None
    assert materialize_calls == []

    # 3. Mixed fallback chain [built-in, custom] only materializes /code on fallback.
    host_chain = host_config_writer(
        "chain.toml",
        runs_database=None,
        profiles={
            "primary": ("claude", "claude-haiku-5-5"),
            "backup": ("custom_override", "m-backup"),
        },
        panel={"finders": ["primary"], "voters": ["primary"], "classifier": "primary"},
        extra_toml=(
            "[privacy_check]\n"
            'mode = "inline"\n'
            'classifiers = [["primary", "backup"]]\n'
        ),
    )
    primary_fails = {"flag": False}
    real_agent_run = agentkit.agent.run

    def _fake_chain_run(prompt: str, **kwargs: Any) -> CallResult:
        if isinstance(kwargs["config"].runner, CustomRunner):
            return real_agent_run(prompt, **kwargs)
        if primary_fails["flag"]:
            return _fake_call_result(
                "c_fail",
                prompt,
                kwargs["config"].model,
                kwargs.get("tools"),
                None,
                error_kind="setup_failed",
                error_message="offline",
            )
        return _fake_call_result(
            "c_ok", prompt, kwargs["config"].model, kwargs.get("tools")
        )

    backup_code_seen: list[str] = []

    def _backup_runner(req: SeatRequest) -> SeatResult:
        backup_code_seen.append(
            (req.mounts[CODE_MOUNT] / "app.py").read_text(encoding="utf-8")
        )
        return SeatResult(reply='{"choice": "clean", "reason": "backup ok"}')

    monkeypatch.setattr(agentkit.agent, "run", _fake_chain_run)
    materialize_calls.clear()
    ok_primary = privacy_check(
        target,
        host_config=host_chain,
        runner_override={"custom_override": _backup_runner},
    )
    assert ok_primary.status == "ok" and ok_primary.choice == "clean"
    assert materialize_calls == []
    assert backup_code_seen == []

    primary_fails["flag"] = True
    ok_backup = privacy_check(
        target,
        host_config=host_chain,
        runner_override={"custom_override": _backup_runner},
    )
    assert ok_backup.status == "ok" and ok_backup.choice == "clean"
    assert len(materialize_calls) == 1
    assert backup_code_seen == ["x = 2\n"]


def test_execute_review_reuse_cached_ok_skips_code_materialization(
    tmp_path: Path,
    git_repo: Any,
    host_config_writer: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    git_repo.commit(
        "base",
        files={"agentkit.review.toml": "[code_review]\n", "app.py": "x = 1\n"},
    )
    git_repo.branch("feat")
    git_repo.commit("feat", files={"app.py": "x = 2\n"})
    target = GitTarget(repo=git_repo.path, base="main", head="feat")
    runs_db = tmp_path / "runs.sqlite"
    host = host_config_writer(
        "review.toml",
        runs_database=runs_db,
        profiles={"a": ("fake", "m1")},
        panel={"finders": ["a"], "voters": ["a"], "classifier": "a"},
    )
    materialize_calls = _spy_materialize(monkeypatch)
    seen_code: list[str] = []

    def _runner(req: SeatRequest) -> SeatResult:
        seen_code.append(
            (req.mounts[CODE_MOUNT] / "app.py").read_text(encoding="utf-8")
        )
        return SeatResult(reply='{"issues": []}')

    r1 = execute_review(
        target,
        host_config=host,
        attachments={},
        runner_override={"fake": _runner},
        reuse_cached_ok=True,
    )
    assert r1.status == "ok"
    assert len(materialize_calls) == 1
    assert seen_code == ["x = 2\n"]

    # Cache hit returns cached result without materializing /code or running seats.
    r2 = execute_review(
        target,
        host_config=host,
        attachments={},
        runner_override={
            "fake": lambda _: (_ for _ in ()).throw(AssertionError("should not run"))
        },
        reuse_cached_ok=True,
    )
    assert r2.status == "ok" and r2.run_id == r1.run_id and r2.input_id == r1.input_id
    assert len(materialize_calls) == 1

    # Fresh uncached run materializes /code once again.
    r3 = execute_review(
        target,
        host_config=host,
        attachments={},
        runner_override={"fake": _runner},
        reuse_cached_ok=False,
    )
    assert r3.status == "ok" and r3.run_id != r1.run_id
    assert len(materialize_calls) == 2
