"""Tests for Slice 4 stateless sliding-window extractor, hard validation, and mixed-batch safety."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from agentkit._source_hash import file_header_hash8
from agentkit.agent import FileSessionCursor, FileSessionTarget
from agentkit.memory import (
    CompactorConfig,
    ExtractorConfig,
    HostConfig,
    HostIdentity,
    HostPaths,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    WriteLintConfig,
    append_item,
    extract_session,
    init_v3_pool,
    load_item,
    load_routing,
    mint_repo_source,
    show_source,
)
from agentkit.memory._bookmarks import (
    REVIEW_NEEDED_FILENAME,
    bookmark_path,
    load_bookmark,
    target_key,
)
from agentkit.memory._cli import main as cli_main
from tests.memory.conftest import record_injected


def _make_cfg(
    synced: Path | None,
    local: Path | None,
    state: Path,
    *,
    step_tokens: int = 30_000,
    overlap_tokens: int = 10_000,
    write_lint_enabled: bool = False,
) -> HostConfig:
    ext_prof = SeatProfile(name="extractor", runner="fake", model="m-ext", effort="low")
    return HostConfig(
        host=HostIdentity(id="test-host", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced, local=local),
            state_dir=state,
            sources=SourcesConfig(),
        ),
        extractor=ExtractorConfig(
            profile=ext_prof,
            chunk_step_tokens=step_tokens,
            chunk_overlap_tokens=overlap_tokens,
            idle_fallback_seconds=0.0,
        ),
        write_lint=WriteLintConfig(enabled=write_lint_enabled, model_enabled=False),
        compactor=CompactorConfig(),
        custom_runners={},
    )


def _write_transcript(path: Path, lines: list[dict[str, Any]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in lines) + "\n",
        encoding="utf-8",
    )
    return path


def test_sliding_window_overlap_and_verified_source_minting(tmp_path: Path) -> None:
    synced, local, state = tmp_path / "synced", tmp_path / "local", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    init_v3_pool(local, Pool.LOCAL)
    tr = _write_transcript(
        tmp_path / "sess.jsonl",
        [
            {
                "role": "user",
                "ts": "2026-12-10T10:00:00Z",
                "content": "Rule alpha: always set timeout=30s on billing API calls. "
                + "x " * 900,
            },
            {
                "role": "assistant",
                "ts": "2026-12-10T10:01:00Z",
                "content": "Understood, applying timeout=30s on billing API calls. "
                + "y " * 900,
            },
            {
                "role": "user",
                "ts": "2026-12-12T15:30:00Z",
                "content": "Rule beta: use NVMe /var/tmp/cache on this workstation only. "
                + "z " * 900,
            },
        ],
    )
    cfg = _make_cfg(synced, local, state, step_tokens=600, overlap_tokens=300)
    prompts: list[str] = []

    def fake_runner(req: OrganizerRequest) -> OrganizerResult:
        prompts.append(req.prompt)
        if len(prompts) == 1:
            return OrganizerResult(
                reply=json.dumps(
                    [
                        {
                            "pool": "synced",
                            "keywords": "billing, timeout, API",
                            "summary": "Set timeout=30s on billing API calls",
                            "body": "Always pass timeout=30s when calling the billing API so stalled connections fail fast.",
                            "evidence": [
                                {
                                    "line_start": 1,
                                    "line_end": 1,
                                    "quote": "always set timeout=30s on billing API calls",
                                }
                            ],
                            "revises": [],
                        }
                    ]
                )
            )
        if "[L3]" in req.prompt:
            return OrganizerResult(
                reply=json.dumps(
                    [
                        {
                            "pool": "local",
                            "keywords": "nvme, cache, workstation",
                            "summary": "Use /var/tmp/cache on this workstation",
                            "body": "Keep local build caches under /var/tmp/cache on NVMe for fast rebuilds.",
                            "evidence": [
                                {
                                    "line_start": 3,
                                    "line_end": 3,
                                    "quote": "use NVMe /var/tmp/cache on this workstation only",
                                }
                            ],
                            "revises": [],
                        }
                    ]
                )
            )
        return OrganizerResult(reply="[]")

    out = extract_session(
        synced,
        local,
        targets=[FileSessionTarget.from_input(tr)],
        session="sess-win",
        config=cfg,
        state_dir=state,
        runner_override={"fake": fake_runner},
        auto_commit=False,
    )
    assert out.status == "applied"
    assert out.windows_processed >= 2
    assert len(out.created_ids) == 2
    # Subsequent window received read-only preceding overlap context AND already-extracted summary.
    assert any("[READ-ONLY PRECEDING CONTEXT" in p for p in prompts[1:])
    assert any("Set timeout=30s on billing API calls" in p for p in prompts[1:])

    s_id = next(i for i in out.created_ids if i.startswith("s-"))
    l_id = next(i for i in out.created_ids if i.startswith("l-"))
    s_item = load_item(synced / "v3" / "items" / f"{s_id}.md", pool=Pool.SYNCED)
    l_item = load_item(local / "v3" / "items" / f"{l_id}.md", pool=Pool.LOCAL)
    assert s_item.as_of == "2026-12-10"
    assert l_item.as_of == "2026-12-12"
    fh8 = file_header_hash8(tr)
    assert s_item.sources[0].startswith(f"session:sess-win@{fh8}#L1#sha:")

    # End-to-end verification via show_source!
    verified = show_source(
        synced, local, s_id, transcript_roots=[tmp_path], state_dir=state
    )
    assert len(verified) == 1 and verified[0].verified is True

    # Re-running extract_session on unchanged transcript is a zero-LLM noop (bookmark advanced).
    calls_before = len(prompts)
    out2 = extract_session(
        synced,
        local,
        targets=[FileSessionTarget.from_input(tr)],
        session="sess-win",
        config=cfg,
        state_dir=state,
        runner_override={"fake": fake_runner},
        auto_commit=False,
    )
    assert out2.status == "noop" and out2.windows_processed == 0
    assert len(prompts) == calls_before


def test_oversized_single_line_head_tail_cut_and_no_input_too_large_halving(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    head_fact = "CRITICAL_HEAD_RULE: always pin rust toolchain versions."
    tail_fact = "CRITICAL_TAIL_RULE: always pass --locked to cargo clippy in CI."
    huge_line = {
        "role": "user",
        "content": head_fact + (" filler" * 800) + " " + tail_fact,
    }
    tr = _write_transcript(tmp_path / "huge.jsonl", [huge_line])
    cfg = _make_cfg(synced, None, state, step_tokens=300, overlap_tokens=0)

    seen_prompts: list[str] = []

    def fake_runner(req: OrganizerRequest) -> OrganizerResult:
        seen_prompts.append(req.prompt)
        return OrganizerResult(
            reply=json.dumps(
                [
                    {
                        "pool": "synced",
                        "keywords": "cargo, clippy, locked, CI",
                        "summary": "Always pass --locked to cargo clippy in CI",
                        "body": "Run cargo clippy with --locked in CI so Cargo.lock stays deterministic.",
                        "evidence": [
                            {
                                "line_start": 1,
                                "line_end": 1,
                                "quote": tail_fact,
                            }
                        ],
                    }
                ]
            )
        )

    out = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr)],
        session="sess-huge",
        config=cfg,
        state_dir=state,
        runner_override={"fake": fake_runner},
        auto_commit=False,
    )
    assert out.status == "applied"
    assert len(out.created_ids) == 1
    assert out.windows_processed == 1
    assert head_fact in seen_prompts[0] and tail_fact in seen_prompts[0]
    assert "[... truncated ...]" in seen_prompts[0]
    bm = load_bookmark(
        bookmark_path(
            state,
            target_key(StoreLayout(synced=synced), FileSessionTarget.from_input(tr)),
        )
    )
    assert (
        bm is not None
        and isinstance(bm.cursor, FileSessionCursor)
        and bm.cursor.byte_offset == tr.stat().st_size
    )

    # #264 / B3.8: input_too_large fails cleanly in one attempt without step-halving loops.
    tr2 = _write_transcript(tmp_path / "huge2.jsonl", [huge_line])
    calls = 0

    def too_large_runner(_req: OrganizerRequest) -> OrganizerResult:
        nonlocal calls
        calls += 1
        return OrganizerResult(
            error_kind="input_too_large", error_message="context window exceeded"
        )

    out2 = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr2)],
        session="sess-huge2",
        config=cfg,
        state_dir=state,
        runner_override={"fake": too_large_runner},
        auto_commit=False,
    )
    assert out2.status == "runner_failed" and out2.error_kind == "input_too_large"
    assert calls == 1


def test_hard_validation_800_char_split_revises_and_mixed_batch_review_needed(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    code = tmp_path / "code"
    code.mkdir()
    (code / "a.txt").write_text("old rule\n", encoding="utf-8")
    old_id, _ = append_item(
        synced,
        Pool.SYNCED,
        state_dir=state,
        host_tag="a1",
        keywords="retry",
        summary="Old retry rule.",
        sources=[mint_repo_source("a.txt", 1, 1, "old rule")],
        body="Use linear retry.",
        as_of="2026-12-01",
        auto_commit=False,
    )
    record_injected(state, "sess-mix", [old_id])

    secret = "sk-proj-SUPERSECRET1234567890"
    tr = _write_transcript(
        tmp_path / "mix.jsonl",
        [
            {
                "role": "user",
                "ts": "2026-12-13T09:00:00Z",
                "content": f"Replace {old_id}: use exponential backoff instead. Token {secret}",
            }
        ],
    )
    cfg = _make_cfg(synced, None, state)
    seen_prompts: list[str] = []

    def fake_runner(req: OrganizerRequest) -> OrganizerResult:
        seen_prompts.append(req.prompt)
        assert secret not in req.prompt
        assert "[REDACTED_SECRET]" in req.prompt
        if len(seen_prompts) == 1:
            return OrganizerResult(
                reply=json.dumps(
                    [
                        # Draft 1: valid + revises delivered old_id.
                        {
                            "pool": "synced",
                            "keywords": "retry, backoff",
                            "summary": "Use exponential backoff instead of linear retry",
                            "body": "Switch retries to exponential backoff with jitter.",
                            "evidence": [
                                {
                                    "line_start": 1,
                                    "line_end": 1,
                                    "quote": "use exponential backoff instead",
                                }
                            ],
                            "revises": [old_id],
                        },
                        # Draft 2: >800 chars (must ask to split, never compress).
                        {
                            "pool": "synced",
                            "keywords": "huge",
                            "summary": "Too long",
                            "body": "A" * 850,
                            "evidence": [
                                {
                                    "line_start": 1,
                                    "line_end": 1,
                                    "quote": "use exponential backoff instead",
                                }
                            ],
                        },
                        # Draft 3: H5 home path violation in synced (persists failing).
                        {
                            "pool": "synced",
                            "keywords": "home",
                            "summary": "Leak /home/alice/secret",
                            "body": "Located in /home/alice/secret/file.txt.",
                            "evidence": [
                                {
                                    "line_start": 1,
                                    "line_end": 1,
                                    "quote": "use exponential backoff instead",
                                }
                            ],
                        },
                    ]
                )
            )
        # Correction rounds: keep failing draft 3, fix draft 2 by dropping/leaving bad.
        assert "split into independent atomic items, do not compress" in req.prompt
        return OrganizerResult(
            reply=json.dumps(
                [
                    {
                        "pool": "synced",
                        "keywords": "bad-quote",
                        "summary": "Still bad",
                        "body": "Missing quote.",
                        "evidence": [
                            {
                                "line_start": 1,
                                "line_end": 1,
                                "quote": "fabricated quote not in transcript",
                            }
                        ],
                    }
                ]
            )
        )

    out = extract_session(
        synced,
        None,
        targets=[FileSessionTarget.from_input(tr)],
        session="sess-mix",
        config=cfg,
        state_dir=state,
        runner_override={"fake": fake_runner},
        auto_commit=False,
    )
    assert out.status == "applied"
    assert len(out.created_ids) == 1
    assert out.review_needed_count == 1
    # Verify conflicts.json edge created (R2: zero revises frontmatter, atomic conflicts.json).
    new_id = out.created_ids[0]
    raw_md = (synced / "v3" / "items" / f"{new_id}.md").read_text(encoding="utf-8")
    assert "revises:" not in raw_md
    routing = load_routing(synced, None, state_dir=state)
    assert any({c.id_a, c.id_b} == {old_id, new_id} for c in routing.conflicts)

    # Verify review_needed.jsonl is self-contained with raw chunk_text.
    rn_lines = (state / REVIEW_NEEDED_FILENAME).read_text(encoding="utf-8").splitlines()
    assert len(rn_lines) == 1
    rec = json.loads(rn_lines[0])
    assert rec["file_hash8"] == file_header_hash8(tr)
    assert "use exponential backoff instead" in rec["chunk_text"]
    assert "not found verbatim" in rec["error"]


def test_builtin_runner_toolless_and_retry_after_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_runs: list[dict[str, Any]] = []
    captured_ws: list[bool] = []

    class FakeAllowlistTools:
        def __init__(self, *, allow_readonly_builtins: bool = True) -> None:
            self.allow_readonly_builtins = allow_readonly_builtins

    class FakeWorkspace:
        def __init__(self, *, cwd: Path, writable: bool) -> None:
            captured_ws.append(writable)

    class FakeLaunchConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    fake_rec = SimpleNamespace(
        ok=False,
        reply=None,
        transcript=b"",
        duration_ms=5,
        native_session_id=None,
        error_kind="quota_exhausted",
        error_message="429 rate limit exceeded; retry after 120s",
        usage=SimpleNamespace(context_tokens=0),
    )

    fake_agentkit: Any = ModuleType("agentkit.agent")
    fake_agentkit.AllowlistTools = FakeAllowlistTools
    fake_agentkit.CallResult = SimpleNamespace
    fake_agentkit.ConfigError = RuntimeError
    fake_agentkit.HostWorkspace = FakeWorkspace
    fake_agentkit.LaunchConfig = FakeLaunchConfig
    fake_agentkit.Session = SimpleNamespace
    fake_agentkit.default_ledger_path = lambda: None
    fake_agentkit.run = lambda prompt, **kw: (
        captured_runs.append(kw),
        SimpleNamespace(record=fake_rec, ledger_error=None),
    )[1]

    monkeypatch.setattr("agentkit.agent", fake_agentkit)
    monkeypatch.setitem(sys.modules, "agentkit.agent", fake_agentkit)
    sys.modules.pop("agentkit.memory._builtin_runner", None)
    mod = importlib.import_module("agentkit.memory._builtin_runner")
    try:
        runner = mod._BuiltinPassRunner()
        res = runner(
            OrganizerRequest(
                seat=SeatProfile("ext", "claude", "haiku", "low"),
                stage_dir=tmp_path,
                prompt="extract",
                timeout_seconds=10.0,
            )
        )
        assert res.error_kind == "quota_exhausted"
        assert res.retry_after_s == pytest.approx(120.0)
        assert captured_ws == [False]
        assert isinstance(captured_runs[0]["tools"], FakeAllowlistTools)
        assert captured_runs[0]["tools"].allow_readonly_builtins is False
    finally:
        sys.modules.pop("agentkit.memory._builtin_runner", None)


def test_cli_extract_command_foreground_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    tr = _write_transcript(
        tmp_path / "cli.jsonl",
        [
            {
                "role": "user",
                "ts": "2026-12-13T12:00:00Z",
                "content": "Always run pytest with PYTHONPATH=src on cloud VM.",
            }
        ],
    )
    runner_py = tmp_path / "custom_runner.py"
    runner_py.write_text(
        "import json\n"
        "from agentkit.memory import OrganizerResult\n"
        "def run_ext(req):\n"
        "    return OrganizerResult(reply=json.dumps([{\n"
        "        'pool': 'synced', 'keywords': 'pytest, cloud', 'summary': 'Set PYTHONPATH=src on cloud VM',\n"
        "        'body': 'Pass PYTHONPATH=src when running pytest on the cloud VM.',\n"
        "        'evidence': [{'line_start': 1, 'line_end': 1, 'quote': 'Always run pytest with PYTHONPATH=src on cloud VM.'}],\n"
        "    }]))\n",
        encoding="utf-8",
    )
    host_toml = tmp_path / "host.toml"
    host_toml.write_text(
        f'[host]\nid = "h1"\ntag = "a1"\n'
        f'[paths]\nsynced = "{synced}"\nstate_dir = "{state}"\n'
        f'[runners.custom]\nfile = "{runner_py}"\nfunc = "run_ext"\n'
        '[profiles.ext]\nrunner = "custom"\nmodel = "m"\n'
        '[extractor]\nprofile = "ext"\n'
        "[write_lint]\nenabled = false\n",
        encoding="utf-8",
    )
    rc = cli_main(
        [
            "extract",
            "--host",
            str(host_toml),
            "--session",
            "cli-ext-1",
            "--transcript",
            str(tr),
            "--no-commit",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "applied"
    assert len(out["created_ids"]) == 1
    assert out["windows_processed"] == 1
