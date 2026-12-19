"""Regression tests for write-lint secret scrubbing (#258)."""

from __future__ import annotations

from pathlib import Path

from agentkit.memory import (
    CompactorConfig,
    ExtractorConfig,
    HostConfig,
    HostIdentity,
    HostPaths,
    OrganizerRequest,
    OrganizerResult,
    Pool,
    RunnerSpec,
    SeatProfile,
    SourcesConfig,
    StoreLayout,
    WriteLintConfig,
    init_v3_pool,
)
from agentkit.memory._write_lint import (
    WRITE_LINT_LOG_FILENAME,
    evaluate_soft_write_lint,
)


def _ext_cfg(
    synced: Path,
    state: Path,
    *,
    write_lint: WriteLintConfig | None = None,
    custom_runners: dict[str, RunnerSpec] | None = None,
) -> HostConfig:
    ext = SeatProfile(name="ext", runner="fake", model="m", effort="low")
    return HostConfig(
        host=HostIdentity(id="h1", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced), state_dir=state, sources=SourcesConfig()
        ),
        extractor=ExtractorConfig(
            profile=ext,
            chunk_step_tokens=30_000,
            chunk_overlap_tokens=0,
            idle_fallback_seconds=0.0,
        ),
        write_lint=write_lint or WriteLintConfig(enabled=False),
        compactor=CompactorConfig(),
        custom_runners=custom_runners or {},
    )


def test_258_write_lint_scrubs_secrets_from_setup_and_runner_exceptions(
    tmp_path: Path,
) -> None:
    synced, state = tmp_path / "synced", tmp_path / "state"
    init_v3_pool(synced, Pool.SYNCED)
    wl_seat = SeatProfile(name="wl", runner="wl_runner", model="m", effort="low")

    secret_sk = "sk-proj-abc1234567890xyzABCDEF"
    secret_bearer = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9_secret"
    secret_gh = "ghp_1234567890abcdefghij1234567890"
    secret_api_val = "super_secret_apikey_value_999"

    # Case 1: setup exception (ConfigError) containing secrets.
    bad_runner_file = tmp_path / "bad_runner.py"
    bad_runner_file.write_text(
        f'raise RuntimeError("init failed with {secret_sk} and Bearer {secret_bearer}")\n',
        encoding="utf-8",
    )
    cfg_setup = _ext_cfg(
        synced,
        state,
        write_lint=WriteLintConfig(enabled=True, model_enabled=True, profile=wl_seat),
        custom_runners={"wl_runner": RunnerSpec(file=bad_runner_file, func="run")},
    )
    res_setup = evaluate_soft_write_lint(
        keywords="k",
        summary="Clean summary",
        body="Single atomic invariant.",
        config=cfg_setup,
        state_dir=state,
        session="s-258-setup",
    )
    assert res_setup.model_error_kind == "setup_failed"
    assert secret_sk not in res_setup.model_error_detail
    assert secret_bearer not in res_setup.model_error_detail
    assert "[REDACTED_SECRET]" in res_setup.model_error_detail

    # Case 2: runner execution exception containing credentials.
    def crashing_runner(_req: OrganizerRequest) -> OrganizerResult:
        raise RuntimeError(
            f"upstream 401: api_key={secret_api_val} token={secret_gh} key={secret_sk}"
        )

    cfg_exec = _ext_cfg(
        synced,
        state,
        write_lint=WriteLintConfig(enabled=True, model_enabled=True, profile=wl_seat),
    )
    res_exec = evaluate_soft_write_lint(
        keywords="k",
        summary="Clean summary",
        body="Single atomic invariant.",
        config=cfg_exec,
        state_dir=state,
        session="s-258-exec",
        runner_override={"wl_runner": crashing_runner},
    )
    assert res_exec.model_error_kind == "runner_exception"
    for leaked in (secret_api_val, secret_gh, secret_sk):
        assert leaked not in res_exec.model_error_detail

    # Case 3: structured error without explicit res.secrets still redacts credential tokens.
    res_err = evaluate_soft_write_lint(
        keywords="k",
        summary="Clean summary",
        body="Single atomic invariant.",
        config=cfg_exec,
        state_dir=state,
        session="s-258-err",
        runner_override={
            "wl_runner": lambda _r: OrganizerResult(
                error_kind="runner_error",
                error_message=f"auth error Bearer {secret_bearer} / {secret_sk}",
            )
        },
    )
    assert res_err.model_error_kind == "runner_error"
    assert secret_bearer not in res_err.model_error_detail
    assert secret_sk not in res_err.model_error_detail

    log_raw = (state / WRITE_LINT_LOG_FILENAME).read_text(encoding="utf-8")
    for leaked in (secret_sk, secret_bearer, secret_gh, secret_api_val):
        assert leaked not in log_raw
