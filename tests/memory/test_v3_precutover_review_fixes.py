"""Regression tests for quoted and JSON credential redaction (I09)."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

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
    init_v3_pool,
)
from agentkit.memory._runners import _scrub_secret_text
from agentkit.memory._write_lint import (
    WRITE_LINT_LOG_FILENAME,
    evaluate_soft_write_lint,
)


def _cfg(
    tmp_path: Path,
    *,
    synced: Path,
    write_lint: WriteLintConfig | None = None,
) -> HostConfig:
    ext = SeatProfile(name="ext", runner="fake", model="m", effort="low")
    return HostConfig(
        host=HostIdentity(id="h1", tag="a1"),
        paths=HostPaths(
            layout=StoreLayout(synced=synced),
            state_dir=tmp_path / "state",
            sources=SourcesConfig(),
        ),
        extractor=ExtractorConfig(
            profile=ext,
            chunk_step_tokens=30_000,
            chunk_overlap_tokens=0,
            idle_fallback_seconds=0.0,
        ),
        write_lint=write_lint or WriteLintConfig(enabled=False),
        compactor=CompactorConfig(),
        custom_runners=MappingProxyType({}),
    )


def test_i09_quoted_and_json_credentials_redacted(tmp_path: Path) -> None:
    s1 = "quoted_secret_api_key_value_001"
    s2 = "single_quoted_password_val_002"
    s3 = "json_access_token_secret_003"
    s4 = "json_plain_token_secret_004"
    sample = (
        f"api_key=\"{s1}\" password='{s2}' "
        f'{{"access_token": "{s3}", "token": "{s4}"}} '
        f'{{\\"api_key\\": \\"{s1}\\"}}'
    )
    scrubbed = _scrub_secret_text(sample)
    for secret in (s1, s2, s3, s4):
        assert secret not in scrubbed
    assert "[REDACTED_SECRET]" in scrubbed

    synced = tmp_path / "synced"
    init_v3_pool(synced, Pool.SYNCED)
    wl = SeatProfile(name="wl", runner="wl_runner", model="m", effort="low")
    cfg = _cfg(
        tmp_path,
        synced=synced,
        write_lint=WriteLintConfig(enabled=True, model_enabled=True, profile=wl),
    )

    def boom(_req: OrganizerRequest) -> OrganizerResult:
        raise RuntimeError(f'bad payload: {{"api_key": "{s1}"}} token="{s4}"')

    res = evaluate_soft_write_lint(
        keywords="k",
        summary="Clean summary",
        body="Single invariant.",
        config=cfg,
        state_dir=cfg.paths.state_dir,
        session="s-i09",
        runner_override={"wl_runner": boom},
    )
    assert res.model_error_kind == "runner_exception"
    assert s1 not in res.model_error_detail
    assert s4 not in res.model_error_detail
    log_text = (cfg.paths.state_dir / WRITE_LINT_LOG_FILENAME).read_text(
        encoding="utf-8"
    )
    assert s1 not in log_text and s4 not in log_text
