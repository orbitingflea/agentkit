from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentkit.doc import (
    ENV_CONFIG,
    ENV_STATE_DIR,
    ConfigError,
    StateError,
    ValidationError,
    default_config_path,
    default_state_dir,
    load_config,
    load_state,
    normalize_folder,
    record_folder_visit,
    resolve_single_repo,
    select_repos,
    set_checkpoint,
)


def test_default_paths_honor_env_and_xdg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv(ENV_CONFIG, raising=False)
    monkeypatch.delenv(ENV_STATE_DIR, raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)

    assert default_config_path() == tmp_path / ".config/agentkit-doc/config.toml"
    assert default_state_dir() == tmp_path / ".local/state/agentkit-doc"

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    assert default_config_path() == tmp_path / "xdg-cfg/agentkit-doc/config.toml"
    assert default_state_dir() == tmp_path / "xdg-state/agentkit-doc"

    monkeypatch.setenv(ENV_CONFIG, str(tmp_path / "custom.toml"))
    monkeypatch.setenv(ENV_STATE_DIR, str(tmp_path / "custom-state"))
    assert default_config_path() == tmp_path / "custom.toml"
    assert default_state_dir() == tmp_path / "custom-state"


def test_load_config_valid_and_relative_paths(tmp_path: Path) -> None:
    cfg_file = tmp_path / "cfg" / "config.toml"
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text(
        """
[patrol]
runner = "claude"
model = "test-model"
effort = "medium"
timeout_seconds = 600

[repos.beta]
path = "../beta-docs"
code_roots = ["../code-a"]

[repos.alpha]
path = "../alpha-docs"
transcript_roots = ["../transcripts"]
transcript_archives = ["../archives"]
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert list(cfg.repos.keys()) == ["alpha", "beta"]
    assert cfg.repos["alpha"].path == (tmp_path / "alpha-docs").resolve()
    assert cfg.repos["alpha"].transcript_roots == (
        (tmp_path / "transcripts").resolve(),
    )
    assert cfg.repos["alpha"].transcript_archives == (
        (tmp_path / "archives").resolve(),
    )
    assert cfg.repos["beta"].code_roots == ((tmp_path / "code-a").resolve(),)
    assert cfg.patrol is not None
    assert cfg.patrol.runner == "claude"
    assert cfg.patrol.model == "test-model"
    assert cfg.patrol.effort == "medium"
    assert cfg.patrol.timeout_seconds == 600.0

    assert [r.name for r in select_repos(cfg)] == ["alpha", "beta"]
    assert [r.name for r in select_repos(cfg, "beta")] == ["beta"]
    with pytest.raises(ConfigError, match="unknown repository"):
        select_repos(cfg, "missing")
    with pytest.raises(ConfigError, match="--repo is required"):
        resolve_single_repo(cfg, None, context="mark-visited")


@pytest.mark.parametrize(
    "toml_text,match",
    [
        ("unknown = 1\n", "unknown top-level"),
        ('[repos."bad name"]\npath = "/tmp/x"\n', "invalid repository name"),
        ("[repos.a]\ncode_roots = []\n", "repos.a.path is required"),
        ('[repos.a]\npath = "/tmp/x"\nextra = 1\n', "unknown key"),
        ('[patrol]\nrunner = "invalid"\nmodel = "m"\n', "patrol.runner"),
        ('[patrol]\nrunner = "claude"\nmodel = ""\n', "patrol.model"),
        (
            '[patrol]\nrunner = "claude"\nmodel = "m"\ntimeout_seconds = 0\n',
            "positive finite",
        ),
    ],
)
def test_load_config_validation_errors(
    tmp_path: Path, toml_text: str, match: str
) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(toml_text, encoding="utf-8")
    with pytest.raises(ConfigError, match=match):
        load_config(cfg_file)


def test_state_read_write_and_normalize(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    empty = load_state(state_dir)
    assert empty.repos == {}
    assert not state_dir.exists()

    set_checkpoint(state_dir, "docs", "a" * 40)
    folder, stamp = record_folder_visit(
        state_dir, "docs", "./guides/", visited_at="2026-12-25T10:00:00Z"
    )
    assert folder == "guides"
    assert stamp == "2026-12-25T10:00:00Z"

    loaded = load_state(state_dir)
    assert loaded.repos["docs"].checkpoint == "a" * 40
    assert loaded.repos["docs"].folder_visits == {"guides": "2026-12-25T10:00:00Z"}

    raw = json.loads((state_dir / "state.json").read_text(encoding="utf-8"))
    assert raw["version"] == 1

    (state_dir / "state.json").write_text("{not-json", encoding="utf-8")
    with pytest.raises(StateError):
        load_state(state_dir)


def test_normalize_folder_cases() -> None:
    assert normalize_folder(".") == "."
    assert normalize_folder("./") == "."
    assert normalize_folder("./a/b/") == "a/b"
    for bad in ("", "  ", "/abs", "../escape", "a/../b", "a\\b"):
        with pytest.raises(ValidationError):
            normalize_folder(bad)
