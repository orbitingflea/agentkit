"""Check the installed Markdown resources and the boundary with caller data."""

import json
import os
import shlex
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from agentkit import _markdown
from agentkit._markdown import literal_prefix, render
from agentkit.chat._prompts import (
    DEFAULT_SYSTEM_PROMPT,
    t3_reply_hint,
    t3_system_prompt,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
_TEMPLATES_ROOT = _SRC / "agentkit" / "templates"


def _clean_env(pythonpath: Path) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"AGENT_LAUNCH_HOOK", "AGENTKIT_LAUNCH_HOOK"}
    }
    env["PYTHONPATH"] = str(pythonpath)
    return env


def test_placeholders_only_apply_to_the_template() -> None:
    value = "${reason} $100 {name} 中\n<!-- sources -->\n${sources}"
    assert render("memory/context#trigger", reason=value).endswith(value)
    with pytest.raises(KeyError, match="reason"):
        render("memory/context#trigger")


def test_chat_prompt_edit_fragments_live_in_markdown_template(tmp_path: Path) -> None:
    prompts_src = (
        Path(__file__).resolve().parents[1] / "src/agentkit/chat/_prompts.py"
    ).read_text(encoding="utf-8")
    assert "`" not in prompts_src

    sock = tmp_path / "t3.sock"
    assert (
        render("chat/prompts#edit_cmds", cli="agentkit chat") in DEFAULT_SYSTEM_PROMPT
    )
    assert render(
        "chat/prompts#edit_alt",
        cli=f"agentkit chat t3 --socket {shlex.quote(str(sock.absolute()))}",
    ) in t3_reply_hint(sock)
    assert "edit <msg_id|--last>" not in t3_system_prompt(sock, supports_edit=False)
    assert "edit <msg_id|--last>" not in t3_reply_hint(sock, supports_edit=False)


def test_filesystem_templates_do_not_import_importlib_resources() -> None:
    probe = """
import json, sys
import agentkit._markdown as m

after_import = "importlib.resources" in sys.modules
rendered = m.render("memory/cli#state")
prefix = m.literal_prefix("memory/context#trigger")
after_render = "importlib.resources" in sys.modules

missing_exc = None
try:
    m.render("memory/does_not_exist")
except Exception as exc:
    missing_exc = type(exc).__name__
after_missing = "importlib.resources" in sys.modules

print(json.dumps({
    "after_import": after_import,
    "after_render": after_render,
    "after_missing": after_missing,
    "rendered": rendered,
    "prefix": prefix,
    "missing_exc": missing_exc,
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=_clean_env(_SRC),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    result = json.loads(proc.stdout)
    assert result["after_import"] is False
    assert result["after_render"] is False
    assert result["after_missing"] is False
    assert result["rendered"] == render("memory/cli#state")
    assert result["prefix"] == literal_prefix("memory/context#trigger")
    assert result["missing_exc"] == "FileNotFoundError"


def test_filesystem_and_importlib_resources_fallback_match_for_all_templates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    template_paths = sorted(
        p.relative_to(_TEMPLATES_ROOT).with_suffix("").as_posix()
        for p in _TEMPLATES_ROOT.rglob("*.md")
    )
    assert template_paths

    _markdown._templates.cache_clear()
    try:
        fs_templates = {
            rel: {k: v.template for k, v in _markdown._templates(rel).items()}
            for rel in template_paths
        }

        monkeypatch.setattr(_markdown, "__file__", None)
        _markdown._templates.cache_clear()
        res_templates = {
            rel: {k: v.template for k, v in _markdown._templates(rel).items()}
            for rel in template_paths
        }
    finally:
        _markdown._templates.cache_clear()

    assert fs_templates == res_templates


def test_zipimport_fallback_loads_templates_lazily(tmp_path: Path) -> None:
    bundle = tmp_path / "agentkit_bundle.zip"
    with zipfile.ZipFile(bundle, "w") as zf:
        zf.writestr("agentkit/__init__.py", "")
        zf.write(_SRC / "agentkit" / "_markdown.py", "agentkit/_markdown.py")
        zf.write(
            _TEMPLATES_ROOT / "memory" / "cli.md",
            "agentkit/templates/memory/cli.md",
        )
        zf.write(
            _TEMPLATES_ROOT / "memory" / "context.md",
            "agentkit/templates/memory/context.md",
        )

    probe = """
import json, sys
import agentkit._markdown as m

after_import = "importlib.resources" in sys.modules
rendered = m.render("memory/cli#state")
prefix = m.literal_prefix("memory/context#trigger")
after_render = "importlib.resources" in sys.modules

missing_exc = None
try:
    m.render("memory/does_not_exist")
except Exception as exc:
    missing_exc = type(exc).__name__

print(json.dumps({
    "file": m.__file__,
    "loader": type(m.__loader__).__name__,
    "after_import": after_import,
    "after_render": after_render,
    "rendered": rendered,
    "prefix": prefix,
    "missing_exc": missing_exc,
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=_clean_env(bundle),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    result = json.loads(proc.stdout)
    assert result["loader"] == "zipimporter"
    assert str(bundle) in result["file"]
    assert result["after_import"] is False
    assert result["after_render"] is True
    assert result["rendered"] == render("memory/cli#state")
    assert result["prefix"] == literal_prefix("memory/context#trigger")
    assert result["missing_exc"] == "FileNotFoundError"


def test_duplicate_section_and_missing_section_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_pkg = tmp_path / "agentkit"
    (fake_pkg / "templates" / "demo").mkdir(parents=True)
    (fake_pkg / "_markdown.py").write_text("", encoding="utf-8")
    (fake_pkg / "templates" / "demo" / "dup.md").write_text(
        "<!-- a -->\nfirst\n<!-- a -->\nsecond\n", encoding="utf-8"
    )
    (fake_pkg / "templates" / "demo" / "ok.md").write_text(
        "<!-- a -->\nhello\n", encoding="utf-8"
    )

    monkeypatch.setattr(_markdown, "__file__", str(fake_pkg / "_markdown.py"))
    _markdown._templates.cache_clear()
    try:
        with pytest.raises(ValueError, match="duplicate section demo/dup#a"):
            render("demo/dup#a")
        with pytest.raises(KeyError):
            render("demo/ok#missing")
    finally:
        _markdown._templates.cache_clear()
