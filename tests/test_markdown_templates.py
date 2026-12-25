"""Check the installed Markdown resources and the boundary with caller data."""

import shlex
from importlib.resources import files
from pathlib import Path

import pytest

from agentkit._markdown import render
from agentkit.chat._prompts import (
    DEFAULT_SYSTEM_PROMPT,
    t3_reply_hint,
    t3_system_prompt,
)
from agentkit.memory._prompts import MEMORY_CONSTITUTION, build_extractor_prompt


def test_shared_constitution_is_packaged() -> None:
    source = files("agentkit").joinpath("templates/memory/constitution.md")
    text = source.read_text(encoding="utf-8").rstrip("\n")
    assert text and text == MEMORY_CONSTITUTION
    assert build_extractor_prompt(available_pools=[]).count(text) == 1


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
