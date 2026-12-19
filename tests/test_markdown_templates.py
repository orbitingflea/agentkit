"""Check the installed Markdown resources and the boundary with caller data."""

from importlib.resources import files

import pytest

from agentkit._markdown import render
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
