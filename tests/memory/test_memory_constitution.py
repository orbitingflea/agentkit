import json

from agentkit.memory import Pool
from agentkit.memory._prompts import (
    COMPACTOR_OPERATING_GUIDE,
    MEMORY_CONSTITUTION,
    build_compactor_prompt,
    build_extractor_prompt,
    build_hard_correction_prompt,
    build_soft_correction_prompt,
    build_write_lint_prompt,
)
from agentkit.memory._selector_format import _est_tokens
from agentkit.memory._write_lint import _parse_model_warnings


def test_all_memory_writing_turns_receive_the_same_constitution() -> None:
    pools = (Pool.SYNCED,)
    for prompt in (
        build_extractor_prompt(available_pools=pools),
        build_hard_correction_prompt(failed_items=[], available_pools=pools),
        build_soft_correction_prompt(flagged_items=[]),
        build_write_lint_prompt(keywords="", summary="", body=""),
        build_compactor_prompt(pool=Pool.SYNCED, slice_text=""),
    ):
        assert prompt.count(MEMORY_CONSTITUTION) == 1


def test_guide_leaves_existing_page_capacity_for_long_cards() -> None:
    assert _est_tokens(COMPACTOR_OPERATING_GUIDE) <= 2064


def test_write_lint_forwards_constitution_warnings() -> None:
    rules = ["writing_style", "repository_fact"]
    reply = {"warnings": [{"rule": rule, "reason": "revise"} for rule in rules]}
    warnings, error = _parse_model_warnings(json.dumps(reply))
    assert not error and warnings is not None
    assert [w.rule for w in warnings] == rules
