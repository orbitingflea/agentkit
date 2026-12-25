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
