from __future__ import annotations

from agentkit.agent import strip_t3_voice_placeholders
from agentkit.agent._view_voice import _VOICE_BOOTSTRAP


def test_strip_t3_voice_placeholders_handles_links_bootstrap_images_and_fences() -> (
    None
):
    assert strip_t3_voice_placeholders("[Voice](t3-context://v1/file/file_1)") == ""
    assert strip_t3_voice_placeholders(_VOICE_BOOTSTRAP) == ""
    assert strip_t3_voice_placeholders(f"Ultrathink:\n{_VOICE_BOOTSTRAP}") == ""
    assert (
        strip_t3_voice_placeholders("Check ![shot](t3-context://v1/file/file_img) now")
        == "Check  now"
    )
    assert (
        strip_t3_voice_placeholders("See [thr](t3-context://v1/thread/thr_1)")
        == "See [thr](t3-context://v1/thread/thr_1)"
    )
    multiline = "[broken\nlink](t3-context://v1/file/file_1)"
    assert strip_t3_voice_placeholders(multiline) == multiline
    fenced = (
        "```md\n"
        "[Voice](t3-context://v1/file/file_1)\n"
        "```\n"
        "Outside [Voice](t3-context://v1/file/file_2)"
    )
    assert (
        strip_t3_voice_placeholders(fenced)
        == "```md\n[Voice](t3-context://v1/file/file_1)\n```\nOutside"
    )
