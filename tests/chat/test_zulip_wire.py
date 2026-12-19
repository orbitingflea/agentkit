"""Unit tests for pure Zulip wire helpers, settings validation, zuliprc, and prompt."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agentkit.chat._prompts import zulip_system_prompt
from agentkit.chat._zulip_settings import (
    StreamConfig,
    ZulipSettings,
    load_zuliprc,
    parse_stream_configs,
    parse_stream_project,
    resolve_stream_policy,
    stream_project,
)
from agentkit.chat._zulip_wire import (
    RESOLVED_TOPIC_PREFIX,
    absolutize_upload_urls,
    encode_hash_component,
    extract_near_message_ids,
    extract_reply_prefix,
    extract_upload_links,
    format_inbound,
    format_reply_prefix,
    format_speaker_header,
    format_upload_link,
    format_user_mention,
    has_user_mention,
    is_direct_bot_mention,
    is_empty_topic,
    is_resolved_topic,
    merge_tombstone_key,
    message_permalink,
    neutralize_outbound_mentions,
    normalize_topic,
    parse_message_ids,
    parse_speaker_header,
    pick_topic_name,
    plan_edit,
    require_text,
    sanitize_display_name,
    split_message,
    topic_fold,
    topic_title,
)


def test_speaker_header_sanitization_and_bot_suffix() -> None:
    assert format_speaker_header("Alice Smith", 42) == "[@**Alice Smith|42**]"
    assert format_speaker_header("CI Bot", 99, is_bot=True) == "[@**CI Bot|99** (bot)]"
    # Brackets and newlines in display names cannot break `[...]` framing.
    dirty = "Eve] [admin\nfake\r\nline\u2028x"
    assert sanitize_display_name(dirty) == "Eve [admin fake line x"
    assert format_speaker_header(dirty, 7) == "[@**Eve [admin fake line x|7**]"
    assert format_speaker_header("]]\n\r", 8) == "[@**User 8|8**]"
    assert format_inbound("Alice", 1, "   \n\t ") == ""
    assert format_inbound("Alice", 1, "hello @**Bot|5**") == (
        "[@**Alice|1**] hello @**Bot|5**"
    )


def test_topic_helpers_resolve_fold_and_tombstone() -> None:
    resolved = f"{RESOLVED_TOPIC_PREFIX}deploy bug"
    assert is_resolved_topic(resolved) is True
    assert is_resolved_topic("deploy bug") is False
    assert topic_title(resolved) == "deploy bug"
    assert topic_title(RESOLVED_TOPIC_PREFIX) == RESOLVED_TOPIC_PREFIX
    assert topic_fold("Bug Fix") == topic_fold("bug fix")
    assert normalize_topic("", "general chat") == "general chat"
    assert normalize_topic("custom", "general chat") == "custom"
    assert merge_tombstone_key("old topic", 456) == "old topic [merged-456]"
    for empty_cand in (
        "",
        "general chat",
        "General Chat",
        f"{RESOLVED_TOPIC_PREFIX}general chat",
        f"{RESOLVED_TOPIC_PREFIX}GENERAL CHAT",
        RESOLVED_TOPIC_PREFIX,
    ):
        assert is_empty_topic(empty_cand, "general chat") is True
    for named_cand in ("deploy", "general chat 2", f"{RESOLVED_TOPIC_PREFIX}deploy"):
        assert is_empty_topic(named_cand, "general chat") is False
    assert is_empty_topic("no topic", "No Topic") is True
    assert is_empty_topic(f"{RESOLVED_TOPIC_PREFIX}NO TOPIC", "No Topic") is True
    assert is_empty_topic("general chat", "No Topic") is False
    assert is_empty_topic("general chat", "") is True


def test_quote_reply_near_extraction_and_direct_mention() -> None:
    quote = (
        "@_**AgentKitChat Bot|5** [said](https://chat.example.com/#narrow/channel/"
        "10-dev/topic/bug/near/201):\n```quote\nhi\n```\nthanks!"
    )
    assert extract_near_message_ids(quote) == (201,)
    assert extract_near_message_ids("/near/10 and /near/20 and /near/10") == (10, 20)
    assert extract_near_message_ids("nothing here") == ()

    # Direct mention vs wildcard mention.
    assert is_direct_bot_mention(
        ["mentioned"], "@**AgentKitChat Bot|5** hi", 5, "AgentKitChat Bot"
    )
    assert not is_direct_bot_mention(
        ["wildcard_mentioned"], "@**all** hi", 5, "AgentKitChat Bot"
    )
    assert not is_direct_bot_mention(
        ["mentioned", "wildcard_mentioned"], "@**all** hi", 5, "AgentKitChat Bot"
    )
    assert is_direct_bot_mention(
        ["mentioned", "wildcard_mentioned"],
        "@**all** @**AgentKitChat Bot|5** please check",
        5,
        "AgentKitChat Bot",
    )
    assert is_direct_bot_mention(
        ["mentioned", "wildcard_mentioned"],
        "@**all** @**AgentKitChat Bot** please check",
        5,
        "AgentKitChat Bot",
    )


def test_neutralize_outbound_mentions_preserves_users_and_code() -> None:
    text = (
        "Hi @**Alice|42** and @**all** @**CHANNEL** @**topic** @**stream** "
        "@**everyone** and @*backend-team* @*ops|7*!\n"
        "Inline `@**all** @*ops*` stays intact.\n"
        "```python\n"
        "# @**all** @*ops*\n"
        "```\n"
        "Already silent @_**all** and @_*ops* stay silent."
    )
    out = neutralize_outbound_mentions(text)
    assert "@**Alice|42**" in out
    assert "@_**all**" in out
    assert "@_**CHANNEL**" in out
    assert "@_**topic**" in out
    assert "@_**stream**" in out
    assert "@_**everyone**" in out
    assert "@_*backend-team*" in out
    assert "@_*ops|7*" in out
    assert "Inline `@**all** @*ops*` stays intact." in out
    assert "# @**all** @*ops*" in out
    # Unclosed backtick cannot bypass neutralization.
    assert neutralize_outbound_mentions("oops ` @**all** @*ops*") == (
        "oops ` @_**all** @_*ops*"
    )


def test_split_message_plan_edit_and_ids() -> None:
    assert split_message("a\nb\nc\n", limit=3) == ["a\n", "b\n", "c\n"]
    assert split_message("a\nb\nc", limit=3) == ["a\n", "b\nc"]
    assert split_message("abcdef", limit=2) == ["ab", "cd", "ef"]
    assert parse_message_ids("10,20,30") == [10, 20, 30]
    for bad in ("", "0", "-1", "abc", "10,,20"):
        with pytest.raises(ValueError):
            parse_message_ids(bad)
    with pytest.raises(ValueError, match="blank"):
        require_text("   \n")

    plan = plan_edit([10, 20, 30], ["new1", "new2"])
    assert plan.edits == ((10, "new1"), (20, "new2"))
    assert plan.drops == (30,)
    assert plan.kept_ids == (10, 20)
    with pytest.raises(ValueError, match="exceeding"):
        plan_edit([10], ["a", "b"])


def test_zuliprc_and_settings_validation(tmp_path: Path) -> None:
    rc = tmp_path / ".zuliprc"
    rc.write_text(
        "[api]\nemail=bot@example.com\nkey=super-secret-value\nsite=https://z.example.com/\n",
        encoding="utf-8",
    )
    creds = load_zuliprc(rc)
    assert creds.site == "https://z.example.com"
    assert creds.email == "bot@example.com"
    assert creds.api_key == "super-secret-value"
    assert "super-secret-value" not in repr(creds)

    bad_rc = tmp_path / "bad.zuliprc"
    bad_rc.write_text("[other]\nx=1\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\[api\]"):
        load_zuliprc(bad_rc)

    missing_key = tmp_path / "missing.zuliprc"
    missing_key.write_text(
        "[api]\nemail=a@b\nsite=https://z.example\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="missing key"):
        load_zuliprc(missing_key)

    cfgs = parse_stream_configs(
        [
            10,
            {"id": 15, "respond": "mention"},
            {"id": 20, "all_topics": True},
        ]
    )
    assert cfgs == (
        StreamConfig(10, "all", False),
        StreamConfig(15, "mention", False),
        StreamConfig(20, "all", True),
    )
    with pytest.raises(ValueError, match="requires respond='all'"):
        StreamConfig(10, "mention", True)
    with pytest.raises(ValueError, match="duplicate stream_id"):
        parse_stream_configs([10, {"id": 10}])

    s = ZulipSettings.from_kwargs(credentials=creds, streams=[10, 20])
    assert s.listen_public_streams is False
    assert s.listen_private_streams is False
    assert s.blocked_stream_ids == frozenset()
    assert stream_project(s.project, 10) == "zulip-10"
    assert parse_stream_project(s.project, s.stream_ids, "zulip-20") == 20
    with pytest.raises(ValueError, match="allowed stream"):
        parse_stream_project(s.project, s.stream_ids, "zulip-99")

    # Default switches allow empty `streams`, and policy resolves defaults/overrides/blocks.
    pub = ZulipSettings.from_kwargs(
        credentials=creds,
        listen_public_streams=True,
        streams=[{"id": 10, "respond": "mention"}, 30],
        blocked_stream_ids=[20],
    )
    assert resolve_stream_policy(pub, 10, subscribed=True, invite_only=False) == (
        StreamConfig(10, "mention", False)
    )
    assert resolve_stream_policy(pub, 15, subscribed=True, invite_only=False) == (
        StreamConfig(15, "all", False)
    )
    assert resolve_stream_policy(pub, 15, subscribed=False, invite_only=False) is None
    assert resolve_stream_policy(pub, 20, subscribed=True, invite_only=False) is None
    assert resolve_stream_policy(pub, 30, subscribed=True, invite_only=True) == (
        StreamConfig(30, "all", False)
    )
    assert resolve_stream_policy(pub, 40, subscribed=True, invite_only=True) is None
    assert resolve_stream_policy(pub, 15, subscribed=True, invite_only=None) is None

    priv = ZulipSettings.from_kwargs(
        credentials=creds, listen_private_streams=True, blocked_stream_ids=[40]
    )
    assert resolve_stream_policy(priv, 41, subscribed=True, invite_only=True) == (
        StreamConfig(41, "all", False)
    )
    assert resolve_stream_policy(priv, 40, subscribed=True, invite_only=True) is None
    assert resolve_stream_policy(priv, 15, subscribed=True, invite_only=False) is None

    invalid_cases: list[dict[str, Any]] = [
        {"adopt_history": -1},
        {"adopt_history": 201},
        {"adopt_history": True},
        {"allow_guests": "yes"},
        {"send_timeout": 0},
        {"operator_user_id": 0},
        {"operator_user_id": True},
        {"local_echo_timeout": -1},
        {"streams": []},
        {"listen_public_streams": "yes"},
        {"listen_private_streams": 1},
        {"blocked_stream_ids": [10]},
        {"blocked_stream_ids": [0]},
        {"blocked_stream_ids": {10: "x"}},
    ]
    for overrides in invalid_cases:
        kw: dict[str, Any] = {"credentials": creds, "streams": [10], **overrides}
        with pytest.raises((TypeError, ValueError)):
            ZulipSettings.from_kwargs(**kw)


def test_phase2_wire_helpers_permalink_reply_uploads_and_topics() -> None:
    assert (
        encode_hash_component("Zulip updates (v2.0)")
        == "Zulip.20updates.20.28v2.2E0.29"
    )
    link = message_permalink("https://z.example.com/", 10, "dev team", "bug fix", 42)
    assert link == (
        "https://z.example.com/#narrow/channel/10-dev.20team/topic/bug.20fix/near/42"
    )
    prefix = format_reply_prefix(link, sender_id=11, sender_name="Alice] Smith")
    assert prefix == f"@_**Alice Smith|11** [\u21aa]({link})"
    assert extract_reply_prefix(f"{prefix}\nhello") == prefix
    assert extract_reply_prefix("plain line") is None
    bare_prefix = format_reply_prefix(link)
    assert bare_prefix == f"[\u21aa]({link})"
    assert extract_reply_prefix(f"{bare_prefix}\nhi") == bare_prefix

    assert parse_speaker_header("[@**Alice|11**] hi") == (11, "Alice")
    assert parse_speaker_header("[@**CI Bot|9** (bot)] ok") == (9, "CI Bot")
    assert parse_speaker_header("no header") is None

    assert format_user_mention(99, "Ops Lead") == "@**Ops Lead|99**"
    assert has_user_mention("ping @**Ops Lead|99** now", 99, "Ops Lead")
    assert not has_user_mention("silent @_**Ops Lead|99**", 99, "Ops Lead")

    ul = format_upload_link("report [v1].txt", "/user_uploads/1/a/report.txt")
    assert ul == "[report \\[v1\\].txt](/user_uploads/1/a/report.txt)"
    body = f"See file:\n{ul}\n[b.png](/user_uploads/1/b/b.png)"
    assert extract_upload_links(body) == (ul, "[b.png](/user_uploads/1/b/b.png)")
    assert extract_upload_links("no files here") == ()

    assert (
        absolutize_upload_urls(
            "Check [a.txt](/user_uploads/1/a.txt)", "https://z.example.com/"
        )
        == "Check [a.txt](https://z.example.com/user_uploads/1/a.txt)"
    )
    assert (
        format_inbound(
            "Alice",
            1,
            "see [a.txt](/user_uploads/1/a.txt)",
            site="https://z.example.com",
        )
        == "[@**Alice|1**] see [a.txt](https://z.example.com/user_uploads/1/a.txt)"
    )

    assert pick_topic_name("  New   Task ", set(), max_length=60) == "New Task"
    assert pick_topic_name("Bug", {"bug"}, max_length=60) == "Bug (2)"
    assert pick_topic_name("Bug", {"bug", "bug (2)"}, max_length=60) == "Bug (3)"
    long_pick = pick_topic_name("abcdefghijklmno", {"abcdefghij"}, max_length=10)
    assert long_pick == "abcdef (2)"
    assert len(long_pick) <= 10


def test_zulip_system_prompt_phase2_capabilities(tmp_path: Path) -> None:
    prompt = zulip_system_prompt(tmp_path / "bridge.sock")
    assert "--reply-to" in prompt
    assert "--file" in prompt
    assert "open-thread" in prompt
    assert "[@**Full Name|123**]" in prompt
    assert "@_**Full Name|123**" in prompt
    assert "stay silent" in prompt
    assert "update-thread --follow off" in prompt
    assert "update-thread --follow on" in prompt
    assert "unsubscribe" in prompt
    assert "--status done" in prompt
    assert "(read-only)" in prompt
    assert "list --channel <id>" in prompt
