from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest
from fake_t3 import serve_t3

from agentkit.agent import FileSessionTarget, T3SessionTarget
from agentkit.agent._proc import ProcOutcome
from agentkit.agent._sub_scope import T3_TOKEN_PREFIX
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
    StoreLayout,
    WriteLintConfig,
    extract_session,
    handle_agentkit_hook_payload,
    init_v3_pool,
    lint_store,
    list_catalog,
    load_session_context,
    nudge_organizer,
    read_item,
    show_source,
)
from agentkit.memory._bookmarks import (
    bookmark_path,
    iter_bookmarks,
    load_bookmark,
    target_key,
)
from agentkit.memory._cli import main as cli_main
from agentkit.memory._delivery_state import open_delivery
from agentkit.memory._drain import _drain_transcript
from agentkit.memory._selector_runtime import (
    SelectorRunState,
    make_common_log,
    plan_batch,
    target_from_ctx,
)
from agentkit.memory._selector_snapshot import load_selector_snapshot


def _t3_token(base_dir: Path, thread_id: str) -> str:
    raw = json.dumps(
        {"b": str(base_dir), "t": thread_id}, separators=(",", ":")
    ).encode()
    enc = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"{T3_TOKEN_PREFIX}{enc}"


def _make_config(local_root: Path, state_dir: Path) -> HostConfig:
    seat = SeatProfile(name="fake", runner="fake", model="fake")
    return HostConfig(
        host=HostIdentity(id="test-host", tag="ab"),
        paths=HostPaths(
            layout=StoreLayout(synced=None, local=local_root),
            state_dir=state_dir,
        ),
        extractor=ExtractorConfig(
            profile=seat,
            delta_tokens_threshold=1,
            idle_fallback_seconds=1.0,
        ),
        write_lint=WriteLintConfig(enabled=False),
        compactor=CompactorConfig(enabled=False),
        custom_runners={},
    )


def test_t3_hook_watermark_hold_extract_and_source_show_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_root = tmp_path / "local-pool"
    state_dir = tmp_path / "state"
    t3_dir = tmp_path / "t3-base"
    t3_dir.mkdir()
    init_v3_pool(local_root, Pool.LOCAL)
    cfg = _make_config(local_root, state_dir)

    decoy = tmp_path / "native-decoy.jsonl"
    decoy.write_text('{"role":"user","content":"DECOY_NEVER_READ"}\n', encoding="utf-8")

    handle_agentkit_hook_payload(
        {
            "event": "Stop",
            "session_id": "sess-t3-voice",
            "launch": "t3-thread",
            "inbox_target": _t3_token(t3_dir, "thr-voice-42"),
            "transcript_path": str(decoy),
        },
        cfg.paths,
        spawn_on_stop=False,
    )

    bookmarks = iter_bookmarks(state_dir)
    assert len(bookmarks) == 1
    key, bm_file, bm = bookmarks[0]
    assert bm.target == T3SessionTarget(thread_id="thr-voice-42", base_dir=str(t3_dir))

    t3_state: dict[str, Any] = {
        "items": [
            {
                "position": 0,
                "itemId": "voice-msg-0",
                "kind": "user",
                "text": "[Voice transcribing...]",
                "ts": "2026-12-19T12:00:00Z",
                "status": "completed",
                "finalized": False,
            }
        ]
    }

    def fake_t3(cmd: list[str], **_kwargs: Any) -> ProcOutcome:
        if "--item-id" in cmd:
            wanted = cmd[cmd.index("--item-id") + 1]
            matched = [it for it in t3_state["items"] if it["itemId"] == wanted]
        elif "--after-position" in cmd:
            after_pos = int(cmd[cmd.index("--after-position") + 1])
            matched = [it for it in t3_state["items"] if it["position"] > after_pos]
        elif "--messages" in cmd and cmd[cmd.index("--messages") + 1] == "0":
            matched = []
        else:
            matched = list(t3_state["items"])
        return ProcOutcome(
            0,
            json.dumps(
                {"thread": {"threadId": "thr-voice-42"}, "items": matched}
            ).encode("utf-8"),
            b"",
            False,
            False,
        )

    serve_t3(monkeypatch, fake_t3)

    prompts: list[str] = []
    voice_quote = "Always deploy blue-green releases for voice service."

    def fake_runner(req: OrganizerRequest) -> OrganizerResult:
        prompts.append(req.prompt)
        draft = [
            {
                "pool": "local",
                "keywords": "voice, deploy, blue-green",
                "summary": "Deploy voice service using blue-green releases.",
                "body": "Always deploy blue-green releases for voice service.",
                "evidence": [
                    {
                        "line_start": 1,
                        "line_end": 1,
                        "quote": voice_quote,
                    }
                ],
            }
        ]
        return OrganizerResult(reply=json.dumps(draft))

    out1 = _drain_transcript(
        key, state_dir=state_dir, config=cfg, runner_override={"fake": fake_runner}
    )
    assert out1.status == "noop"
    assert prompts == []
    held_bm = load_bookmark(bm_file)
    assert held_bm is not None
    assert held_bm.stop_at is not None
    assert held_bm.quiet_stamp == ()

    t3_state["items"] = [
        {
            "position": 0,
            "itemId": "voice-msg-0",
            "kind": "user",
            "text": voice_quote,
            "ts": "2026-12-19T12:00:00Z",
            "status": "completed",
            "finalized": True,
        }
    ]
    out2 = _drain_transcript(
        key, state_dir=state_dir, config=cfg, runner_override={"fake": fake_runner}
    )
    assert out2.status == "applied"
    assert len(out2.created_ids) == 1
    assert "DECOY_NEVER_READ" not in prompts[0]

    item_id = out2.created_ids[0]
    item = read_item(
        None, local_root, item_id, state_dir=state_dir, log_telemetry=False
    )
    assert len(item.sources) == 1
    assert item.sources[0].startswith("t3:thr-voice-42#item:voice-msg-0#sha:")

    verified = show_source(
        None, local_root, item_id, t3_base_dir=t3_dir, state_dir=state_dir
    )
    assert len(verified) == 1 and verified[0].verified is True
    assert voice_quote in verified[0].excerpt
    assert lint_store(None, local_root, state_dir=state_dir).ok
    assert any(
        e.id == item_id
        for e in list_catalog(cfg.paths.layout, state_dir=state_dir).entries
    )

    done_bm = load_bookmark(bm_file)
    assert done_bm is not None and done_bm.is_quiet()


def test_t3_cli_nudge_extract_and_selector_thread_id_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_root = tmp_path / "local-pool"
    state_dir = tmp_path / "state"
    t3_dir = tmp_path / "t3-base"
    t3_dir.mkdir()
    init_v3_pool(local_root, Pool.LOCAL)
    cfg = _make_config(local_root, state_dir)

    host_toml = tmp_path / "host.toml"
    host_toml.write_text(
        f'[host]\nid = "h"\ntag = "ab"\n'
        f'[paths]\nlocal = "{local_root}"\nstate_dir = "{state_dir}"\n'
        '[profiles.ext]\nrunner = "claude"\nmodel = "m"\n'
        '[extractor]\nprofile = "ext"\n',
        encoding="utf-8",
    )

    serve_t3(
        monkeypatch,
        lambda _cmd, **_kw: ProcOutcome(
            0,
            json.dumps(
                {
                    "thread": {"threadId": "thr-cli"},
                    "items": [
                        {
                            "position": 0,
                            "itemId": "c0",
                            "kind": "user",
                            "text": "CLI T3 memory note.",
                            "ts": "2026-12-19T13:00:00Z",
                            "status": "completed",
                            "finalized": True,
                        }
                    ],
                }
            ).encode("utf-8"),
            b"",
            False,
            False,
        ),
    )

    rc = cli_main(
        [
            "nudge",
            "--host",
            str(host_toml),
            "--t3-thread",
            "thr-cli",
            "--t3-base-dir",
            str(t3_dir),
            "--reason",
            "manual",
            "--no-spawn",
        ]
    )
    assert rc == 0
    assert [bm.target for _, _, bm in iter_bookmarks(state_dir)] == [
        T3SessionTarget(thread_id="thr-cli", base_dir=str(t3_dir))
    ]

    out = extract_session(
        None,
        local_root,
        targets=[T3SessionTarget(thread_id="thr-cli", base_dir=str(t3_dir))],
        config=cfg,
        state_dir=state_dir,
        runner_override={"fake": lambda _req: OrganizerResult(reply="[]")},
    )
    assert out.status == "noop"

    t3_target = target_from_ctx(
        [
            {
                "launch": "t3-thread",
                "inbox_target": _t3_token(t3_dir, "thr-sel"),
            }
        ],
        None,
    )
    assert t3_target == T3SessionTarget(thread_id="thr-sel", base_dir=str(t3_dir))
    run_state = SelectorRunState(
        snapshot=load_selector_snapshot(cfg.paths.layout, state_dir=state_dir),
        cwd="",
        repo="",
        turn_context="",
    )
    delivery = plan_batch(
        run_state,
        host_paths=cfg.paths,
        session_id="s-sel",
        batch_token="a1b2c3d4",
        turn_digest="deadbeef",
        common_log=make_common_log("s-sel", {}, cwd="", repo="", wave=0),
        host_config=None,
    )
    open_delivery(state_dir, "s-sel", delivery, target=t3_target)
    assert load_session_context("s-sel", state_dir=state_dir).target == t3_target

    nudge_out = nudge_organizer(
        None,
        local_root,
        targets=[T3SessionTarget(thread_id="thr-cli", base_dir=str(t3_dir))],
        state_dir=state_dir,
        spawn=False,
    )
    assert nudge_out.status == "queued"


def test_legacy_v2_bookmark_ignored_and_standalone_reextracts_cleanly(
    tmp_path: Path,
) -> None:
    local_root = tmp_path / "local-pool"
    state_dir = tmp_path / "state"
    init_v3_pool(local_root, Pool.LOCAL)
    cfg = _make_config(local_root, state_dir)

    standalone = tmp_path / "standalone.jsonl"
    standalone.write_text(
        json.dumps({"role": "user", "content": "Use metric units for shipments."})
        + "\n",
        encoding="utf-8",
    )
    legacy_key = target_key(cfg.paths.layout, FileSessionTarget.from_input(standalone))
    bm_file = bookmark_path(state_dir, legacy_key)
    bm_file.write_text(
        json.dumps(
            {
                "v": 2,
                "path": str(standalone),
                "extracted_through_byte": 10,
                "prefix_sha256": "deadbeef",
                "local": str(local_root),
            }
        ),
        encoding="utf-8",
    )
    assert iter_bookmarks(state_dir) == []

    prompts: list[str] = []

    def _capture(req: OrganizerRequest) -> OrganizerResult:
        prompts.append(req.prompt)
        return OrganizerResult(reply="[]")

    handle_agentkit_hook_payload(
        {
            "event": "Stop",
            "session_id": "solo-sess",
            "launch": "interactive-cli",
            "transcript_path": str(standalone),
        },
        cfg.paths,
        spawn_on_stop=False,
    )
    solo_key = next(
        k for k, _, bm in iter_bookmarks(state_dir) if bm.session == "solo-sess"
    )
    _drain_transcript(
        solo_key, state_dir=state_dir, config=cfg, runner_override={"fake": _capture}
    )
    assert len(prompts) == 1 and "metric units" in prompts[0]

    with standalone.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps({"role": "assistant", "content": "Understood, metric units."})
            + "\n"
        )
    handle_agentkit_hook_payload(
        {
            "event": "Stop",
            "session_id": "solo-sess",
            "launch": "interactive-cli",
            "transcript_path": str(standalone),
        },
        cfg.paths,
        spawn_on_stop=False,
    )
    prompts.clear()
    _drain_transcript(
        solo_key, state_dir=state_dir, config=cfg, runner_override={"fake": _capture}
    )
    assert len(prompts) == 1 and "Understood, metric units." in prompts[0]


def test_t3_stream_errors_surface_and_selector_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_root = tmp_path / "local-pool"
    state_dir = tmp_path / "state"
    init_v3_pool(local_root, Pool.LOCAL)
    cfg = _make_config(local_root, state_dir)

    decoy = tmp_path / "decoy.jsonl"
    decoy.write_text('{"role":"user","content":"decoy"}\n', encoding="utf-8")
    fake_cursor = type("_Cur", (), {"path": str(decoy)})()
    assert target_from_ctx([{"launch": "t3-thread"}], fake_cursor) is None

    serve_t3(
        monkeypatch,
        lambda _cmd, **_kw: ProcOutcome(
            0,
            json.dumps(
                {
                    "thread": {"threadId": "thr-bad"},
                    "items": [
                        {
                            "position": 0,
                            "itemId": "m0",
                            "kind": "user",
                            "text": "Missing finalized flag",
                            "status": "completed",
                        }
                    ],
                }
            ).encode("utf-8"),
            b"",
            False,
            False,
        ),
    )
    out = extract_session(
        None,
        local_root,
        targets=[T3SessionTarget(thread_id="thr-bad")],
        config=cfg,
        state_dir=state_dir,
        runner_override={"fake": lambda _req: OrganizerResult(reply="[]")},
    )
    assert out.status == "runner_failed"
    assert out.error_kind == "stream_error"
    assert "finalized" in out.error_message


def test_cross_run_overlap_context_preserved_for_file_and_t3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_root = tmp_path / "local-pool"
    state_dir = tmp_path / "state"
    init_v3_pool(local_root, Pool.LOCAL)
    base_cfg = _make_config(local_root, state_dir)
    cfg = HostConfig(
        host=base_cfg.host,
        paths=base_cfg.paths,
        extractor=ExtractorConfig(
            profile=base_cfg.extractor.profile,
            delta_tokens_threshold=1,
            idle_fallback_seconds=1.0,
            chunk_overlap_tokens=512,
        ),
        write_lint=base_cfg.write_lint,
        compactor=base_cfg.compactor,
        custom_runners={},
    )

    tr = tmp_path / "events.jsonl"
    file_prompts: list[str] = []

    def _file_runner(req: OrganizerRequest) -> OrganizerResult:
        file_prompts.append(req.prompt)
        return OrganizerResult(reply="[]")

    for role, msg in (
        ("assistant", "ANCHOR Should I use blue for the lobby?"),
        ("user", "APPROVE Yes, use that color."),
    ):
        with tr.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"role": role, "content": msg}) + "\n")
        handle_agentkit_hook_payload(
            {
                "event": "Stop",
                "session_id": "sess-file-ov",
                "launch": "interactive-cli",
                "transcript_path": str(tr),
            },
            cfg.paths,
            spawn_on_stop=False,
        )
        key = target_key(cfg.paths.layout, FileSessionTarget.from_input(tr))
        out = _drain_transcript(
            key, state_dir=state_dir, config=cfg, runner_override={"fake": _file_runner}
        )
        assert out.status == "noop"

    assert len(file_prompts) == 2
    assert "ANCHOR Should I use blue for the lobby?" in file_prompts[1]
    assert "APPROVE Yes, use that color." in file_prompts[1]

    t3_items: list[dict[str, Any]] = []

    def _fake_t3(cmd: list[str], **_kw: Any) -> ProcOutcome:
        if "--after-position" in cmd:
            after = int(cmd[cmd.index("--after-position") + 1])
            out_items = [it for it in t3_items if it["position"] > after]
        else:
            out_items = list(t3_items)
        return ProcOutcome(
            0,
            json.dumps({"thread": {"threadId": "thr-ov"}, "items": out_items}).encode(
                "utf-8"
            ),
            b"",
            False,
            False,
        )

    serve_t3(monkeypatch, _fake_t3)
    t3_prompts: list[str] = []

    def _t3_runner(req: OrganizerRequest) -> OrganizerResult:
        t3_prompts.append(req.prompt)
        return OrganizerResult(reply="[]")

    t3_tgt = T3SessionTarget(thread_id="thr-ov")
    for pos, (kind, msg) in enumerate(
        (
            ("assistant", "T3_ANCHOR Use metric units everywhere?"),
            ("user", "T3_APPROVE Yes, confirmed."),
        )
    ):
        t3_items.append(
            {
                "position": pos,
                "itemId": f"m-{pos}",
                "kind": kind,
                "text": msg,
                "ts": "2026-12-20T04:00:00Z",
                "status": "completed",
                "finalized": True,
            }
        )
        out = extract_session(
            None,
            local_root,
            targets=[t3_tgt],
            config=cfg,
            state_dir=state_dir,
            runner_override={"fake": _t3_runner},
        )
        assert out.status == "noop"

    assert len(t3_prompts) == 2
    assert "T3_ANCHOR Use metric units everywhere?" in t3_prompts[1]
    assert "T3_APPROVE Yes, confirmed." in t3_prompts[1]


def test_archived_t3_voice_verifies_strictly_against_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentkit._source_hash import excerpt_digest
    from agentkit.agent import ResolvedSessionExcerpt
    from agentkit.memory._source import append_receipt, load_receipts, resolve_source

    excerpt = "User: Note:\n\nARCHIVED_VOICE_BODY"
    monkeypatch.setattr(
        "agentkit.memory._source.resolve_session_source_excerpt",
        lambda *_a, **_kw: ResolvedSessionExcerpt(
            found=True,
            excerpt=excerpt,
            resolved_path="archive:t3:thr-voice",
        ),
    )
    good_src = f"t3:thr-voice#item:t0#sha:{excerpt_digest(excerpt)}"
    good = resolve_source(good_src)
    assert good.verified is True
    assert good.excerpt == excerpt
    receipt_log = tmp_path / "receipts.jsonl"
    append_receipt(
        receipt_log,
        item_id="s-12345v10000",
        item_rev="a" * 64,
        allowed_sources=(good_src,),
        resolved=good,
    )
    assert len(load_receipts(receipt_log)) == 1

    bad = resolve_source("t3:thr-voice#item:t0#sha:000000000000")
    assert bad.verified is False
    assert bad.reason == "digest_mismatch"
