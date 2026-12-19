mod common;

use agentkit_hooks_runner::adapters::InboxEvent;
use agentkit_hooks_runner::inbox::{
    drain_inbox, post_inbox, sync_inbox, InboxCallTarget, InboxFacts, InboxTargetInput,
    PostInboxOptions, EXTERNAL_WRITER_MAX_MS, MAX_INBOX_RETRIES,
};
use agentkit_hooks_runner::runner::answer_inbox_needs_launch_detection;
use agentkit_hooks_runner::shapes::{epoch_ms, iso_time, runner_paths, Agent, JsonObject};
use agentkit_hooks_runner::transcript::InboxSlot;
use common::{
    age_flight, append_jsonl, claim_for, default_facts, session_dir, strip_batch, temp_dir, SESSION,
};
use serde_json::{json, Value};
use std::fs;
use std::os::unix::fs::{symlink, MetadataExt};
use std::path::Path;

#[test]
fn sync_inbox_no_transcript_hardlink_stop_guard_transcript_retries_and_fault_injection() {
    let root = temp_dir("agentkit-inbox-sync");
    let home = root.join("home");
    let home_str = home.to_str().unwrap();
    let target = InboxTargetInput::RawOrOpaque(SESSION.to_string());
    let call_target = InboxCallTarget::Standard(target.clone());
    let sdir = session_dir(&home, SESSION);

    // 1. Without transcript: keep until settle(true), rollback on settle(false), hardlink large message.
    let p_small = post_inbox(
        &target,
        "small",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let p_large = post_inbox(
        &target,
        &"L".repeat(600),
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let mut del = sync_inbox(
        &call_target,
        &default_facts(),
        Some(claim_for(InboxSlot::PostTool, 450)),
        Some(home_str),
        || true,
        |_| {},
    )
    .unwrap()
    .unwrap();
    let parts: Vec<&str> = strip_batch(&del.text).split('|').collect();
    assert_eq!(parts[0], "small");
    assert!(parts[1].starts_with("file "));
    let file_path = parts[1].split(' ').nth(1).unwrap().to_string();
    assert_eq!(fs::read_to_string(&file_path).unwrap(), "L".repeat(600));
    assert_eq!(
        fs::metadata(&p_large).unwrap().ino(),
        fs::metadata(&file_path).unwrap().ino()
    );
    assert!(Path::new(&p_small).exists());
    assert!(Path::new(&p_large).exists());

    // Rollback removes delivered hardlink and keeps both .msg files.
    del.settle(false).unwrap();
    assert!(!Path::new(&file_path).exists());
    assert!(Path::new(&p_small).exists());
    assert!(Path::new(&p_large).exists());

    // Re-sync and confirm: removes .msg files and leaves delivered-*.txt behind.
    let mut del2 = sync_inbox(
        &call_target,
        &default_facts(),
        Some(claim_for(InboxSlot::PostTool, 450)),
        Some(home_str),
        || true,
        |_| {},
    )
    .unwrap()
    .unwrap();
    let file_path2 = strip_batch(&del2.text)
        .split('|')
        .nth(1)
        .unwrap()
        .split(' ')
        .nth(1)
        .unwrap()
        .to_string();
    del2.settle(true).unwrap();
    assert!(!Path::new(&p_small).exists());
    assert!(!Path::new(&p_large).exists());
    assert!(Path::new(&file_path2).exists());
    let _ = fs::remove_file(&file_path2);
    let _ = fs::remove_dir(&sdir);

    // 2. Broken/symlink/FIFO flight.json and ledger.json never hang and recover cleanly.
    post_inbox(
        &target,
        "after-special",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let secret = root.join("secret.json");
    fs::write(&secret, r#"{"batchId":"secret"}"#).unwrap();
    symlink(&secret, sdir.join("flight.json")).unwrap();
    symlink(&secret, sdir.join("ledger.json")).unwrap();
    let mut d_sym = sync_inbox(
        &call_target,
        &default_facts(),
        Some(claim_for(InboxSlot::PostTool, 1000)),
        Some(home_str),
        || true,
        |_| {},
    )
    .unwrap()
    .unwrap();
    assert_eq!(strip_batch(&d_sym.text), "after-special");
    d_sym.settle(true).unwrap();
    assert!(!sdir.exists());

    // 3. Stop overdue, turn-scoped stopGuard, transcript confirmation, and MAX_INBOX_RETRIES=3 cap.
    let tr_path = root.join("session.jsonl");
    append_jsonl(
        &tr_path,
        &json!({"type": "user", "message": {"role": "user", "content": "hi"}}),
    );
    let turn1 = InboxFacts {
        agent: Agent::Claude,
        session_start: false,
        starts_turn: false,
        turn_key: Some("turn-1".to_string()),
        transcript_path: Some(tr_path.to_str().unwrap().to_string()),
    };
    let turn2 = InboxFacts {
        turn_key: Some("turn-2".to_string()),
        ..turn1.clone()
    };

    post_inbox(
        &target,
        "not-due",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    assert!(sync_inbox(
        &call_target,
        &turn1,
        Some(claim_for(InboxSlot::Stop, 10_000)),
        Some(home_str),
        || true,
        |_| {},
    )
    .unwrap()
    .is_none());

    post_inbox(
        &target,
        "due-now",
        Some(home_str),
        &PostInboxOptions {
            deadline_after_ms: Some(0.0),
            ..Default::default()
        },
    )
    .unwrap();
    let mut stop1 = sync_inbox(
        &call_target,
        &turn1,
        Some(claim_for(InboxSlot::Stop, 10_000)),
        Some(home_str),
        || true,
        |_| {},
    )
    .unwrap()
    .unwrap();
    assert_eq!(strip_batch(&stop1.text), "not-due|due-now");
    stop1.settle(true).unwrap();

    // Agent advanced without Stop receipt -> Stop suppressed in turn-1!
    append_jsonl(
        &tr_path,
        &json!({"type": "api-request", "timestamp": iso_time(epoch_ms() + 50)}),
    );
    assert!(sync_inbox(
        &call_target,
        &turn1,
        Some(claim_for(InboxSlot::Stop, 10_000)),
        Some(home_str),
        || true,
        |_| {},
    )
    .unwrap()
    .is_none());
    let ledger: Value =
        serde_json::from_str(&fs::read_to_string(sdir.join("ledger.json")).unwrap()).unwrap();
    assert_eq!(ledger["stopGuard"]["turnKey"], "turn-1");

    // Proven new turn resets stopGuard -> Stop delivers again and receipt confirms!
    let stop2 = sync_inbox(
        &call_target,
        &turn2,
        Some(claim_for(InboxSlot::Stop, 10_000)),
        Some(home_str),
        || true,
        |_| {},
    )
    .unwrap()
    .unwrap();
    assert_eq!(strip_batch(&stop2.text), "not-due|due-now");
    append_jsonl(
        &tr_path,
        &json!({
            "type": "attachment",
            "attachment": {
                "type": "hook_blocking_error",
                "hookEvent": "Stop",
                "blockingError": {"blockingError": stop2.text}
            }
        }),
    );
    assert!(
        sync_inbox(&call_target, &turn2, None, Some(home_str), || true, |_| {})
            .unwrap()
            .is_none()
    );
    assert!(!sdir.exists());

    // 4. Retry cap per message without dropping fresh sibling.
    let old_path = post_inbox(
        &target,
        "old-stuck",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    for _ in 0..MAX_INBOX_RETRIES {
        let mut d = sync_inbox(
            &call_target,
            &turn1,
            Some(claim_for(InboxSlot::PostTool, 10_000)),
            Some(home_str),
            || true,
            |_| {},
        )
        .unwrap()
        .unwrap();
        assert_eq!(strip_batch(&d.text), "old-stuck");
        d.settle(true).unwrap();
        append_jsonl(
            &tr_path,
            &json!({"type": "api-request", "timestamp": iso_time(epoch_ms() + 100)}),
        );
    }
    let fresh_path = post_inbox(
        &target,
        "fresh-sibling",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let mut d_fresh = sync_inbox(
        &call_target,
        &turn1,
        Some(claim_for(InboxSlot::PostTool, 10_000)),
        Some(home_str),
        || true,
        |_| {},
    )
    .unwrap()
    .unwrap();
    assert_eq!(strip_batch(&d_fresh.text), "fresh-sibling");
    d_fresh.settle(true).unwrap();
    assert!(Path::new(&old_path).exists());
    assert!(Path::new(&fresh_path).exists());
    append_jsonl(
        &tr_path,
        &json!({"type": "attachment", "attachment": {"type": "hook_additional_context", "hookEvent": "PostToolUse", "content": [d_fresh.text]}}),
    );
    assert!(sync_inbox(
        &call_target,
        &turn1,
        Some(claim_for(InboxSlot::PostTool, 10_000)),
        Some(home_str),
        || true,
        |_| {}
    )
    .unwrap()
    .is_none());
    assert!(!Path::new(&fresh_path).exists());
    assert!(Path::new(&old_path).exists());
    assert_eq!(
        drain_inbox(&target, Some(home_str)).unwrap(),
        vec!["old-stuck"]
    );

    // 5. EXTERNAL_WRITER_MAX_MS recovery (including macOS pidStart = 0).
    post_inbox(
        &target,
        "stuck-mac",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let _held = sync_inbox(
        &call_target,
        &default_facts(),
        Some(claim_for(InboxSlot::PostTool, 10_000)),
        Some(home_str),
        || true,
        |_| {},
    )
    .unwrap()
    .unwrap();
    let fl_path = sdir.join("flight.json");
    let mut fl: Value = serde_json::from_str(&fs::read_to_string(&fl_path).unwrap()).unwrap();
    fl["pidStart"] = json!(0);
    fs::write(&fl_path, fl.to_string()).unwrap();
    age_flight(&sdir, EXTERNAL_WRITER_MAX_MS + 1000);
    let mut rec = sync_inbox(
        &call_target,
        &default_facts(),
        Some(claim_for(InboxSlot::PostTool, 10_000)),
        Some(home_str),
        || true,
        |_| {},
    )
    .unwrap()
    .unwrap();
    assert_eq!(strip_batch(&rec.text), "stuck-mac");
    rec.settle(true).unwrap();
    assert!(!sdir.exists());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn answer_inbox_skips_launch_detection_when_candidate_inboxes_are_empty() {
    let root = temp_dir("agentkit-empty-inbox-fastpath");
    let home = root.join("home");
    let home_str = home.to_str().unwrap();
    let t3_base = root.join("t3");
    fs::create_dir_all(&t3_base).unwrap();
    let t3_base_str = t3_base.to_str().unwrap();
    let paths = runner_paths(Some(home_str));
    let empty_raw = JsonObject::new();
    let record = JsonObject::new();

    let inbox_ev = InboxEvent {
        session_id: SESSION.to_string(),
        cwd: root.to_str().unwrap().to_string(),
        transcript_path: None,
        turn_key: None,
        session_start: false,
        starts_turn: false,
        slot: None,
    };

    // Seed inbox root with a message for an unrelated session only (so inbox/ exists, no t3-* dirs).
    post_inbox(
        &InboxTargetInput::RawOrOpaque("other-session".to_string()),
        "unrelated",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();

    // 1. Codex with T3CODE_BASE_DIR set skips launch detection when no t3-* folder exists and raw inbox is empty.
    assert!(!answer_inbox_needs_launch_detection(
        Agent::Codex,
        &inbox_ev,
        &empty_raw,
        Some(InboxSlot::PostTool),
        Some(t3_base_str),
        None,
        false,
        &paths,
        &record,
    ));

    // Seed a T3 inbox for ANOTHER thread (`th-other`) so t3-* folders exist under inbox/.
    post_inbox(
        &InboxTargetInput::T3 {
            thread_id: "th-other".to_string(),
            base_dir: Some(t3_base_str.to_string()),
        },
        "other thread message",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();

    // 2. Claude and Agy skip launch detection even when OTHER threads have unread t3-* messages.
    for agent in [Agent::Claude, Agent::Agy] {
        assert!(!answer_inbox_needs_launch_detection(
            agent,
            &inbox_ev,
            &empty_raw,
            Some(InboxSlot::PostTool),
            Some(t3_base_str),
            Some("th-self"),
            false,
            &paths,
            &record,
        ));
        // Also skips when T3CODE_THREAD_ID is unset.
        assert!(!answer_inbox_needs_launch_detection(
            agent,
            &inbox_ev,
            &empty_raw,
            Some(InboxSlot::PostTool),
            Some(t3_base_str),
            None,
            false,
            &paths,
            &record,
        ));
    }

    // 3. Codex with AGENTKIT_AUTOMATED=1 skips launch detection even when t3-* folders exist.
    assert!(!answer_inbox_needs_launch_detection(
        Agent::Codex,
        &inbox_ev,
        &empty_raw,
        Some(InboxSlot::PostTool),
        Some(t3_base_str),
        None,
        true,
        &paths,
        &record,
    ));

    // 4. Codex non-automated proceeds when a t3-* folder exists.
    assert!(answer_inbox_needs_launch_detection(
        Agent::Codex,
        &inbox_ev,
        &empty_raw,
        Some(InboxSlot::PostTool),
        Some(t3_base_str),
        None,
        false,
        &paths,
        &record,
    ));

    // 5. Posting a future-deadline message to th-self triggers PostTool, NOT Stop (not overdue),
    // and never triggers for a native subagent.
    post_inbox(
        &InboxTargetInput::T3 {
            thread_id: "th-self".to_string(),
            base_dir: Some(t3_base_str.to_string()),
        },
        "for self",
        Some(home_str),
        &PostInboxOptions {
            deadline_after_ms: Some(3_600_000.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(answer_inbox_needs_launch_detection(
        Agent::Claude,
        &inbox_ev,
        &empty_raw,
        Some(InboxSlot::PostTool),
        Some(t3_base_str),
        Some("th-self"),
        false,
        &paths,
        &record,
    ));
    assert!(!answer_inbox_needs_launch_detection(
        Agent::Claude,
        &inbox_ev,
        &empty_raw,
        Some(InboxSlot::Stop),
        Some(t3_base_str),
        Some("th-self"),
        false,
        &paths,
        &record,
    ));
    let mut sub_raw = JsonObject::new();
    sub_raw.insert("agent_id".to_string(), Value::String("sub-1".to_string()));
    assert!(!answer_inbox_needs_launch_detection(
        Agent::Claude,
        &inbox_ev,
        &sub_raw,
        Some(InboxSlot::PostTool),
        Some(t3_base_str),
        Some("th-self"),
        false,
        &paths,
        &record,
    ));

    let _ = fs::remove_dir_all(&root);
}
