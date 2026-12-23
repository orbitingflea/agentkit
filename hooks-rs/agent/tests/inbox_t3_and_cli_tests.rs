mod common;

use agentkit_hook_common::t3::t3_folder_name;
use agentkit_hooks_runner::inbox::{
    decode_t3_inbox_target, drain_inbox, inbox_wake_at, post_inbox, stamp, InboxTargetInput,
    PostInboxOptions, MAX_IDEMPOTENCY_KEY_BYTES, MAX_INBOX_TEXT_BYTES,
};
use agentkit_hooks_runner::runner::run_hooks;
use agentkit_hooks_runner::shapes::{encode_t3_inbox_target, epoch_ms, Agent};
use common::{inbox_root, session_dir, temp_dir, SESSION};
use rusqlite::Connection;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::Path;
use std::process::Command;

#[test]
fn t3_dedup_sql_rollback_cli_flags_raw_framed_and_runner_inbox_wiring() {
    let root = temp_dir("agentkit-inbox-t3-cli");
    let home = root.join("home");
    let home_str = home.to_str().unwrap();
    let real_base = temp_dir("agentkit-t3-real");
    let real_str = real_base.to_str().unwrap();
    let link_base = root.join("t3-link");
    symlink(&real_base, &link_base).unwrap();

    let token = encode_t3_inbox_target(link_base.to_str().unwrap(), "th-1").unwrap();
    let decoded = decode_t3_inbox_target(&token).unwrap();
    assert_eq!(decoded.base_dir, real_str);
    assert_eq!(decoded.thread_id, "th-1");
    assert_eq!(decoded.folder_name, t3_folder_name(real_str, "th-1"));

    // Keyed dedup across drain & post-rename SQLite failure rollback.
    let long_key = "k".repeat(1024);
    let p1 = post_inbox(
        &InboxTargetInput::Opaque(token.clone()),
        "once",
        Some(home_str),
        &PostInboxOptions {
            idempotency_key: Some(long_key.clone()),
            wake_after_seconds: Some(60.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(inbox_wake_at(&p1).is_some());
    let p2 = post_inbox(
        &InboxTargetInput::T3 {
            thread_id: "th-1".to_string(),
            base_dir: Some(real_str.to_string()),
        },
        "dup",
        Some(home_str),
        &PostInboxOptions {
            idempotency_key: Some(long_key.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(p2, p1);
    assert_eq!(
        drain_inbox(&InboxTargetInput::Opaque(token.clone()), Some(home_str)).unwrap(),
        vec!["once"]
    );
    // Still deduped after drain & dir removal!
    let p3 = post_inbox(
        &InboxTargetInput::Opaque(token.clone()),
        "after-drain",
        Some(home_str),
        &PostInboxOptions {
            idempotency_key: Some(long_key.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(p3, p1);
    assert!(
        drain_inbox(&InboxTargetInput::Opaque(token.clone()), Some(home_str))
            .unwrap()
            .is_empty()
    );

    // Oversized key rejected.
    assert!(post_inbox(
        &InboxTargetInput::Opaque(token.clone()),
        "bad",
        Some(home_str),
        &PostInboxOptions {
            idempotency_key: Some("x".repeat(MAX_IDEMPOTENCY_KEY_BYTES + 1)),
            ..Default::default()
        }
    )
    .is_err());

    // Simulated SQLITE_FULL trigger during dedup_keys insert unlinks finalPath!
    let lock_file = home.join(".agentkit/state/inbox.lock");
    {
        let conn = Connection::open(&lock_file).unwrap();
        conn.execute_batch(
            "CREATE TRIGGER fail_dedup_insert BEFORE INSERT ON dedup_keys
             BEGIN SELECT RAISE(ABORT, 'simulated SQLITE_FULL'); END;",
        )
        .unwrap();
    }
    let err = post_inbox(
        &InboxTargetInput::Opaque(token.clone()),
        "must roll back",
        Some(home_str),
        &PostInboxOptions {
            idempotency_key: Some("k-full".to_string()),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(
        err.contains("simulated SQLITE_FULL"),
        "unexpected error: {err}"
    );
    {
        let conn = Connection::open(&lock_file).unwrap();
        conn.execute_batch("DROP TRIGGER IF EXISTS fail_dedup_insert")
            .unwrap();
    }
    assert!(
        drain_inbox(&InboxTargetInput::Opaque(token.clone()), Some(home_str))
            .unwrap()
            .is_empty()
    );

    // CLI inbox post + drain --raw-framed + pre-1970 ISO date + endless stdin refusal.
    let bin = env!("CARGO_BIN_EXE_agentkit-hooks-runner");
    let post_out = Command::new(bin)
        .args([
            "--home",
            home_str,
            "inbox",
            "post",
            "--deadline-at",
            "2030-03-17T17:46:40.250Z",
            "--json",
            SESSION,
            "hello é 😀",
        ])
        .output()
        .unwrap();
    assert_eq!(post_out.status.code(), Some(0));
    let pj: Value = serde_json::from_slice(&post_out.stdout).unwrap();
    assert_eq!(pj["deadlineAt"], "2030-03-17T17:46:40.250Z");

    let post_2 = Command::new(bin)
        .args([
            "--home",
            home_str,
            "inbox",
            "post",
            "--no-deadline",
            SESSION,
            "second",
        ])
        .output()
        .unwrap();
    assert_eq!(post_2.status.code(), Some(0));

    // Pre-1970 ISO date reports "the deadline is not a time" (NOT Usage).
    let pre1970 = Command::new(bin)
        .args([
            "--home",
            home_str,
            "inbox",
            "post",
            "--deadline-at",
            "1969-12-31T23:59:59Z",
            SESSION,
            "text",
        ])
        .output()
        .unwrap();
    assert_eq!(pre1970.status.code(), Some(1));
    assert_eq!(
        String::from_utf8_lossy(&pre1970.stdout),
        "error: the deadline is not a time\n"
    );

    // Bridge raw duplicate deadlines rejected with "the deadline is given twice".
    let dup_raw = Command::new(bin)
        .args([
            "--home",
            home_str,
            "inbox",
            "post",
            "--deadline-at-ms=5",
            "--deadline-after-ms=5",
            SESSION,
            "text",
        ])
        .output()
        .unwrap();
    assert_eq!(dup_raw.status.code(), Some(1));
    assert_eq!(
        String::from_utf8_lossy(&dup_raw.stdout),
        "error: the deadline is given twice\n"
    );

    // drain --raw-framed decodes exact u32le length + UTF-8 frames!
    let framed = Command::new(bin)
        .args([
            "--home",
            home_str,
            "inbox",
            "drain",
            "--raw-framed",
            SESSION,
        ])
        .output()
        .unwrap();
    assert_eq!(framed.status.code(), Some(0));
    let raw = framed.stdout;
    let mut off = 0usize;
    let mut decoded_msgs = Vec::new();
    while off < raw.len() {
        let len = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]) as usize;
        off += 4;
        decoded_msgs.push(String::from_utf8(raw[off..off + len].to_vec()).unwrap());
        off += len;
    }
    assert_eq!(decoded_msgs, vec!["hello é 😀", "second"]);

    // Endless stdin refused at 64 KiB cap without OOM.
    let endless = Command::new("/bin/sh")
        .args([
            "-c",
            r#"yes | "$1" --home "$2" inbox post "$3""#,
            "sh",
            bin,
            home_str,
            SESSION,
        ])
        .output()
        .unwrap();
    assert_eq!(endless.status.code(), Some(1));
    assert_eq!(
        String::from_utf8_lossy(&endless.stdout),
        format!("error: the message is over {MAX_INBOX_TEXT_BYTES} bytes\n")
    );

    // Runner inbox wiring: UserPromptSubmit delivers inbox after rule context, SessionStart sweeps old ended dir,
    // and I4 symlinked inbox/ logs error without dropping HookBlock!
    let run_home = root.join("run-home");
    let run_home_str = run_home.to_str().unwrap();
    let hooks_dir = run_home.join(".agentkit/hooks");
    fs::create_dir_all(&hooks_dir).unwrap();
    fs::write(
        hooks_dir.join("10-ctx.json"),
        json!({
            "events": ["PromptSubmit"],
            "command": ["sh", "-c", r#"printf '{"context":"rule-ctx"}'"#]
        })
        .to_string(),
    )
    .unwrap();
    post_inbox(
        &InboxTargetInput::RawOrOpaque("sess-run".to_string()),
        "inbox-msg",
        Some(run_home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let ans = run_hooks(
        Agent::Claude,
        "UserPromptSubmit",
        &json!({"session_id": "sess-run", "cwd": root.to_str().unwrap(), "prompt": "go"})
            .to_string(),
        Some(run_home_str),
    );
    let ans_val: Value = serde_json::from_str(&ans).unwrap();
    let ctx = ans_val["hookSpecificOutput"]["additionalContext"]
        .as_str()
        .unwrap();
    assert!(ctx.starts_with("rule-ctx\n\n[inbox:"), "got: {ctx}");
    assert!(ctx.ends_with("\ninbox-msg"), "got: {ctx}");

    // SessionStart sweeps expired ended session.
    let ended_dir = session_dir(&run_home, "ended-sess");
    fs::create_dir_all(&ended_dir).unwrap();
    fs::set_permissions(&ended_dir, fs::Permissions::from_mode(0o700)).unwrap();
    let old_ms = stamp(epoch_ms() - 25 * 60 * 60 * 1000);
    fs::write(
        ended_dir.join(format!(
            "delivered-{old_ms}-000000000000001-000001-aaaaaaaaaaaa.txt"
        )),
        "old",
    )
    .unwrap();
    let _ = run_hooks(
        Agent::Claude,
        "SessionStart",
        &json!({"session_id": "new-sess", "source": "startup", "cwd": root.to_str().unwrap()})
            .to_string(),
        Some(run_home_str),
    );
    assert!(!ended_dir.exists());

    // I4: Symlinked inbox/ never drops a HookBlock from a rule!
    let block_home = root.join("block-home");
    let block_home_str = block_home.to_str().unwrap();
    fs::create_dir_all(block_home.join(".agentkit/hooks")).unwrap();
    fs::create_dir_all(block_home.join(".agentkit/state")).unwrap();
    let fake_target = root.join("fake-inbox-target");
    fs::create_dir_all(&fake_target).unwrap();
    symlink(&fake_target, inbox_root(&block_home)).unwrap();
    fs::write(
        block_home.join(".agentkit/hooks/10-block.json"),
        json!({
            "events": ["PromptSubmit"],
            "command": ["sh", "-c", r#"printf '{"decision":"block","reason":"stay blocked"}'"#]
        })
        .to_string(),
    )
    .unwrap();
    let block_ans = run_hooks(
        Agent::Claude,
        "UserPromptSubmit",
        &json!({"session_id": "s-blk", "cwd": root.to_str().unwrap(), "prompt": "go"}).to_string(),
        Some(block_home_str),
    );
    let block_val: Value = serde_json::from_str(&block_ans).unwrap();
    assert_eq!(block_val["decision"], "block");
    assert_eq!(block_val["reason"], "stay blocked");

    // Concurrent multi-thread posts produce distinct monotonic stems with zero loss.
    let conc_home = root.join("conc-home");
    let conc_str = conc_home.to_str().unwrap().to_string();
    let paths: Vec<String> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..6)
            .map(|w| {
                let h = conc_str.clone();
                scope.spawn(move || {
                    let t = InboxTargetInput::RawOrOpaque("conc-sess".to_string());
                    (0..15)
                        .map(|i| {
                            post_inbox(
                                &t,
                                &format!("w{w}-{i}"),
                                Some(&h),
                                &PostInboxOptions {
                                    lock_wait_ms: Some(15_000.0),
                                    ..Default::default()
                                },
                            )
                            .unwrap()
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    assert_eq!(paths.len(), 90);
    let stems: HashSet<String> = paths
        .iter()
        .map(|p| Path::new(p).file_name().unwrap().to_str().unwrap()[..22].to_string())
        .collect();
    assert_eq!(stems.len(), 90);
    let drained = drain_inbox(
        &InboxTargetInput::RawOrOpaque("conc-sess".to_string()),
        Some(&conc_str),
    )
    .unwrap();
    assert_eq!(drained.len(), 90);

    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&real_base);
}
