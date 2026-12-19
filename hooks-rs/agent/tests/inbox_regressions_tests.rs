mod common;

use agentkit_hooks_runner::inbox::{
    post_inbox, sync_inbox, InboxCallTarget, InboxTargetInput, PostInboxOptions,
    MAX_INBOX_TEXT_BYTES,
};
use agentkit_hooks_runner::shapes::parse_iso_date_ms;
use agentkit_hooks_runner::transcript::InboxSlot;
use common::{claim_for, default_facts, session_dir, temp_dir, SESSION};
use rusqlite::Connection;
use serde_json::Value;
use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Stdio};

#[test]
fn pr2b_review_regressions_deadlines_bridge_flags_sqlite_surrogates_and_iso() {
    let root = temp_dir("agentkit-pr2b-reg");
    let home = root.join("home");
    fs::create_dir_all(&home).unwrap();
    let home_str = home.to_str().unwrap();
    let bin = env!("CARGO_BIN_EXE_agentkit-hooks-runner");

    // 1. Mixing CLI deadlines with raw bridge deadline flags is refused.
    for extra in [
        vec!["--deadline-seconds", "10", "--deadline-after-ms=5000"],
        vec![
            "--deadline-at",
            "2030-01-01T00:00:00Z",
            "--deadline-after-ms=5000",
        ],
        vec!["--deadline-seconds", "10", "--deadline-at-ms=1900000000000"],
        vec!["--no-deadline", "--no-deadline", "--deadline-after-ms=5000"],
    ] {
        let mut args = vec!["--home", home_str, "inbox", "post"];
        args.extend(extra);
        args.extend([SESSION, "hello"]);
        let out = Command::new(bin).args(&args).output().unwrap();
        assert_eq!(out.status.code(), Some(1));
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("Usage:"),
            "expected usage error for mixed flags {args:?}, got: {}",
            String::from_utf8_lossy(&out.stdout)
        );
    }

    // 2. Bridge `=` forms forward empty/whitespace targets and keys into domain validation / JSON refusal.
    let res_empty = Command::new(bin)
        .args([
            "--home",
            home_str,
            "resume",
            "--json",
            "--t3-thread=   ",
            &format!("--t3-base-dir={}", root.display()),
            "hello",
        ])
        .output()
        .unwrap();
    assert_eq!(res_empty.status.code(), Some(1));
    let res_json: Value = serde_json::from_slice(&res_empty.stdout).unwrap();
    assert_eq!(res_json["status"], "refused");
    assert_eq!(res_json["reason"], "the T3 thread id is empty");

    let key_empty = Command::new(bin)
        .args([
            "--home",
            home_str,
            "inbox",
            "post",
            "--key=   ",
            SESSION,
            "hi",
        ])
        .output()
        .unwrap();
    assert_eq!(key_empty.status.code(), Some(1));
    assert_eq!(
        String::from_utf8_lossy(&key_empty.stdout),
        "error: the idempotency key is empty\n"
    );

    // 3. Stdin validation checks target and empty whitespace before byte cap.
    let mut bad_target_child = Command::new(bin)
        .args(["--home", home_str, "inbox", "post", "bad:target"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    bad_target_child
        .stdin
        .take()
        .unwrap()
        .write_all(&vec![b'a'; MAX_INBOX_TEXT_BYTES + 100])
        .unwrap();
    let bad_target_out = bad_target_child.wait_with_output().unwrap();
    assert_eq!(bad_target_out.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&bad_target_out.stdout).contains("invalid opaque inbox target"),
        "got: {}",
        String::from_utf8_lossy(&bad_target_out.stdout)
    );

    let mut ws_child = Command::new(bin)
        .args(["--home", home_str, "inbox", "post", SESSION])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    ws_child
        .stdin
        .take()
        .unwrap()
        .write_all(&vec![b' '; MAX_INBOX_TEXT_BYTES + 100])
        .unwrap();
    let ws_out = ws_child.wait_with_output().unwrap();
    assert_eq!(ws_out.status.code(), Some(1));
    assert_eq!(
        String::from_utf8_lossy(&ws_out.stdout),
        "error: the message is empty\n"
    );

    // 4. Malformed dedup_keys table fails immediately without creating orphan inbox directory.
    let bad_sql_home = root.join("bad-sql-home");
    let bad_sql_state = bad_sql_home.join(".agentkit/state");
    fs::create_dir_all(&bad_sql_state).unwrap();
    fs::set_permissions(&bad_sql_state, fs::Permissions::from_mode(0o700)).unwrap();
    let bad_lock = bad_sql_state.join("inbox.lock");
    {
        let conn = Connection::open(&bad_lock).unwrap();
        conn.execute_batch("CREATE TABLE dedup_keys (key_hash TEXT PRIMARY KEY, path TEXT)")
            .unwrap();
    }
    fs::set_permissions(&bad_lock, fs::Permissions::from_mode(0o600)).unwrap();
    let sql_err = post_inbox(
        &InboxTargetInput::RawOrOpaque("sess-sql".to_string()),
        "hi",
        Some(bad_sql_home.to_str().unwrap()),
        &PostInboxOptions {
            idempotency_key: Some("k1".to_string()),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(
        sql_err.contains("expires_at_ms"),
        "expected SQLite schema error, got: {sql_err}"
    );
    assert!(!bad_sql_state.join("inbox").exists());

    // 5. TS-written flight.json containing an escaped lone surrogate is parsed cleanly instead of dropped.
    let surr_home = root.join("surr-home");
    let surr_home_str = surr_home.to_str().unwrap();
    let msg_path = post_inbox(
        &InboxTargetInput::RawOrOpaque("sess-surr".to_string()),
        "hello",
        Some(surr_home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let msg_name = Path::new(&msg_path)
        .file_name()
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    let sdir = session_dir(&surr_home, "sess-surr");
    let tr_path = root.join("surr-transcript.jsonl");
    fs::write(&tr_path, "").unwrap();
    let ts_flight = format!(
        r#"{{"batchId":"aaaaaaaaaaaa","agent":"claude","slot":"PostTool","claimedAtMs":1000,"pid":999999,"pidStart":0,"turnKey":null,"transcriptPath":"{}","transcriptOffset":0,"expectedText":"bad \ud800 surrogate","items":[{{"name":"{msg_name}","delivered":null}}]}}"#,
        tr_path.display()
    );
    fs::write(sdir.join("flight.json"), ts_flight).unwrap();
    let mut facts = default_facts();
    facts.transcript_path = Some(tr_path.to_str().unwrap().to_string());
    let res = sync_inbox(
        &InboxCallTarget::Standard(InboxTargetInput::RawOrOpaque("sess-surr".to_string())),
        &facts,
        Some(claim_for(InboxSlot::PostTool, 10_000)),
        Some(surr_home_str),
        || true,
        |_| {},
    )
    .unwrap();
    assert!(res.is_some());
    let ledger: Value =
        serde_json::from_str(&fs::read_to_string(sdir.join("ledger.json")).unwrap()).unwrap();
    assert_eq!(ledger["failures"][&msg_name], 1);

    // 6. ISO date parser rejects non-zero sub-ms at 24:00 and leading/trailing spaces.
    assert_eq!(parse_iso_date_ms("2026-01-01T24:00:00.0001Z"), None);
    assert!(parse_iso_date_ms("2026-01-01T24:00:00.0000Z").is_some());
    assert_eq!(parse_iso_date_ms(" 2027-01-01T00:00:00Z "), None);

    let _ = fs::remove_dir_all(&root);
}
