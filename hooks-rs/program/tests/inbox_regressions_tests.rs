mod common;

use agentkit_hooks_runner::inbox::{
    post_inbox, InboxTargetInput, PostInboxOptions, MAX_INBOX_TEXT_BYTES,
};
use agentkit_hooks_runner::shapes::parse_iso_date_ms;
use common::{entries, output_with_stdin, session_dir, temp_dir, SESSION};
use rusqlite::Connection;
use serde_json::Value;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

#[test]
fn deadlines_flag_forms_sqlite_schema_and_iso() {
    let root = temp_dir("agentkit-inbox-reg");
    let home = root.join("home");
    fs::create_dir_all(&home).unwrap();
    let home_str = home.to_str().unwrap();
    let bin = env!("CARGO_BIN_EXE_agentkit-hooks-runner");

    // 1. A second deadline flag is refused.
    for extra in [
        vec!["--deadline-seconds", "10", "--no-deadline"],
        vec![
            "--deadline-at",
            "2030-01-01T00:00:00Z",
            "--deadline-seconds",
            "10",
        ],
        vec!["--no-deadline", "--no-deadline"],
    ] {
        let mut args = vec!["--home", home_str, "inbox", "post"];
        args.extend(extra);
        args.extend([SESSION, "hello"]);
        let out = Command::new(bin).args(&args).output().unwrap();
        assert_eq!(out.status.code(), Some(1));
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("Usage:"),
            "expected usage error for repeated flags {args:?}, got: {}",
            String::from_utf8_lossy(&out.stdout)
        );
    }

    // 2. The `=` forms forward empty/whitespace targets and keys into domain validation / JSON refusal.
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
    let bad_target_out = output_with_stdin(
        Command::new(bin).args(["--home", home_str, "inbox", "post", "bad:target"]),
        &[b'a'; MAX_INBOX_TEXT_BYTES + 100],
    );
    assert_eq!(bad_target_out.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&bad_target_out.stdout).contains("invalid opaque inbox target"),
        "got: {}",
        String::from_utf8_lossy(&bad_target_out.stdout)
    );

    let ws_out = output_with_stdin(
        Command::new(bin).args(["--home", home_str, "inbox", "post", SESSION]),
        &[b' '; MAX_INBOX_TEXT_BYTES + 100],
    );
    assert_eq!(ws_out.status.code(), Some(1));
    assert_eq!(
        String::from_utf8_lossy(&ws_out.stdout),
        "error: the message is empty\n"
    );

    // 4. Malformed dedup_keys table fails immediately and stores no message.
    let bad_sql_home = root.join("bad-sql-home");
    let bad_sql_state = bad_sql_home.join(".agentkit/state");
    fs::create_dir_all(&bad_sql_state).unwrap();
    fs::set_permissions(&bad_sql_state, fs::Permissions::from_mode(0o700)).unwrap();
    let bad_keys = bad_sql_state.join("inbox-keys.sqlite");
    {
        let conn = Connection::open(&bad_keys).unwrap();
        conn.execute_batch("CREATE TABLE dedup_keys (key_hash TEXT PRIMARY KEY, path TEXT)")
            .unwrap();
    }
    fs::set_permissions(&bad_keys, fs::Permissions::from_mode(0o600)).unwrap();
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
    assert!(entries(&session_dir(&bad_sql_home, "sess-sql")).is_empty());

    // 5. ISO date parser rejects leading/trailing spaces.
    assert_eq!(parse_iso_date_ms(" 2027-01-01T00:00:00Z "), None);

    let _ = fs::remove_dir_all(&root);
}
