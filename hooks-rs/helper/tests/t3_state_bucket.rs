mod common;

use std::fs::{self, OpenOptions};
use std::os::unix::io::AsRawFd;

use common::{hex_encode, make_temp_dir, run_hook};

fn b64url(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        }
    }
    out
}

fn make_t3_token(base_dir: &str, thread_id: &str) -> String {
    let token_json = serde_json::json!({"b": base_dir, "t": thread_id}).to_string();
    format!("agentkit:t3:v1:{}", b64url(token_json.as_bytes()))
}

#[test]
fn t3_rotating_provider_sessions_share_one_thread_state_bucket() {
    let tmp = make_temp_dir("agentkit-helper-t3-bucket");
    let xdg_cfg = tmp.join("cfg");
    let xdg_state = tmp.join("state");
    let real_t3 = tmp.join("t3-real");
    let link_t3 = tmp.join("t3-link");
    fs::create_dir_all(xdg_cfg.join("agentkit-helper")).unwrap();
    fs::create_dir_all(&xdg_state).unwrap();
    fs::create_dir_all(&real_t3).unwrap();
    std::os::unix::fs::symlink(&real_t3, &link_t3).unwrap();
    let canon_t3 = fs::canonicalize(&real_t3)
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let link_str = link_t3.display().to_string();

    fs::write(
        xdg_cfg.join("agentkit-helper/config.toml"),
        r#"
[helper.watch]
launches = ["t3-thread", "t3-delegate"]
when = [{ events = ["PostTool", "Stop"] }]
work_tokens = 30000
idle_s = 600
[plugin.demo]
helper = "watch"
"#,
    )
    .unwrap();

    let thread_id = format!("thread:project:{}", "a".repeat(160));
    let tok_link = make_t3_token(&link_str, &thread_id);
    let tok_real = make_t3_token(&canon_t3, &thread_id);
    let ev_thread_1 = serde_json::json!({
        "event": "Stop",
        "launch": "t3-thread",
        "session_id": "provider-sid-1",
        "t3_thread_id": thread_id,
        "inbox_target": tok_link,
    })
    .to_string();
    let ev_thread_2 = serde_json::json!({
        "event": "PostTool",
        "launch": "t3-thread",
        "session_id": "provider-sid-2",
        "t3_thread_id": thread_id,
        "inbox_target": tok_real,
    })
    .to_string();
    let ev_corrupt = serde_json::json!({
        "event": "Stop",
        "launch": "t3-thread",
        "session_id": "provider-sid-bad",
        "t3_thread_id": thread_id,
        "inbox_target": "agentkit:t3:v1:!!!corrupt!!!",
    })
    .to_string();
    let ev_no_token = serde_json::json!({
        "event": "Stop",
        "launch": "t3-thread",
        "session_id": "provider-sid-no-token",
        "t3_thread_id": thread_id,
    })
    .to_string();
    let ev_scheduled_fresh = serde_json::json!({
        "event": "Stop",
        "launch": "t3-thread",
        "session_id": "scheduled-fresh-sid",
        "t3_thread_id": thread_id,
        "scheduled_fresh": true,
    })
    .to_string();

    let env = [("PATH", "/nonexistent")];
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_thread_1, &env), 0);
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_thread_2, &env), 0);
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_corrupt, &env), 0);
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_no_token, &env), 0);
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_scheduled_fresh, &env), 0);

    let mut buckets: Vec<String> = fs::read_dir(xdg_state.join("agentkit-helper"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    buckets.sort();
    let expected_fresh_bucket = hex_encode("scheduled-fresh-sid");
    let expected_no_token_bucket = hex_encode("provider-sid-no-token");
    assert_eq!(buckets.len(), 3, "got buckets: {buckets:?}");
    let t3_bucket = buckets
        .iter()
        .find(|b| b.starts_with("t3-"))
        .expect("expected t3-<sha256> bucket");
    assert_eq!(t3_bucket.len(), 67);
    assert!(buckets.contains(&expected_fresh_bucket));
    assert!(buckets.contains(&expected_no_token_bucket));
    assert_eq!(
        fs::read_dir(
            xdg_state
                .join("agentkit-helper")
                .join(t3_bucket)
                .join("watch/queue")
        )
        .unwrap()
        .count(),
        2
    );
    assert_eq!(
        fs::read_dir(
            xdg_state
                .join("agentkit-helper")
                .join(&expected_fresh_bucket)
                .join("watch/queue")
        )
        .unwrap()
        .count(),
        1
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn t3_upgrade_migrates_legacy_root_atomically_and_resets_growth_across_rotation() {
    let tmp = make_temp_dir("agentkit-helper-t3-migrate");
    let xdg_cfg = tmp.join("cfg");
    let xdg_state = tmp.join("state");
    let t3_base = tmp.join("t3-base");
    fs::create_dir_all(xdg_cfg.join("agentkit-helper")).unwrap();
    fs::create_dir_all(&xdg_state).unwrap();
    fs::create_dir_all(&t3_base).unwrap();
    let canon_base = fs::canonicalize(&t3_base)
        .unwrap()
        .to_string_lossy()
        .into_owned();

    fs::write(
        xdg_cfg.join("agentkit-helper/config.toml"),
        r#"
[helper.watch]
launches = ["t3-thread"]
when = [{ events = ["PostTool"], growth_bytes = 500, every_s = 0 }]
work_tokens = 30000
idle_s = 600
[plugin.demo]
helper = "watch"
"#,
    )
    .unwrap();

    let tx1 = tmp.join("tx1.jsonl");
    let tx2 = tmp.join("tx2.jsonl");
    fs::write(&tx1, vec![b'x'; 50_100]).unwrap();
    fs::write(&tx2, vec![b'y'; 600]).unwrap();

    let legacy_root = xdg_state
        .join("agentkit-helper")
        .join(hex_encode("sid-old"))
        .join("watch");
    fs::create_dir_all(legacy_root.join("queue")).unwrap();
    fs::write(
        legacy_root.join("state.json"),
        r#"{"mark":{"ran_at":100.0,"size_bytes":50000,"size_session":"sid-old"}}"#,
    )
    .unwrap();
    fs::write(legacy_root.join("queue/0.json"), r#"{"event":"Stop"}"#).unwrap();

    let tok = make_t3_token(&canon_base, "thr-upgrade");
    let ev_old = serde_json::json!({
        "event": "PostTool",
        "launch": "t3-thread",
        "session_id": "sid-old",
        "t3_thread_id": "thr-upgrade",
        "inbox_target": tok,
        "transcript_path": tx1.display().to_string(),
    })
    .to_string();
    let env = [("PATH", "/nonexistent")];

    let lock_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(legacy_root.join("lock"))
        .unwrap();
    assert_eq!(
        unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
        0
    );
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_old, &env), 0);
    assert!(legacy_root.exists());
    drop(lock_file);

    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_old, &env), 0);
    assert!(!legacy_root.exists());

    let t3_bucket = fs::read_dir(xdg_state.join("agentkit-helper"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .find(|name| name.starts_with("t3-"))
        .expect("migrated t3 bucket");
    let migrated_root = xdg_state
        .join("agentkit-helper")
        .join(&t3_bucket)
        .join("watch");
    assert!(migrated_root.join("state.json").exists());
    assert_eq!(
        fs::read_dir(migrated_root.join("queue")).unwrap().count(),
        1
    );

    let ev_rotated = serde_json::json!({
        "event": "PostTool",
        "launch": "t3-thread",
        "session_id": "sid-new",
        "t3_thread_id": "thr-upgrade",
        "inbox_target": tok,
        "transcript_path": tx2.display().to_string(),
    })
    .to_string();
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_rotated, &env), 0);
    assert_eq!(
        fs::read_dir(migrated_root.join("queue")).unwrap().count(),
        2
    );

    let _ = fs::remove_dir_all(&tmp);
}
