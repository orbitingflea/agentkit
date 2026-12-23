mod common;

use std::fs;

use common::{hex_encode, make_temp_dir, run_hook, wait_for_file, write_exec_script};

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
    let ev_thread_1 = serde_json::json!({
        "event": "Stop",
        "launch": "t3-thread",
        "session_id": "provider-sid-1",
        "t3_thread_id": thread_id,
    })
    .to_string();
    let ev_thread_2 = serde_json::json!({
        "event": "PostTool",
        "launch": "t3-thread",
        "session_id": "provider-sid-2",
        "t3_thread_id": thread_id,
    })
    .to_string();

    let token_json = serde_json::json!({"b": canon_t3, "t": thread_id}).to_string();
    let encoded_token = format!("agentkit:t3:v1:{}", b64url(token_json.as_bytes()));
    let ev_normal = serde_json::json!({
        "event": "Stop",
        "launch": "t3-thread",
        "session_id": "provider-sid-3",
        "t3_thread_id": thread_id,
        "inbox_target": encoded_token,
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
    let ev_scheduled_fresh = serde_json::json!({
        "event": "Stop",
        "launch": "t3-thread",
        "session_id": "scheduled-fresh-sid",
        "t3_thread_id": thread_id,
        "scheduled_fresh": true,
    })
    .to_string();

    let link_str = link_t3.display().to_string();
    let env = [
        ("T3CODE_BASE_DIR", link_str.as_str()),
        ("T3CODE_HOME", ""),
        ("PATH", "/nonexistent"),
    ];
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_thread_1, &env), 0);
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_thread_2, &env), 0);
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_normal, &env), 0);
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_corrupt, &env), 0);
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_scheduled_fresh, &env), 0);

    let mut buckets: Vec<String> = fs::read_dir(xdg_state.join("agentkit-helper"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    buckets.sort();
    let expected_fresh_bucket = hex_encode("scheduled-fresh-sid");
    assert_eq!(
        buckets.len(),
        2,
        "expected one shared T3 bucket + one isolated scheduled_fresh bucket, got: {buckets:?}"
    );
    let t3_bucket = buckets
        .iter()
        .find(|b| b.starts_with("t3-"))
        .expect("expected t3-<sha256> bucket");
    assert_eq!(t3_bucket.len(), 67);
    assert!(buckets.contains(&expected_fresh_bucket));
    assert_eq!(
        fs::read_dir(
            xdg_state
                .join("agentkit-helper")
                .join(t3_bucket)
                .join("watch/queue")
        )
        .unwrap()
        .count(),
        3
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
fn hook_forwards_t3_base_dir_and_home_env_vars() {
    let tmp = make_temp_dir("agentkit-helper-t3-env");
    let xdg_cfg = tmp.join("cfg");
    let xdg_state = tmp.join("state");
    let fake_bin = tmp.join("bin");
    fs::create_dir_all(xdg_cfg.join("agentkit-helper")).unwrap();
    fs::create_dir_all(&xdg_state).unwrap();
    fs::create_dir_all(&fake_bin).unwrap();

    fs::write(
        xdg_cfg.join("agentkit-helper/config.toml"),
        r#"
[helper.light]
launches = ["t3-thread"]
when = [{ events = ["Stop"], every_s = 0 }]
[plugin.demo]
entry = "demo.plugin"
helper = "light"
"#,
    )
    .unwrap();

    let ev = serde_json::json!({
        "event": "Stop",
        "launch": "t3-thread",
        "session_id": "sess-t3-env",
        "t3_thread_id": "thr-env",
    })
    .to_string();

    let fallback_log = tmp.join("fallback_t3_env.txt");
    write_exec_script(&fake_bin.join("systemd-run"), "#!/bin/sh\nexit 1\n");
    let fake_worker = fake_bin.join("agentkit");
    write_exec_script(
        &fake_worker,
        &format!(
            "#!/bin/sh\nprintf 'BASE=%s\\nHOME_T3=%s\\n' \"$T3CODE_BASE_DIR\" \"$T3CODE_HOME\" > \"{}\"\n",
            fallback_log.display()
        ),
    );

    let path_env = format!("{}:/usr/bin:/bin", fake_bin.display());
    let worker_str = fake_worker.display().to_string();
    let t3_base = tmp.join("t3-base").display().to_string();
    let t3_home = tmp.join("t3-home").display().to_string();
    let env = [
        ("PATH", path_env.as_str()),
        ("AGENTKIT_HELPER_BIN", worker_str.as_str()),
        ("T3CODE_BASE_DIR", t3_base.as_str()),
        ("T3CODE_HOME", t3_home.as_str()),
    ];
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev, &env), 0);
    let out = wait_for_file(&fallback_log, |s| !s.trim().is_empty());
    assert!(out.contains(&format!("BASE={t3_base}\n")), "got: {out:?}");
    assert!(out.contains(&format!("HOME_T3={t3_home}\n")), "got: {out:?}");

    let _ = fs::remove_dir_all(&tmp);
}
