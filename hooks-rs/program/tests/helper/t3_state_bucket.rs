use std::fs;
use std::path::Path;

use agentkit_hook_common::files::hex_encode;
use agentkit_hooks_runner::shapes::base64url_encode;

use crate::common::{queued, stop_event, Home};

fn make_t3_token(base_dir: &Path, thread_id: &str) -> String {
    let token_json = serde_json::json!({"b": base_dir, "t": thread_id}).to_string();
    format!("agentkit:t3:v1:{}", base64url_encode(token_json.as_bytes()))
}

fn t3_event(event: &str, sid: &str, token: &str) -> serde_json::Value {
    serde_json::json!({
        "event": event,
        "launch": "t3-thread",
        "session_id": sid,
        "inbox_target": token,
    })
}

fn buckets(home: &Home) -> Vec<String> {
    fs::read_dir(home.state.join("agentkit-helper"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|name| name != "active")
        .collect()
}

#[test]
fn t3_rotating_provider_sessions_share_one_thread_state_bucket() {
    let home = Home::new(
        "agentkit-helper-t3-bucket",
        r#"
[helper.watch]
launches = ["t3-thread", "t3-delegate"]
when = [{ events = ["PostTool", "Stop"] }]
work_tokens = 30000
idle_s = 600
[plugin.demo]
helper = "watch"
"#,
    );
    let real_t3 = home.tmp.join("t3-real");
    let link_t3 = home.tmp.join("t3-link");
    fs::create_dir_all(&real_t3).unwrap();
    std::os::unix::fs::symlink(&real_t3, &link_t3).unwrap();

    let thread_id = format!("thread:project:{}", "a".repeat(160));
    let by_link = make_t3_token(&link_t3, &thread_id);
    let by_real_path = make_t3_token(&fs::canonicalize(&real_t3).unwrap(), &thread_id);
    let mut scheduled_fresh = t3_event("Stop", "scheduled-fresh-sid", &by_link);
    scheduled_fresh["scheduled_fresh"] = true.into();
    for event in [
        t3_event("Stop", "provider-sid-1", &by_link).to_string(),
        t3_event("PostTool", "provider-sid-2", &by_real_path).to_string(),
        t3_event("Stop", "provider-sid-bad", "agentkit:t3:v1:!!!corrupt!!!").to_string(),
        stop_event("provider-sid-no-token"),
        scheduled_fresh.to_string(),
    ] {
        home.run(&event, &[]);
    }

    let buckets = buckets(&home);
    assert_eq!(buckets.len(), 3, "got buckets: {buckets:?}");
    let t3_bucket = buckets
        .iter()
        .find(|b| b.starts_with("t3-"))
        .expect("expected t3-<sha256> bucket");
    assert_eq!(t3_bucket.len(), 67);
    assert!(buckets.contains(&hex_encode(b"provider-sid-no-token")));
    let t3_root = home.state.join("agentkit-helper").join(t3_bucket);
    assert_eq!(queued(&t3_root.join("watch")), 2);
    assert_eq!(queued(&home.root("scheduled-fresh-sid", "watch")), 1);
}

#[test]
fn a_new_provider_session_of_a_t3_thread_starts_its_growth_from_zero() {
    let home = Home::new(
        "agentkit-helper-t3-growth",
        r#"
[helper.watch]
launches = ["t3-thread"]
when = [{ events = ["PostTool"], growth_bytes = 500, every_s = 0 }]
work_tokens = 30000
idle_s = 600
[plugin.demo]
helper = "watch"
"#,
    );
    let token = make_t3_token(&home.tmp, "thr-rotated");
    let post_tool = |sid: &str, size: usize| {
        let transcript = home.tmp.join(format!("{sid}.jsonl"));
        fs::write(&transcript, vec![b'x'; size]).unwrap();
        let mut event = t3_event("PostTool", sid, &token);
        event["transcript_path"] = transcript.to_str().unwrap().into();
        home.run(&event.to_string(), &[]);
    };

    post_tool("sid-old", 50_000);
    let bucket = buckets(&home).remove(0);
    let root = home
        .state
        .join("agentkit-helper")
        .join(bucket)
        .join("watch");
    assert_eq!(queued(&root), 1);
    fs::write(
        root.join("state.json"),
        r#"{"mark":{"ran_at":100.0,"size_bytes":50000,"size_session":"sid-old"}}"#,
    )
    .unwrap();

    post_tool("sid-old", 50_100);
    assert_eq!(queued(&root), 1);
    post_tool("sid-new", 600);
    assert_eq!(queued(&root), 2);
}
