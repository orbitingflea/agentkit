use std::fs;
use std::os::unix::fs::symlink;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::common::{mkfifo, queued, stop_event, wait_for_file, Home};

#[test]
fn an_event_that_queues_nothing_wakes_a_kept_queue_only_after_the_retry_delay() {
    let home = Home::new(
        "agentkit-helper-retry",
        r#"
[helper.light]
launches = ["t3-thread"]
when = [{ events = ["Stop"], every_s = 0 }]

[plugin.demo]
helper = "light"
"#,
    );
    let spawn_log = home.logging_worker();
    let root = home.root("s", "light");
    let kept = root.join("queue/1.json");
    fs::create_dir_all(root.join("queue")).unwrap();
    fs::write(&kept, r#"{"event":"Stop","session_id":"s"}"#).unwrap();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    let not_due = r#"{"event":"PostTool","launch":"t3-thread","session_id":"s"}"#;

    fs::write(
        root.join("state.json"),
        format!(r#"{{"retry_at":{}}}"#, now + 50.0),
    )
    .unwrap();
    home.run(not_due, &[]);
    std::thread::sleep(Duration::from_millis(200));
    assert!(!spawn_log.exists());

    fs::write(
        root.join("state.json"),
        format!(r#"{{"retry_at":{}}}"#, now - 1.0),
    )
    .unwrap();
    home.run(not_due, &[]);
    let logged = wait_for_file(&spawn_log, |s| !s.trim().is_empty());
    assert!(
        logged.contains(&format!("helper run {}", root.display())),
        "got: {logged:?}"
    );
    assert_eq!(queued(&root), 1);
}

#[test]
fn a_failed_queue_write_is_reported_and_other_helpers_still_get_the_event() {
    let home = Home::new(
        "agentkit-helper-lost",
        r#"
[helper.blocked]
launches = ["t3-thread"]
when = [{ events = ["Stop"] }]
work_tokens = 100

[helper.working]
launches = ["t3-thread"]
when = [{ events = ["Stop"] }]
work_tokens = 100

[plugin.a]
helper = "blocked"

[plugin.b]
helper = "working"
"#,
    );
    let blocked_queue = home.root("s", "blocked").join("queue");
    fs::create_dir_all(home.root("s", "blocked")).unwrap();
    fs::write(&blocked_queue, "not a folder").unwrap();

    let stderr = home.error(&stop_event("s"));
    assert!(
        stderr.contains(&blocked_queue.display().to_string()),
        "got: {stderr:?}"
    );
    assert_eq!(queued(&home.root("s", "working")), 1);
}

#[test]
fn a_failed_index_write_is_reported_and_keeps_the_event() {
    let home = Home::new(
        "agentkit-helper-unmarked",
        r#"
[helper.light]
launches = ["t3-thread"]
when = [{ events = ["Stop"] }]
work_tokens = 100

[plugin.a]
helper = "light"
"#,
    );
    fs::create_dir_all(home.state.join("agentkit-helper")).unwrap();
    fs::write(home.state.join("agentkit-helper/active"), "not a folder").unwrap();

    let root = home.root("s", "light");
    let stderr = home.error(&stop_event("s"));
    assert!(
        stderr.contains(&format!("{} not marked active", root.display())),
        "got: {stderr:?}"
    );
    assert_eq!(queued(&root), 1);
}

#[test]
fn a_named_pipe_in_the_index_is_reported_and_keeps_the_event() {
    let home = Home::new(
        "agentkit-helper-index-pipe",
        r#"
[helper.light]
launches = ["t3-thread"]
when = [{ events = ["Stop"] }]
work_tokens = 100

[plugin.a]
helper = "light"
"#,
    );
    let root = home.root("s", "light");
    let index = home.state.join("agentkit-helper/active");
    fs::create_dir_all(&index).unwrap();
    mkfifo(&index.join(root.parent().unwrap().file_name().unwrap()));

    let stderr = home.error(&stop_event("s"));
    assert!(
        stderr.contains(&format!("{} not marked active", root.display())),
        "got: {stderr:?}"
    );
    assert_eq!(queued(&root), 1);
}

#[test]
fn a_broken_config_is_reported() {
    let home = Home::new("agentkit-helper-broken", "\nenv = { TOKEN = \"hidden }\n");
    let stderr = home.error(&stop_event("s"));
    assert!(
        stderr.contains("config.toml:2 is not TOML"),
        "got: {stderr:?}"
    );
    assert!(!stderr.contains("hidden"), "got: {stderr:?}");

    let config = home.cfg.join("agentkit-helper/config.toml");
    fs::remove_file(&config).unwrap();
    symlink("nowhere.toml", &config).unwrap();
    let stderr = home.error(&stop_event("s"));
    assert!(
        stderr.contains(&format!("cannot read {}", config.display())),
        "got: {stderr:?}"
    );
}

#[test]
fn a_relative_state_folder_is_ignored() {
    let mut home = Home::new(
        "agentkit-helper-relative",
        r#"
[helper.demo]
launches = ["t3-thread"]
when = [{ events = ["Stop"] }]
work_tokens = 100

[plugin.demo]
helper = "demo"
"#,
    );
    home.state = PathBuf::from("state");
    home.run(&stop_event("s"), &[]);

    home.state = home.tmp.join(".local/state");
    assert_eq!(queued(&home.root("s", "demo")), 1);
}

#[test]
fn an_event_nested_too_deep_for_the_worker_is_reported() {
    let home = Home::new("agentkit-helper-deep", "");
    let deep = format!(
        r#"{{"event":"Stop","session_id":"s","tool_input":{}{}}}"#,
        "[".repeat(1_010),
        "]".repeat(1_010)
    );
    let stderr = home.error(&deep);
    assert!(stderr.contains("nesting depth"), "got: {stderr:?}");
}
