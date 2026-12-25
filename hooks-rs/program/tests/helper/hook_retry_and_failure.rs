use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::common::{
    hex_encode, make_temp_dir, run_hook, run_hook_output, wait_for_file, write_exec_script,
};

struct Home {
    tmp: PathBuf,
    cfg: PathBuf,
    state: PathBuf,
}

fn home_with_config(prefix: &str, config: &str) -> Home {
    let tmp = make_temp_dir(prefix);
    let cfg = tmp.join("cfg");
    fs::create_dir_all(cfg.join("agentkit-helper")).unwrap();
    fs::write(cfg.join("agentkit-helper/config.toml"), config).unwrap();
    let state = tmp.join("state");
    Home { tmp, cfg, state }
}

#[test]
fn an_event_that_queues_nothing_wakes_a_kept_queue_only_after_the_retry_delay() {
    let home = home_with_config(
        "agentkit-helper-retry",
        r#"
[helper.light]
launches = ["t3-thread"]
when = [{ events = ["Stop"], every_s = 0 }]

[plugin.demo]
helper = "light"
"#,
    );
    let bin = home.tmp.join("bin");
    fs::create_dir_all(&bin).unwrap();
    write_exec_script(&bin.join("systemd-run"), "#!/bin/sh\nexit 1\n");
    let spawn_log = home.tmp.join("spawned.txt");
    let worker = bin.join("agentkit");
    write_exec_script(
        &worker,
        &format!("#!/bin/sh\necho \"$*\" >> \"{}\"\n", spawn_log.display()),
    );
    let path_env = format!("{}:/usr/bin:/bin", bin.display());
    let worker_env = worker.display().to_string();
    let env = [
        ("PATH", path_env.as_str()),
        ("AGENTKIT_HELPER_BIN", worker_env.as_str()),
    ];

    let root = home
        .state
        .join("agentkit-helper")
        .join(hex_encode("s"))
        .join("light");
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
    assert_eq!(run_hook(&home.cfg, &home.state, not_due, &env), 0);
    std::thread::sleep(Duration::from_millis(200));
    assert!(!spawn_log.exists());

    fs::write(
        root.join("state.json"),
        format!(r#"{{"retry_at":{}}}"#, now - 1.0),
    )
    .unwrap();
    assert_eq!(run_hook(&home.cfg, &home.state, not_due, &env), 0);
    let logged = wait_for_file(&spawn_log, |s| !s.trim().is_empty());
    assert!(
        logged.contains(&format!("helper run {}", root.display())),
        "got: {logged:?}"
    );
    assert_eq!(fs::read_dir(root.join("queue")).unwrap().count(), 1);

    fs::remove_dir_all(home.tmp).unwrap();
}

#[test]
fn a_failed_queue_write_is_reported_and_other_helpers_still_get_the_event() {
    let home = home_with_config(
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
    let session = home.state.join("agentkit-helper").join(hex_encode("s"));
    fs::create_dir_all(session.join("blocked")).unwrap();
    let blocked_queue = session.join("blocked/queue");
    fs::write(&blocked_queue, "not a folder").unwrap();

    let stop = r#"{"event":"Stop","launch":"t3-thread","session_id":"s"}"#;
    let out = run_hook_output(&home.cfg, &home.state, stop, &[]);

    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains(&blocked_queue.display().to_string()),
        "got: {stderr:?}"
    );
    assert_eq!(
        fs::read_dir(session.join("working/queue")).unwrap().count(),
        1
    );

    fs::remove_dir_all(home.tmp).unwrap();
}

#[test]
fn a_broken_config_is_reported() {
    let home = home_with_config("agentkit-helper-broken", "\nenv = { TOKEN = \"hidden }\n");
    let stop = r#"{"event":"Stop","session_id":"s"}"#;
    let out = run_hook_output(&home.cfg, &home.state, stop, &[]);

    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(
        stderr.contains("config.toml:2 is not TOML"),
        "got: {stderr:?}"
    );
    assert!(!stderr.contains("hidden"), "got: {stderr:?}");

    fs::remove_dir_all(home.tmp).unwrap();
}

#[test]
fn a_relative_state_folder_is_ignored() {
    let home = home_with_config(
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
    let stop = r#"{"event":"Stop","launch":"t3-thread","session_id":"s"}"#;
    assert_eq!(run_hook(&home.cfg, Path::new("state"), stop, &[]), 0);

    let state = home.tmp.join(".local/state/agentkit-helper");
    let queue = state.join(hex_encode("s")).join("demo/queue");
    assert_eq!(fs::read_dir(queue).unwrap().count(), 1);

    fs::remove_dir_all(home.tmp).unwrap();
}

#[test]
fn an_event_nested_too_deep_for_the_worker_is_reported() {
    let home = home_with_config("agentkit-helper-deep", "");
    let deep = format!(
        r#"{{"event":"Stop","session_id":"s","tool_input":{}{}}}"#,
        "[".repeat(1_010),
        "]".repeat(1_010)
    );
    let out = run_hook_output(&home.cfg, &home.state, &deep, &[]);

    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("nesting depth"), "got: {stderr:?}");

    fs::remove_dir_all(home.tmp).unwrap();
}
