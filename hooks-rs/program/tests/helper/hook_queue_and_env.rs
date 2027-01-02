use std::fs::{self, OpenOptions};
use std::os::unix::io::AsRawFd;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use agentkit_hook_common::files::hex_encode;

use crate::common::{queued, stop_event, wait_for_file, Home};

#[test]
fn idle_zero_io_due_queueing_lock_check_and_fallback_spawn() {
    let home = Home::new(
        "agentkit-helper-hook-e2e",
        r#"
[helper.light]
launches = ["t3-thread"]
when = [
  { events = ["PostTool"], growth_bytes = 500, every_s = 10 },
  { events = ["Stop"], every_s = 0 },
]

[plugin.demo]
entry = "demo.plugin"
helper = "light"
"#,
    );
    let spawn_log = home.logging_worker();
    let transcript = home.tmp.join("transcript.jsonl");
    fs::write(&transcript, "x".repeat(100)).unwrap();
    let event = |name: &str, sid: &str| {
        serde_json::json!({
            "event": name,
            "launch": "t3-thread",
            "session_id": sid,
            "transcript_path": transcript.display().to_string(),
        })
        .to_string()
    };

    // 1. An automated session makes no state folder.
    home.run(&event("Stop", "sess-auto"), &[("AGENTKIT_AUTOMATED", "1")]);
    assert!(!home.state.join("agentkit-helper").exists());

    // 2. An event that is not due (100 bytes of growth, 500 needed) makes no state folder.
    home.run(&event("PostTool", "sess-idle"), &[]);
    assert!(!home.state.join("agentkit-helper").exists());

    // 3. A due event is queued and starts a worker.
    let due = event("Stop", "sess-run");
    home.run(&due, &[("AGENTKIT_HELPER_BIN", "")]);
    let root = home.root("sess-run", "light");
    assert_eq!(queued(&root), 1);
    let marks: Vec<_> = fs::read_dir(home.state.join("agentkit-helper/active"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(marks, [hex_encode(b"sess-run")]);
    let logged = wait_for_file(&spawn_log, |s| !s.trim().is_empty());
    assert!(
        logged.contains(&format!("helper run {}", root.display())),
        "expected worker spawn log, got: {logged:?}"
    );

    // 4. While a worker holds the lock, a due event is queued and starts no second worker.
    let lock_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(root.join("lock"))
        .unwrap();
    let rc = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    assert_eq!(rc, 0);
    home.run(&due, &[]);
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(fs::read_to_string(&spawn_log).unwrap(), logged);
    assert_eq!(queued(&root), 2);
}

#[test]
fn a_scheduled_turn_leaves_an_opted_out_helper_and_its_queued_work_alone() {
    let home = Home::new(
        "agentkit-helper-scheduled-turn",
        r#"
[helper.memory]
launches = ["t3-thread"]
scheduled_turns = false
when = [{ events = ["Stop"] }]

[helper.watch]
launches = ["t3-thread"]
when = [{ events = ["Stop"] }]

[plugin.recall]
entry = "demo.recall"
helper = "memory"

[plugin.demo]
entry = "demo.plugin"
helper = "watch"
"#,
    );
    let spawn_log = home.logging_worker();
    let memory = home.root("sess", "memory");
    let watch = home.root("sess", "watch");
    let starts = |log: &str, root: &std::path::Path| log.matches(root.to_str().unwrap()).count();

    home.run(&stop_event("sess"), &[]);
    wait_for_file(&spawn_log, |s| {
        starts(s, &memory) == 1 && starts(s, &watch) == 1
    });
    assert_eq!((queued(&memory), queued(&watch)), (1, 1));

    let mut scheduled: serde_json::Value = serde_json::from_str(&stop_event("sess")).unwrap();
    scheduled["scheduled_turn"] = true.into();
    home.run(&scheduled.to_string(), &[]);
    let log = wait_for_file(&spawn_log, |s| starts(s, &watch) == 2);
    assert_eq!((starts(&log, &memory), starts(&log, &watch)), (1, 2));
    assert_eq!((queued(&memory), queued(&watch)), (1, 2));
}

#[test]
fn hook_forwards_the_listed_and_the_configured_environment() {
    let home = Home::new(
        "agentkit-helper-forward-env",
        r#"
forward_env = ["MY_STORE_ROOT", "BAD=NAME", ""]

[helper.light]
launches = ["t3-thread"]
when = [{ events = ["Stop"], every_s = 0 }]

[plugin.demo]
entry = "demo.plugin"
helper = "light"
"#,
    );
    let systemd_log = home.tmp.join("systemd_env.txt");
    let fallback_log = home.tmp.join("fallback_env.txt");
    home.script(
        "systemd-run",
        &format!("{{ echo \"$*\"; env; }} > \"{}\"", systemd_log.display()),
    );
    // The worker's log appears whole, so that the test never reads half of it.
    home.script(
        "agentkit",
        &format!(
            "env > \"{0}.part\"\nmv \"{0}.part\" \"{0}\"",
            fallback_log.display()
        ),
    );
    let worker = home.bin.join("agentkit").display().to_string();
    let forwarded = [
        ("XDG_DATA_HOME", "/tmp/custom data"),
        ("MY_STORE_ROOT", "/tmp/custom-store"),
        ("AGENTKIT_LAUNCH_HOOK", "/usr/local/bin/hook --primary"),
        ("AGENT_LAUNCH_HOOK", "/usr/local/bin/hook --fallback"),
    ];
    let mut env = vec![
        ("AGENTKIT_HELPER_BIN", worker.as_str()),
        ("UNRELATED_SECRET", "do-not-forward"),
    ];
    env.extend(forwarded);

    // 1. systemd-run gets the values, and a --setenv for each name that is set.
    home.run(&stop_event("sess-env"), &env);
    let sd_out = fs::read_to_string(&systemd_log).unwrap();
    for (name, value) in forwarded {
        assert!(
            sd_out.contains(&format!("--setenv={name} ")),
            "got: {sd_out:?}"
        );
        assert!(
            sd_out.contains(&format!("\n{name}={value}\n")),
            "got: {sd_out:?}"
        );
    }
    assert!(!sd_out.contains("UNRELATED_SECRET"), "got: {sd_out:?}");
    // This listed name is not set.
    assert!(!sd_out.contains("PYTHONPATH"), "got: {sd_out:?}");

    // 2. A worker that starts directly gets the same values.
    home.script("systemd-run", "exit 1");
    home.run(&stop_event("sess-env"), &env);
    let fb_out = wait_for_file(&fallback_log, |s| !s.is_empty());
    for (name, value) in forwarded {
        assert!(
            fb_out.contains(&format!("{name}={value}\n")),
            "got: {fb_out:?}"
        );
    }
    assert!(!fb_out.contains("UNRELATED_SECRET"), "got: {fb_out:?}");
}

#[test]
fn work_cadence_queues_without_probing_or_spawning() {
    let home = Home::new(
        "agentkit-helper-work",
        r#"
[helper.light]
launches = ["t3-thread"]
when = [{ events = ["PostTool", "Stop"] }]
work_tokens = 30000
idle_s = 600
[plugin.demo]
helper = "light"
"#,
    );
    let ev = r#"{"event":"PostTool","launch":"t3-thread","session_id":"s","transcript_path":"session.jsonl"}"#;
    home.run(ev, &[]);
    let root = home.root("s", "light");
    assert_eq!(queued(&root), 1);
    assert!(!root.join("lock").exists());
}

#[test]
fn common_modules_and_deep_json_in_helper_hook() {
    let home = Home::new(
        "agentkit-helper-common",
        r#"
[helper.one]
launches = ["t3-thread"]
when = [{ events = ["Stop"], every_s = 3600 }]
work_tokens = 100

[helper.two]
launches = ["t3-thread"]
when = [{ events = ["Stop"], every_s = 0 }]
work_tokens = 100

[plugin.store_plugin]
entry = "agentkit.store.plugin"
helper = "one"

[plugin.local_plugin]
entry = "custom.plugin"
helper = "two"
"#,
    );
    let host_config = home.tmp.join(".agentkit/config.json");
    fs::create_dir_all(home.tmp.join(".agentkit")).unwrap();

    fs::write(&host_config, r#"{"modules":{"helper":false}}"#).unwrap();
    home.run(&stop_event("s-mod"), &[]);
    assert!(!home.state.join("agentkit-helper").exists());

    fs::write(&host_config, r#"{"modules":{"store":false}}"#).unwrap();
    home.run(&stop_event("s-mod"), &[]);
    assert!(!home.root("s-mod", "one").exists());
    assert_eq!(queued(&home.root("s-mod", "two")), 1);

    fs::write(&host_config, "{}").unwrap();
    let nested = format!("{}1{}", "[".repeat(160), "]".repeat(160));
    let ev_deep = format!(
        r#"{{"event":"Stop","launch":"t3-thread","session_id":"s-deep","tool_input":{{"a":{nested}}}}}"#
    );
    let deep_one = home.root("s-deep", "one");
    fs::create_dir_all(&deep_one).unwrap();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    fs::write(
        deep_one.join("state.json"),
        format!(r#"{{"mark":{{"ran_at":{now},"size_bytes":0}},"extra":{nested}}}"#),
    )
    .unwrap();
    home.run(&ev_deep, &[]);
    assert!(!deep_one.join("queue").exists());
    assert_eq!(queued(&home.root("s-deep", "two")), 1);
}
