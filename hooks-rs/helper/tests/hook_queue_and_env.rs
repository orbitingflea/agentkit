mod common;

use std::fs::{self, OpenOptions};
use std::os::unix::io::AsRawFd;
use std::time::Duration;

use common::{
    hex_encode, make_temp_dir, run_hook, run_hook_output, wait_for_file, write_exec_script,
};

#[test]
fn idle_zero_io_due_queueing_lock_check_and_fallback_spawn() {
    let tmp = make_temp_dir("agentkit-helper-hook-e2e");
    let xdg_cfg = tmp.join("cfg");
    let xdg_state = tmp.join("state");
    let fake_bin = tmp.join("bin");
    fs::create_dir_all(xdg_cfg.join("agentkit-helper")).unwrap();
    fs::create_dir_all(&xdg_state).unwrap();
    fs::create_dir_all(&fake_bin).unwrap();

    // Fake `systemd-run` that fails so fallback detached spawn executes our stub `agentkit`.
    write_exec_script(&fake_bin.join("systemd-run"), "#!/bin/sh\nexit 1\n");

    let spawn_log = tmp.join("spawned.txt");
    let fake_worker = fake_bin.join("agentkit");
    write_exec_script(
        &fake_worker,
        &format!(
            "#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"{}\"\n",
            spawn_log.display()
        ),
    );

    fs::write(
        xdg_cfg.join("agentkit-helper/config.toml"),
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
    )
    .unwrap();

    let transcript = tmp.join("transcript.jsonl");
    fs::write(&transcript, "x".repeat(100)).unwrap();

    let path_env = format!("{}:/usr/bin:/bin", fake_bin.display());
    let env_common = [("PATH", path_env.as_str()), ("AGENTKIT_HELPER_BIN", "")];

    // 1. AGENTKIT_AUTOMATED=1 -> immediate exit 0, zero state dir created.
    let ev_stop = serde_json::json!({
        "event": "Stop",
        "launch": "t3-thread",
        "session_id": "sess-auto",
        "transcript_path": transcript.display().to_string(),
    })
    .to_string();
    assert_eq!(
        run_hook(
            &xdg_cfg,
            &xdg_state,
            &ev_stop,
            &[("AGENTKIT_AUTOMATED", "1")]
        ),
        0
    );
    assert!(!xdg_state.join("agentkit-helper").exists());

    // 2. Non-due PostTool (transcript 100 < 500 growth_bytes) -> zero state dir or lock created.
    let ev_not_due = serde_json::json!({
        "event": "PostTool",
        "launch": "t3-thread",
        "session_id": "sess-idle",
        "transcript_path": transcript.display().to_string(),
    })
    .to_string();
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_not_due, &env_common), 0);
    assert!(!xdg_state.join("agentkit-helper").exists());

    // 3. Due Stop event -> writes queue file and spawns detached worker.
    let ev_due = serde_json::json!({
        "event": "Stop",
        "launch": "t3-thread",
        "session_id": "sess-run",
        "transcript_path": transcript.display().to_string(),
    })
    .to_string();
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_due, &env_common), 0);

    let root = xdg_state
        .join("agentkit-helper")
        .join(hex_encode("sess-run"))
        .join("light");
    let queue_files: Vec<_> = fs::read_dir(root.join("queue"))
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".json"))
        .collect();
    assert_eq!(queue_files.len(), 1);

    let logged = wait_for_file(&spawn_log, |s| !s.trim().is_empty());
    assert!(
        logged.contains(&format!("helper run {}", root.display())),
        "expected worker spawn log, got: {logged:?}"
    );

    // 4. Held flock prevents duplicate spawn while still queueing the due event.
    let before_lines = logged.lines().count();
    let lock_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(root.join("lock"))
        .unwrap();
    let rc = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    assert_eq!(rc, 0);
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_due, &env_common), 0);
    std::thread::sleep(Duration::from_millis(100));
    let after_lines = fs::read_to_string(&spawn_log)
        .unwrap_or_default()
        .lines()
        .count();
    assert_eq!(after_lines, before_lines);
    drop(lock_file);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn hook_forwards_xdg_data_home_and_configured_forward_env() {
    let tmp = make_temp_dir("agentkit-helper-forward-env");
    let xdg_cfg = tmp.join("cfg");
    let xdg_state = tmp.join("state");
    let fake_bin = tmp.join("bin");
    fs::create_dir_all(xdg_cfg.join("agentkit-helper")).unwrap();
    fs::create_dir_all(&xdg_state).unwrap();
    fs::create_dir_all(&fake_bin).unwrap();

    fs::write(
        xdg_cfg.join("agentkit-helper/config.toml"),
        r#"
forward_env = ["MY_STORE_ROOT", "BAD=NAME", ""]

[helper.light]
launches = ["t3-thread"]
when = [{ events = ["Stop"], every_s = 0 }]

[plugin.demo]
entry = "demo.plugin"
helper = "light"
"#,
    )
    .unwrap();

    let ev_stop = serde_json::json!({
        "event": "Stop",
        "launch": "t3-thread",
        "session_id": "sess-env",
    })
    .to_string();

    let systemd_log = tmp.join("systemd_env.txt");
    let fake_systemd = fake_bin.join("systemd-run");
    write_exec_script(
        &fake_systemd,
        &format!(
            "#!/bin/sh\nprintf 'ARGS=%s\\nXDG_DATA_HOME=%s\\nMY_STORE_ROOT=%s\\nUNRELATED=%s\\n' \"$*\" \"$XDG_DATA_HOME\" \"$MY_STORE_ROOT\" \"$UNRELATED_SECRET\" > \"{}\"\nexit 0\n",
            systemd_log.display()
        ),
    );

    let fallback_log = tmp.join("fallback_env.txt");
    let fake_worker = fake_bin.join("agentkit");
    write_exec_script(
        &fake_worker,
        &format!(
            "#!/bin/sh\nprintf 'XDG_DATA_HOME=%s\\nMY_STORE_ROOT=%s\\nUNRELATED=%s\\n' \"$XDG_DATA_HOME\" \"$MY_STORE_ROOT\" \"$UNRELATED_SECRET\" > \"{}\"\n",
            fallback_log.display()
        ),
    );

    let path_env = format!("{}:/usr/bin:/bin", fake_bin.display());
    let worker_str = fake_worker.display().to_string();
    let data_home = tmp.join("custom-data").display().to_string();
    let store_root = tmp.join("custom-store").display().to_string();
    let env_common = [
        ("PATH", path_env.as_str()),
        ("AGENTKIT_HELPER_BIN", worker_str.as_str()),
        ("XDG_DATA_HOME", data_home.as_str()),
        ("MY_STORE_ROOT", store_root.as_str()),
        ("UNRELATED_SECRET", "do-not-forward"),
    ];

    // 1. systemd-run path passes --setenv and env values.
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_stop, &env_common), 0);
    let sd_out = fs::read_to_string(&systemd_log).unwrap_or_default();
    assert!(sd_out.contains("--setenv=XDG_DATA_HOME"), "got: {sd_out:?}");
    assert!(sd_out.contains("--setenv=MY_STORE_ROOT"), "got: {sd_out:?}");
    assert!(
        !sd_out.contains("--setenv=UNRELATED_SECRET"),
        "got: {sd_out:?}"
    );
    assert!(
        sd_out.contains(&format!("XDG_DATA_HOME={data_home}")),
        "got: {sd_out:?}"
    );
    assert!(
        sd_out.contains(&format!("MY_STORE_ROOT={store_root}")),
        "got: {sd_out:?}"
    );
    assert!(sd_out.contains("UNRELATED=\n"), "got: {sd_out:?}");

    // 2. Fallback detached worker receives the same forwarded env.
    fs::write(&fake_systemd, "#!/bin/sh\nexit 1\n").unwrap();
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_stop, &env_common), 0);
    let fb_out = wait_for_file(&fallback_log, |s| !s.trim().is_empty());
    assert!(
        fb_out.contains(&format!("XDG_DATA_HOME={data_home}")),
        "got: {fb_out:?}"
    );
    assert!(
        fb_out.contains(&format!("MY_STORE_ROOT={store_root}")),
        "got: {fb_out:?}"
    );
    assert!(fb_out.contains("UNRELATED=\n"), "got: {fb_out:?}");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn hook_forwards_launch_hook_env_vars_when_present() {
    let tmp = make_temp_dir("agentkit-helper-launch-hook-env");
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

    let ev_stop = serde_json::json!({
        "event": "Stop",
        "launch": "t3-thread",
        "session_id": "sess-launch-hook",
    })
    .to_string();

    let systemd_log = tmp.join("systemd_hook_env.txt");
    let fake_systemd = fake_bin.join("systemd-run");
    write_exec_script(
        &fake_systemd,
        &format!(
            "#!/bin/sh\nprintf 'ARGS=%s\\nPRIMARY=%s\\nFALLBACK=%s\\n' \"$*\" \"$AGENTKIT_LAUNCH_HOOK\" \"$AGENT_LAUNCH_HOOK\" > \"{}\"\nexit 0\n",
            systemd_log.display()
        ),
    );

    let fallback_log = tmp.join("fallback_hook_env.txt");
    let fake_worker = fake_bin.join("agentkit");
    write_exec_script(
        &fake_worker,
        &format!(
            "#!/bin/sh\nprintf 'PRIMARY=%s\\nFALLBACK=%s\\n' \"$AGENTKIT_LAUNCH_HOOK\" \"$AGENT_LAUNCH_HOOK\" > \"{}\"\n",
            fallback_log.display()
        ),
    );

    let path_env = format!("{}:/usr/bin:/bin", fake_bin.display());
    let worker_str = fake_worker.display().to_string();
    let primary = "/usr/local/bin/hook --primary";
    let fallback = "/usr/local/bin/hook --fallback";
    let env_with_hooks = [
        ("PATH", path_env.as_str()),
        ("AGENTKIT_HELPER_BIN", worker_str.as_str()),
        ("AGENTKIT_LAUNCH_HOOK", primary),
        ("AGENT_LAUNCH_HOOK", fallback),
    ];

    // 1. systemd-run path forwards both launch-hook env vars without forward_env config.
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_stop, &env_with_hooks), 0);
    let sd_out = fs::read_to_string(&systemd_log).unwrap_or_default();
    assert!(
        sd_out.contains("--setenv=AGENTKIT_LAUNCH_HOOK"),
        "got: {sd_out:?}"
    );
    assert!(
        sd_out.contains("--setenv=AGENT_LAUNCH_HOOK"),
        "got: {sd_out:?}"
    );
    assert!(
        sd_out.contains(&format!("PRIMARY={primary}\n")),
        "got: {sd_out:?}"
    );
    assert!(
        sd_out.contains(&format!("FALLBACK={fallback}\n")),
        "got: {sd_out:?}"
    );

    // 2. Fallback detached worker receives both launch-hook env vars.
    fs::write(&fake_systemd, "#!/bin/sh\nexit 1\n").unwrap();
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_stop, &env_with_hooks), 0);
    let fb_out = wait_for_file(&fallback_log, |s| !s.trim().is_empty());
    assert!(
        fb_out.contains(&format!("PRIMARY={primary}\n")),
        "got: {fb_out:?}"
    );
    assert!(
        fb_out.contains(&format!("FALLBACK={fallback}\n")),
        "got: {fb_out:?}"
    );

    // 3. When absent from caller env, systemd-run does not emit --setenv for them.
    let _ = fs::remove_file(&systemd_log);
    write_exec_script(
        &fake_systemd,
        &format!(
            "#!/bin/sh\nprintf 'ARGS=%s\\nPRIMARY=%s\\nFALLBACK=%s\\n' \"$*\" \"$AGENTKIT_LAUNCH_HOOK\" \"$AGENT_LAUNCH_HOOK\" > \"{}\"\nexit 0\n",
            systemd_log.display()
        ),
    );
    let env_without_hooks = [
        ("PATH", path_env.as_str()),
        ("AGENTKIT_HELPER_BIN", worker_str.as_str()),
    ];
    let mut cmd = std::process::Command::new(common::bin_path());
    cmd.env("HOME", &tmp)
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .env_remove("AGENTKIT_AUTOMATED")
        .env_remove("AGENTKIT_LAUNCH_HOOK")
        .env_remove("AGENT_LAUNCH_HOOK")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    for (k, v) in env_without_hooks {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().unwrap();
    std::io::Write::write_all(child.stdin.as_mut().unwrap(), ev_stop.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(0));
    let sd_absent = fs::read_to_string(&systemd_log).unwrap_or_default();
    assert!(
        !sd_absent.contains("--setenv=AGENTKIT_LAUNCH_HOOK"),
        "got: {sd_absent:?}"
    );
    assert!(
        !sd_absent.contains("--setenv=AGENT_LAUNCH_HOOK"),
        "got: {sd_absent:?}"
    );
    assert!(sd_absent.contains("PRIMARY=\n"), "got: {sd_absent:?}");
    assert!(sd_absent.contains("FALLBACK=\n"), "got: {sd_absent:?}");

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn work_cadence_queues_without_probing_or_spawning() {
    let tmp = make_temp_dir("agentkit-helper-work");
    let cfg = tmp.join("cfg");
    let state = tmp.join("state");
    fs::create_dir_all(cfg.join("agentkit-helper")).unwrap();
    fs::write(
        cfg.join("agentkit-helper/config.toml"),
        r#"
[helper.light]
launches = ["t3-thread"]
when = [{ events = ["PostTool", "Stop"] }]
work_tokens = 30000
idle_s = 600
[plugin.demo]
helper = "light"
"#,
    )
    .unwrap();
    let ev = r#"{"event":"PostTool","launch":"t3-thread","session_id":"s","transcript_path":"session.jsonl"}"#;
    assert_eq!(run_hook(&cfg, &state, ev, &[("PATH", "/nonexistent")]), 0);
    let root = state
        .join("agentkit-helper")
        .join(hex_encode("s"))
        .join("light");
    assert_eq!(fs::read_dir(root.join("queue")).unwrap().count(), 1);
    assert!(!root.join("lock").exists());
    fs::remove_dir_all(tmp).unwrap();
}

#[test]
fn common_modules_and_deep_json_in_helper_hook() {
    let tmp = make_temp_dir("agentkit-helper-common");
    let xdg_cfg = tmp.join("cfg");
    let xdg_state = tmp.join("state");
    fs::create_dir_all(xdg_cfg.join("agentkit-helper")).unwrap();
    fs::create_dir_all(tmp.join(".agentkit")).unwrap();
    fs::write(
        xdg_cfg.join("agentkit-helper/config.toml"),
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
    )
    .unwrap();

    let ev = r#"{"event":"Stop","launch":"t3-thread","session_id":"s-mod"}"#;
    let sess_dir = xdg_state.join("agentkit-helper").join(hex_encode("s-mod"));

    fs::write(
        tmp.join(".agentkit/config.json"),
        r#"{"modules":{"helper":false}}"#,
    )
    .unwrap();
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, ev, &[]), 0);
    assert!(!xdg_state.join("agentkit-helper").exists());

    fs::write(
        tmp.join(".agentkit/config.json"),
        r#"{"modules":{"store":false}}"#,
    )
    .unwrap();
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, ev, &[]), 0);
    assert!(!sess_dir.join("one").exists());
    assert_eq!(fs::read_dir(sess_dir.join("two/queue")).unwrap().count(), 1);

    fs::write(tmp.join(".agentkit/config.json"), "{}").unwrap();
    let nested = format!("{}{}{}", "[".repeat(160), "1", "]".repeat(160));
    let ev_deep = format!(
        r#"{{"event":"Stop","launch":"t3-thread","session_id":"s-deep","tool_input":{{"a":{nested}}}}}"#
    );
    let deep_one = xdg_state
        .join("agentkit-helper")
        .join(hex_encode("s-deep"))
        .join("one");
    fs::create_dir_all(&deep_one).unwrap();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64();
    fs::write(
        deep_one.join("state.json"),
        format!(r#"{{"mark":{{"ran_at":{now},"size_bytes":0}},"extra":{nested}}}"#),
    )
    .unwrap();
    assert_eq!(run_hook(&xdg_cfg, &xdg_state, &ev_deep, &[]), 0);
    assert!(!deep_one.join("queue").exists());
    assert_eq!(
        fs::read_dir(
            xdg_state
                .join("agentkit-helper")
                .join(hex_encode("s-deep"))
                .join("two/queue")
        )
        .unwrap()
        .count(),
        1
    );

    let blocked_root = xdg_state
        .join("agentkit-helper")
        .join(hex_encode("s-err"))
        .join("two");
    fs::create_dir_all(&blocked_root).unwrap();
    fs::write(blocked_root.join("queue"), "not-a-dir").unwrap();
    let ev_err = r#"{"event":"Stop","launch":"t3-thread","session_id":"s-err"}"#;
    assert_ne!(run_hook(&xdg_cfg, &xdg_state, ev_err, &[]), 0);

    fs::write(
        xdg_cfg.join("agentkit-helper/config.toml"),
        "[helper.bad]\nlaunches = [\"t3-thread\"]\nwhen = [{ events = [\"Stop\"], every_s = \"300\" }]\n\n[plugin.p]\nentry = \"custom.plugin\"\nhelper = \"bad\"\n",
    )
    .unwrap();
    let ev_bad = r#"{"event":"Stop","launch":"t3-thread","session_id":"s-bad-rule"}"#;
    let (code, stderr) = run_hook_output(&xdg_cfg, &xdg_state, ev_bad, &[]);
    assert_ne!(code, 0);
    assert!(stderr.contains("every_s"));
    assert!(!xdg_state
        .join("agentkit-helper")
        .join(hex_encode("s-bad-rule"))
        .exists());

    fs::write(
        xdg_cfg.join("agentkit-helper/config.toml"),
        "[plugin.p]\nhelper = \"two\"\nid = 9223372036854775808\nsecret = \"SECRET_SHOULD_NOT_LEAK\"\n",
    )
    .unwrap();
    let (code, stderr) = run_hook_output(&xdg_cfg, &xdg_state, ev, &[]);
    assert_ne!(code, 0);
    assert!(!stderr.contains("9223372036854775808"));
    assert!(!stderr.contains("SECRET_SHOULD_NOT_LEAK"));

    fs::write(
        xdg_cfg.join("agentkit-helper/config.toml"),
        "token = \"SECRET_INLINE_TOKEN\" bad\n",
    )
    .unwrap();
    let (code, stderr) = run_hook_output(&xdg_cfg, &xdg_state, ev, &[]);
    assert_ne!(code, 0);
    assert!(!stderr.contains("SECRET_INLINE_TOKEN"));

    let _ = fs::remove_dir_all(&tmp);
}
