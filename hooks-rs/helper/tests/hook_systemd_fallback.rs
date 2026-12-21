mod common;

use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use common::{bin_path, hex_encode, make_temp_dir, run_hook, wait_for_file, write_exec_script};

const TWO_HELPER_CONFIG: &str = r#"
[helper.alpha]
launches = ["t3-thread"]
when = [{ events = ["Stop"], every_s = 0 }]

[helper.beta]
launches = ["t3-thread"]
when = [{ events = ["Stop"], every_s = 0 }]

[plugin.p_alpha]
entry = "demo.alpha"
helper = "alpha"

[plugin.p_beta]
entry = "demo.beta"
helper = "beta"
"#;

#[test]
fn stalled_systemd_run_queues_all_helpers_and_shares_timeout_budget() {
    let tmp = make_temp_dir("agentkit-helper-stalled-systemd");
    let xdg_cfg = tmp.join("cfg");
    let xdg_state = tmp.join("state");
    let fake_bin = tmp.join("bin");
    fs::create_dir_all(xdg_cfg.join("agentkit-helper")).unwrap();
    fs::create_dir_all(&xdg_state).unwrap();
    fs::create_dir_all(&fake_bin).unwrap();

    // Fake `systemd-run` that stalls beyond the 5s hook deadline if run serially for 2+ helpers.
    write_exec_script(&fake_bin.join("systemd-run"), "#!/bin/sh\nexec sleep 30\n");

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
        TWO_HELPER_CONFIG,
    )
    .unwrap();

    let ev_stop = serde_json::json!({
        "event": "Stop",
        "launch": "t3-thread",
        "session_id": "sess-stall",
    })
    .to_string();

    let path_env = format!("{}:/usr/bin:/bin", fake_bin.display());
    let started = Instant::now();
    let mut child = Command::new(bin_path())
        .env("HOME", &tmp)
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .env_remove("AGENTKIT_AUTOMATED")
        .env("PATH", &path_env)
        .env("AGENTKIT_HELPER_BIN", &fake_worker)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(ev_stop.as_bytes())
        .unwrap();

    let sess_dir = xdg_state
        .join("agentkit-helper")
        .join(hex_encode("sess-stall"));
    let root_a = sess_dir.join("alpha");
    let root_b = sess_dir.join("beta");
    let has_json = |dir: &Path| {
        fs::read_dir(dir.join("queue"))
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .any(|e| e.file_name().to_string_lossy().ends_with(".json"))
    };

    // Both helpers must be queued promptly, before the 2.5s systemd-run timeout expires.
    let mut both_queued_early = false;
    while started.elapsed() < Duration::from_millis(1500) {
        if has_json(&root_a) && has_json(&root_b) {
            both_queued_early = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    if !both_queued_early {
        let _ = child.kill();
        let _ = child.wait();
    }
    assert!(
        both_queued_early,
        "both helpers must be queued before systemd-run stalls time out (elapsed={:?})",
        started.elapsed()
    );

    let out = child.wait_with_output().unwrap();
    let elapsed = started.elapsed();
    assert!(out.stdout.is_empty(), "hook must print nothing");
    assert_eq!(out.status.code(), Some(0));
    assert!(
        elapsed < Duration::from_millis(4000),
        "two stalled systemd-run launches must share timeout budget and stay under 5s hook deadline, took {elapsed:?}"
    );

    let logged = wait_for_file(&spawn_log, |s| {
        s.contains(&format!("helper run {}", root_a.display()))
            && s.contains(&format!("helper run {}", root_b.display()))
    });
    assert!(
        logged.contains(&format!("helper run {}", root_a.display()))
            && logged.contains(&format!("helper run {}", root_b.display())),
        "both helpers must launch via detached fallback, got: {logged:?}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn partial_systemd_run_stall_keeps_healthy_helper_on_systemd() {
    let tmp = make_temp_dir("agentkit-helper-partial-stall");
    let xdg_cfg = tmp.join("cfg");
    let xdg_state = tmp.join("state");
    let fake_bin = tmp.join("bin");
    fs::create_dir_all(xdg_cfg.join("agentkit-helper")).unwrap();
    fs::create_dir_all(&xdg_state).unwrap();
    fs::create_dir_all(&fake_bin).unwrap();

    let systemd_log = tmp.join("systemd.txt");
    write_exec_script(
        &fake_bin.join("systemd-run"),
        &format!(
            "#!/bin/sh\ncase \"$*\" in\n  *alpha*) exec sleep 30 ;;\n  *) printf '%s\\n' \"$*\" >> \"{}\" ; exit 0 ;;\nesac\n",
            systemd_log.display()
        ),
    );

    let fallback_log = tmp.join("fallback.txt");
    let fake_worker = fake_bin.join("agentkit");
    write_exec_script(
        &fake_worker,
        &format!(
            "#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"{}\"\n",
            fallback_log.display()
        ),
    );
    fs::write(
        xdg_cfg.join("agentkit-helper/config.toml"),
        TWO_HELPER_CONFIG,
    )
    .unwrap();

    let ev_stop = serde_json::json!({
        "event": "Stop",
        "launch": "t3-thread",
        "session_id": "sess-partial",
    })
    .to_string();

    let path_env = format!("{}:/usr/bin:/bin", fake_bin.display());
    let worker_str = fake_worker.display().to_string();
    let started = Instant::now();
    assert_eq!(
        run_hook(
            &xdg_cfg,
            &xdg_state,
            &ev_stop,
            &[
                ("PATH", path_env.as_str()),
                ("AGENTKIT_HELPER_BIN", worker_str.as_str()),
            ],
        ),
        0
    );
    assert!(started.elapsed() < Duration::from_millis(4000));

    let sess_dir = xdg_state
        .join("agentkit-helper")
        .join(hex_encode("sess-partial"));
    let root_a = sess_dir.join("alpha");
    let root_b = sess_dir.join("beta");

    let systemd_out = fs::read_to_string(&systemd_log).unwrap_or_default();
    assert!(
        systemd_out.contains(&format!("helper run {}", root_b.display())),
        "healthy beta helper should complete via systemd-run, got: {systemd_out:?}"
    );

    let fallback_out = wait_for_file(&fallback_log, |s| {
        s.contains(&format!("helper run {}", root_a.display()))
    });
    assert!(
        fallback_out.contains(&format!("helper run {}", root_a.display())),
        "stalled alpha helper should fall back to detached spawn, got: {fallback_out:?}"
    );
    assert!(
        !fallback_out.contains(&format!("helper run {}", root_b.display())),
        "healthy beta helper must not double-spawn via fallback, got: {fallback_out:?}"
    );

    let _ = fs::remove_dir_all(&tmp);
}
