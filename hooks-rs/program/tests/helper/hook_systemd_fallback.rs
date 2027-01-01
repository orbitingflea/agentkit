use std::fs;
use std::os::unix::io::AsRawFd;
use std::time::{Duration, Instant};

use crate::common::{queued, stop_event, wait_for_file, Home};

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
    let home = Home::new("agentkit-helper-stalled-systemd", TWO_HELPER_CONFIG);
    // One stall after the other would be longer than the 5 s limit of the hook.
    home.script("systemd-run", "exec sleep 30");
    let spawn_log = home.logging_worker();
    let root_a = home.root("sess-stall", "alpha");
    let root_b = home.root("sess-stall", "beta");

    let started = Instant::now();
    let mut child = home.spawn(&stop_event("sess-stall"), &[]);

    // Both helpers must be queued promptly, before the 2.5s systemd-run timeout expires.
    let both_queued = || queued(&root_a) == 1 && queued(&root_b) == 1;
    while !both_queued() && started.elapsed() < Duration::from_millis(1500) {
        std::thread::sleep(Duration::from_millis(20));
    }
    if !both_queued() {
        let _ = child.kill();
        let _ = child.wait();
        panic!("both helpers must be queued before systemd-run stalls time out");
    }

    let out = child.wait_with_output().unwrap();
    let elapsed = started.elapsed();
    assert!(out.stdout.is_empty(), "hook must print nothing");
    assert_eq!(out.status.code(), Some(0));
    assert!(
        elapsed < Duration::from_millis(4000),
        "two stalled systemd-run launches must share timeout budget and stay under 5s hook deadline, took {elapsed:?}"
    );

    let started_both = |s: &str| {
        s.contains(&format!("helper run {}", root_a.display()))
            && s.contains(&format!("helper run {}", root_b.display()))
    };
    let logged = wait_for_file(&spawn_log, started_both);
    assert!(
        started_both(&logged),
        "both helpers must launch via detached fallback, got: {logged:?}"
    );
}

#[test]
fn partial_systemd_run_stall_keeps_healthy_helper_on_systemd() {
    let home = Home::new("agentkit-helper-partial-stall", TWO_HELPER_CONFIG);
    let systemd_log = home.tmp.join("systemd.txt");
    home.script(
        "systemd-run",
        &format!(
            "case \"$*\" in\n  *alpha*) exec sleep 30 ;;\n  *) printf '%s\\n' \"$*\" >> \"{}\" ; exit 0 ;;\nesac",
            systemd_log.display()
        ),
    );
    let fallback_log = home.logging_worker();
    let run_a = format!(
        "helper run {}",
        home.root("sess-partial", "alpha").display()
    );
    let run_b = format!("helper run {}", home.root("sess-partial", "beta").display());

    let started = Instant::now();
    home.run(&stop_event("sess-partial"), &[]);
    assert!(started.elapsed() < Duration::from_millis(4000));

    let systemd_out = fs::read_to_string(&systemd_log).unwrap_or_default();
    assert!(
        systemd_out.contains(&run_b),
        "healthy beta helper should complete via systemd-run, got: {systemd_out:?}"
    );
    let fallback_out = wait_for_file(&fallback_log, |s| s.contains(&run_a));
    assert!(
        fallback_out.contains(&run_a),
        "stalled alpha helper should fall back to detached spawn, got: {fallback_out:?}"
    );
    assert!(
        !fallback_out.contains(&run_b),
        "healthy beta helper must not double-spawn via fallback, got: {fallback_out:?}"
    );
}

#[test]
fn hook_starts_no_more_workers_than_free_worker_slots() {
    let config = format!("max_concurrency = 2\n{TWO_HELPER_CONFIG}");
    let home = Home::new("agentkit-helper-worker-slots", &config);
    let systemd_log = home.tmp.join("systemd.txt");
    home.script(
        "systemd-run",
        &format!("printf '%s\\n' \"$*\" >> \"{}\"", systemd_log.display()),
    );
    let started = || fs::read_to_string(&systemd_log).unwrap_or_default();
    let slots = home.state.join("agentkit-helper/workers");
    fs::create_dir_all(&slots).unwrap();
    let hold = |slot: usize| {
        let file = fs::File::create(slots.join(format!("slot-{slot}.lock"))).unwrap();
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        assert_eq!(rc, 0);
        file
    };
    // A worker clears the time of its slot file, which ends the claim on the slot.
    let free = |slot: usize| {
        let file = fs::File::open(slots.join(format!("slot-{slot}.lock"))).unwrap();
        file.set_modified(std::time::UNIX_EPOCH).unwrap();
    };

    // 1. Every slot is taken: the events are queued for the sweep and no worker starts.
    let first = hold(0);
    let second = hold(1);
    home.run(&stop_event("sess-full"), &[]);
    assert_eq!(queued(&home.root("sess-full", "alpha")), 1);
    assert_eq!(queued(&home.root("sess-full", "beta")), 1);
    assert_eq!(started(), "");

    // 2. One slot is free: one worker gets both helper folders.
    drop(second);
    free(1);
    home.run(&stop_event("sess-one"), &[]);
    let both = format!(
        "helper run {} {}\n",
        home.root("sess-one", "alpha").display(),
        home.root("sess-one", "beta").display()
    );
    assert!(started().ends_with(&both), "got: {:?}", started());
    assert_eq!(started().lines().count(), 1);

    // 3. Both slots are free: each helper folder gets its own worker.
    drop(first);
    free(0);
    free(1);
    home.run(&stop_event("sess-two"), &[]);
    assert_eq!(started().lines().count(), 3);

    // 4. A limit of 0 means no limit.
    let _held = (hold(0), hold(1));
    let unlimited = config.replace("max_concurrency = 2", "max_concurrency = 0");
    fs::write(home.cfg.join("agentkit-helper/config.toml"), unlimited).unwrap();
    home.run(&stop_event("sess-unlimited"), &[]);
    assert_eq!(started().lines().count(), 5);
}

#[test]
fn simultaneous_hooks_share_the_free_worker_slots() {
    let config = format!("max_concurrency = 3\n{TWO_HELPER_CONFIG}");
    let home = Home::new("agentkit-helper-worker-claims", &config);
    let systemd_log = home.tmp.join("systemd.txt");
    home.script(
        "systemd-run",
        &format!("printf '%s\\n' \"$*\" >> \"{}\"", systemd_log.display()),
    );

    let hooks: Vec<_> = (0..12)
        .map(|i| home.spawn(&stop_event(&format!("sess-{i}")), &[]))
        .collect();
    for hook in hooks {
        assert!(hook.wait_with_output().unwrap().status.success());
    }

    // No worker has taken its slot yet, so the slots stay claimed.
    let started = fs::read_to_string(&systemd_log).unwrap();
    assert_eq!(started.lines().count(), 3, "got: {started}");
    for i in 0..12 {
        assert_eq!(queued(&home.root(&format!("sess-{i}"), "alpha")), 1);
        assert_eq!(queued(&home.root(&format!("sess-{i}"), "beta")), 1);
    }
}
