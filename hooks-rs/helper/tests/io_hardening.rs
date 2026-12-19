mod common;

use std::fs::{self, OpenOptions};
use std::os::unix::fs::symlink;
use std::os::unix::io::AsRawFd;
use std::time::{Duration, Instant};

use agentkit_helper_hook::{
    atomic_write_bytes, enqueue_bytes, load_state, open_regular, try_probe_lock,
};
use common::{hex_encode, make_temp_dir, run_hook, wait_for_file, write_exec_script};

fn mkfifo(path: &std::path::Path) {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let cpath = CString::new(path.as_os_str().as_bytes()).unwrap();
    let rc = unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) };
    assert_eq!(rc, 0, "mkfifo failed for {}", path.display());
}

#[test]
fn open_regular_and_try_probe_lock_reject_fifos_symlinks_and_dirs() {
    let tmp = make_temp_dir("agentkit-helper-io-open-reg");
    let target = tmp.join("target.txt");
    fs::write(&target, "secret").unwrap();

    let fifo = tmp.join("pipe");
    mkfifo(&fifo);
    let sym = tmp.join("sym");
    symlink(&target, &sym).unwrap();
    let dir = tmp.join("dir");
    fs::create_dir(&dir).unwrap();

    let started = Instant::now();
    assert!(open_regular(&fifo, libc::O_RDONLY, 0).is_err());
    assert!(open_regular(&sym, libc::O_RDONLY, 0).is_err());
    assert!(open_regular(&dir, libc::O_RDONLY, 0).is_err());
    let (file, st) = open_regular(&target, libc::O_RDONLY, 0).unwrap();
    assert_eq!(st.st_mode & libc::S_IFMT, libc::S_IFREG);
    let fd_flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFD) };
    assert_ne!(fd_flags & libc::FD_CLOEXEC, 0);
    drop(file);

    // try_probe_lock rejects FIFO and symlink lock without blocking.
    let root = tmp.join("root");
    fs::create_dir_all(&root).unwrap();
    mkfifo(&root.join("lock"));
    assert!(!try_probe_lock(&root));
    fs::remove_file(root.join("lock")).unwrap();

    symlink(&target, root.join("lock")).unwrap();
    assert!(!try_probe_lock(&root));
    fs::remove_file(root.join("lock")).unwrap();

    // Regular lock succeeds when uncontended and returns false when held.
    assert!(try_probe_lock(&root));
    let held = OpenOptions::new()
        .create(true)
        .append(true)
        .open(root.join("lock"))
        .unwrap();
    assert_eq!(
        unsafe { libc::flock(held.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
        0
    );
    assert!(!try_probe_lock(&root));
    drop(held);
    assert!(started.elapsed() < Duration::from_secs(2));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn atomic_write_uses_unique_o_excl_temp_and_enqueue_creates_queue() {
    let tmp = make_temp_dir("agentkit-helper-io-atomic");
    let q = tmp.join("root/queue");
    fs::create_dir_all(&q).unwrap();

    // Pre-existing poisoned fixed temp name FIFO must not block or interfere.
    let dest = q.join("event.json");
    let fixed_tmp = q.join(".event.json.tmp");
    mkfifo(&fixed_tmp);

    let started = Instant::now();
    atomic_write_bytes(&dest, br#"{"ok":true}"#).unwrap();
    assert!(started.elapsed() < Duration::from_secs(2));
    assert_eq!(fs::read_to_string(&dest).unwrap(), r#"{"ok":true}"#);
    assert!(fixed_tmp.exists());

    let fresh_q = tmp.join("fresh/queue");
    let queued = enqueue_bytes(&fresh_q, br#"{"event":"Stop"}"#).unwrap();
    assert_eq!(fs::read_to_string(&queued).unwrap(), r#"{"event":"Stop"}"#);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn hook_does_not_hang_on_fifo_or_symlink_state_lock_and_worker_log() {
    let tmp = make_temp_dir("agentkit-helper-io-hook-fifo");
    let xdg_cfg = tmp.join("cfg");
    let xdg_state = tmp.join("state");
    let fake_bin = tmp.join("bin");
    fs::create_dir_all(xdg_cfg.join("agentkit-helper")).unwrap();
    fs::create_dir_all(&xdg_state).unwrap();
    fs::create_dir_all(&fake_bin).unwrap();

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
when = [{ events = ["Stop"], every_s = 0 }]

[plugin.demo]
entry = "demo.plugin"
helper = "light"
"#,
    )
    .unwrap();

    let sid = "sess-fifo";
    let root = xdg_state
        .join("agentkit-helper")
        .join(hex_encode(sid))
        .join("light");
    fs::create_dir_all(root.join("queue")).unwrap();

    let secret = tmp.join("secret.txt");
    fs::write(&secret, "untouched").unwrap();

    // FIFO state.json returns default state without blocking.
    mkfifo(&root.join("state.json"));
    assert_eq!(load_state(&root, 200.0).ran_at, 0.0);

    // Symlink worker.log + FIFO state.json in full hook invocation: no hang, no secret clobber.
    symlink(&secret, root.join("worker.log")).unwrap();
    let ev = serde_json::json!({
        "event": "Stop",
        "launch": "t3-thread",
        "session_id": sid,
    })
    .to_string();
    let path_env = format!("{}:/usr/bin:/bin", fake_bin.display());
    let worker_str = fake_worker.display().to_string();
    let started = Instant::now();
    let rc = run_hook(
        &xdg_cfg,
        &xdg_state,
        &ev,
        &[
            ("PATH", path_env.as_str()),
            ("AGENTKIT_HELPER_BIN", worker_str.as_str()),
        ],
    );
    assert_eq!(rc, 0);
    assert!(started.elapsed() < Duration::from_secs(2));
    assert_eq!(fs::read_to_string(&secret).unwrap(), "untouched");
    assert!(!spawn_log.exists());

    // FIFO worker.log also exits promptly without blocking.
    fs::remove_file(root.join("worker.log")).unwrap();
    mkfifo(&root.join("worker.log"));
    let started2 = Instant::now();
    assert_eq!(
        run_hook(
            &xdg_cfg,
            &xdg_state,
            &ev,
            &[
                ("PATH", path_env.as_str()),
                ("AGENTKIT_HELPER_BIN", worker_str.as_str()),
            ],
        ),
        0
    );
    assert!(started2.elapsed() < Duration::from_secs(2));

    // Removing the poisoned worker.log restores normal detached fallback spawn.
    fs::remove_file(root.join("worker.log")).unwrap();
    assert_eq!(
        run_hook(
            &xdg_cfg,
            &xdg_state,
            &ev,
            &[
                ("PATH", path_env.as_str()),
                ("AGENTKIT_HELPER_BIN", worker_str.as_str()),
            ],
        ),
        0
    );
    let spawned = wait_for_file(&spawn_log, |s| !s.trim().is_empty());
    assert!(spawned.contains(&format!("helper run {}", root.display())));

    let _ = fs::remove_dir_all(&tmp);
}
