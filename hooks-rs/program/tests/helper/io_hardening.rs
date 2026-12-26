use std::fs::{self, OpenOptions};
use std::os::unix::fs::symlink;
use std::os::unix::io::AsRawFd;
use std::time::{Duration, Instant};

use crate::common::{stop_event, wait_for_file, Home};
use crate::shared::temp_dir;
use agentkit_helper_hook::{atomic_write_bytes, enqueue_bytes, load_state, try_probe_lock};
use agentkit_hook_common::files::open_regular;

fn mkfifo(path: &std::path::Path) {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let cpath = CString::new(path.as_os_str().as_bytes()).unwrap();
    let rc = unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) };
    assert_eq!(rc, 0, "mkfifo failed for {}", path.display());
}

#[test]
fn open_regular_and_try_probe_lock_reject_fifos_symlinks_and_dirs() {
    let tmp = temp_dir("agentkit-helper-io-open-reg");
    let target = tmp.join("target.txt");
    fs::write(&target, "secret").unwrap();

    let fifo = tmp.join("pipe");
    mkfifo(&fifo);
    let sym = tmp.join("sym");
    symlink(&target, &sym).unwrap();
    let dir = tmp.join("dir");
    fs::create_dir(&dir).unwrap();

    let started = Instant::now();
    assert!(open_regular(&fifo, OpenOptions::new().read(true)).is_err());
    assert!(open_regular(&sym, OpenOptions::new().read(true)).is_err());
    assert!(open_regular(&dir, OpenOptions::new().read(true)).is_err());
    let (file, _) = open_regular(&target, OpenOptions::new().read(true)).unwrap();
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
    let tmp = temp_dir("agentkit-helper-io-atomic");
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
    let home = Home::new(
        "agentkit-helper-io-hook-fifo",
        r#"
[helper.light]
launches = ["t3-thread"]
when = [{ events = ["Stop"], every_s = 0 }]

[plugin.demo]
entry = "demo.plugin"
helper = "light"
"#,
    );
    let spawn_log = home.logging_worker();
    let root = home.root("sess-fifo", "light");
    fs::create_dir_all(root.join("queue")).unwrap();
    let worker_log = root.join("worker.log");
    let secret = home.tmp.join("secret.txt");
    fs::write(&secret, "untouched").unwrap();
    let run_promptly = || {
        let started = Instant::now();
        home.run(&stop_event("sess-fifo"), &[]);
        assert!(started.elapsed() < Duration::from_secs(2));
    };

    // FIFO state.json returns default state without blocking.
    mkfifo(&root.join("state.json"));
    assert_eq!(load_state(&root, 200.0).ran_at, 0.0);

    // Symlink worker.log + FIFO state.json in full hook invocation: no hang, no secret clobber.
    symlink(&secret, &worker_log).unwrap();
    run_promptly();
    assert_eq!(fs::read_to_string(&secret).unwrap(), "untouched");
    assert!(!spawn_log.exists());

    // FIFO worker.log also exits promptly without blocking.
    fs::remove_file(&worker_log).unwrap();
    mkfifo(&worker_log);
    run_promptly();

    // Removing the poisoned worker.log restores normal detached fallback spawn.
    fs::remove_file(&worker_log).unwrap();
    run_promptly();
    let spawned = wait_for_file(&spawn_log, |s| !s.trim().is_empty());
    assert!(spawned.contains(&format!("helper run {}", root.display())));
}
