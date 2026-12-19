mod common;

use agentkit_hooks_runner::inbox::{
    drain_inbox, ensure_private_lock_file, inbox_deadline, post_inbox, stamp, with_inbox_lock,
    DeadlineAt, InboxTargetInput, PostInboxOptions, DEFAULT_INBOX_DEADLINE_MS,
    MAX_INBOX_SESSION_ID_BYTES, MAX_INBOX_TEXT_BYTES,
};
use agentkit_hooks_runner::shapes::{epoch_ms, runner_paths};
use common::{inbox_root, mode_bits, posted_ms, session_dir, temp_dir, SESSION};
use std::ffi::CString;
use std::fs;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::Path;
use std::process::Command;
use std::sync::mpsc;

#[test]
fn post_drain_deadlines_ordering_validation_and_symlinks() {
    let root = temp_dir("agentkit-inbox-core");
    let home = root.join("home");
    let home_str = home.to_str().unwrap();
    let target = InboxTargetInput::RawOrOpaque(SESSION.to_string());

    let first = post_inbox(
        &target,
        "first",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let second = post_inbox(
        &target,
        "second",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();

    let sdir = session_dir(&home, SESSION);
    assert_eq!(Path::new(&first).parent().unwrap(), sdir);
    assert_eq!(mode_bits(Path::new(&first)), 0o600);
    assert_eq!(mode_bits(Path::new(&second)), 0o600);
    assert_eq!(mode_bits(&sdir), 0o700);
    assert_eq!(mode_bits(&inbox_root(&home)), 0o700);

    assert_eq!(
        drain_inbox(&target, Some(home_str)).unwrap(),
        vec!["first", "second"]
    );
    assert_eq!(
        drain_inbox(&target, Some(home_str)).unwrap(),
        Vec::<String>::new()
    );
    assert!(!sdir.exists());

    // Path traversal id stays inside hashed dir.
    let sneaky = InboxTargetInput::RawOrOpaque("../../../etc/passwd".to_string());
    let sp = post_inbox(&sneaky, "hi", Some(home_str), &PostInboxOptions::default()).unwrap();
    assert_eq!(
        Path::new(&sp).parent().unwrap(),
        session_dir(&home, "../../../etc/passwd")
    );
    assert_eq!(drain_inbox(&sneaky, Some(home_str)).unwrap(), vec!["hi"]);

    // Validation rejections
    for bad in [
        "",
        "   ",
        "has:colon",
        "bad\0id",
        &"é".repeat(MAX_INBOX_SESSION_ID_BYTES / 2 + 1),
    ] {
        let t = InboxTargetInput::RawOrOpaque(bad.to_string());
        assert!(post_inbox(&t, "hi", Some(home_str), &PostInboxOptions::default()).is_err());
        assert!(drain_inbox(&t, Some(home_str)).is_err());
    }
    assert!(post_inbox(
        &target,
        " \n ",
        Some(home_str),
        &PostInboxOptions::default()
    )
    .is_err());
    assert!(post_inbox(
        &target,
        &"é".repeat(MAX_INBOX_TEXT_BYTES / 2 + 1),
        Some(home_str),
        &PostInboxOptions::default()
    )
    .is_err());

    // Deadlines
    let by_default =
        post_inbox(&target, "d", Some(home_str), &PostInboxOptions::default()).unwrap();
    let after = post_inbox(
        &target,
        "a",
        Some(home_str),
        &PostInboxOptions {
            deadline_after_ms: Some(1500.0),
            ..Default::default()
        },
    )
    .unwrap();
    let at = post_inbox(
        &target,
        "at",
        Some(home_str),
        &PostInboxOptions {
            deadline_at_ms: Some(DeadlineAt::Ms(1_900_000_000_000.4)),
            ..Default::default()
        },
    )
    .unwrap();
    let never = post_inbox(
        &target,
        "n",
        Some(home_str),
        &PostInboxOptions {
            deadline_at_ms: Some(DeadlineAt::NoDeadline),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        inbox_deadline(&by_default).unwrap() - posted_ms(&by_default),
        DEFAULT_INBOX_DEADLINE_MS
    );
    assert_eq!(inbox_deadline(&after).unwrap() - posted_ms(&after), 1500);
    assert_eq!(inbox_deadline(&at), Some(1_900_000_000_000));
    assert_eq!(inbox_deadline(&never), None);
    assert!(never.ends_with("-none-none.msg"));
    assert_eq!(
        inbox_deadline(&format!("/x/{}-000001-0123456789ab.msg", stamp(5000))),
        Some(65_000)
    );

    for bad_opts in [
        PostInboxOptions {
            deadline_at_ms: Some(DeadlineAt::Ms(5.0)),
            deadline_after_ms: Some(5.0),
            ..Default::default()
        },
        PostInboxOptions {
            deadline_after_ms: Some(-1.0),
            ..Default::default()
        },
        PostInboxOptions {
            deadline_after_ms: Some(f64::NAN),
            ..Default::default()
        },
        PostInboxOptions {
            deadline_at_ms: Some(DeadlineAt::Ms(f64::INFINITY)),
            ..Default::default()
        },
        PostInboxOptions {
            deadline_at_ms: Some(DeadlineAt::Ms(-1.0)),
            ..Default::default()
        },
    ] {
        assert!(post_inbox(&target, "bad", Some(home_str), &bad_opts).is_err());
    }
    assert_eq!(
        drain_inbox(&target, Some(home_str)).unwrap(),
        vec!["d", "a", "at", "n"]
    );

    // Future clock & MAX_SEQUENCE rollover
    post_inbox(
        &target,
        "first",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let ahead_ms = epoch_ms() + 3_600_000;
    let ahead = stamp(ahead_ms);
    fs::write(
        sdir.join(format!("{ahead}-000007-ffffffffffff-none.msg")),
        "second",
    )
    .unwrap();
    fs::write(
        sdir.join(format!("{ahead}-999999-ffffffffffff.msg")),
        "third",
    )
    .unwrap();
    let fourth = post_inbox(
        &target,
        "fourth",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    assert!(Path::new(&fourth)
        .file_name()
        .unwrap()
        .to_str()
        .unwrap()
        .starts_with(&format!("{}-000000", stamp(ahead_ms + 1))));
    assert_eq!(
        drain_inbox(&target, Some(home_str)).unwrap(),
        vec!["first", "second", "third", "fourth"]
    );

    // Symlinked inbox folder refused before listing.
    let link_home = root.join("link-home");
    let external = root.join("external");
    fs::create_dir_all(&external).unwrap();
    fs::create_dir_all(link_home.join(".agentkit/state")).unwrap();
    symlink(&external, inbox_root(&link_home)).unwrap();
    let err = post_inbox(
        &target,
        "hi",
        Some(link_home.to_str().unwrap()),
        &PostInboxOptions::default(),
    )
    .unwrap_err();
    assert!(err.contains("a link"), "expected link error, got {err}");
    assert!(drain_inbox(&target, Some(link_home.to_str().unwrap()))
        .unwrap_err()
        .contains("a link"));

    // Symlink .msg entry dropped without following.
    post_inbox(
        &target,
        "real",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let secret = root.join("secret.txt");
    fs::write(&secret, "secret").unwrap();
    symlink(
        &secret,
        sdir.join(format!("{}-000000-000000000000.msg", stamp(0))),
    )
    .unwrap();
    assert_eq!(drain_inbox(&target, Some(home_str)).unwrap(), vec!["real"]);
    assert_eq!(fs::read_to_string(&secret).unwrap(), "secret");
    assert!(!sdir.exists());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn lock_preflight_preserves_same_process_sqlite_fcntl_lock() {
    let root = temp_dir("agentkit-lock-fcntl");
    let home = root.join("home");
    let home_str = home.to_str().unwrap();
    let paths = runner_paths(Some(home_str));
    let lock_path = home.join(".agentkit/state/inbox.lock");
    let lock_str = lock_path.to_str().unwrap().to_string();

    // Seed inbox.lock cleanly.
    with_inbox_lock(&paths, 5_000, |_| Ok(())).unwrap();
    assert_eq!(mode_bits(&lock_path), 0o600);

    // Hold a SQLite BEGIN IMMEDIATE write lock on Thread A.
    let (locked_tx, locked_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let paths_a = paths.clone();
    let holder = std::thread::spawn(move || {
        with_inbox_lock(&paths_a, 5_000, |_lock| {
            locked_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            Ok(())
        })
        .unwrap();
    });
    locked_rx.recv().unwrap();

    // Run lock preflight (and a contending same-process lock attempt) while Thread A holds the lock.
    ensure_private_lock_file(&paths, &lock_str).unwrap();
    assert!(
        with_inbox_lock(&paths, 30, |_| Ok(())).is_err(),
        "second thread must observe SQLITE_BUSY while Thread A holds inbox.lock"
    );

    // An external process MUST still see inbox.lock as locked (Thread A's fcntl lock was NOT dropped).
    let probe = |path: &str| {
        Command::new("python3")
            .args([
                "-c",
                "import sqlite3, sys\nc = sqlite3.connect(sys.argv[1], timeout=0, isolation_level=None)\nc.execute('BEGIN IMMEDIATE')\nc.execute('ROLLBACK')\n",
                path,
            ])
            .output()
            .unwrap()
    };
    let during = probe(&lock_str);
    assert!(
        !during.status.success(),
        "external process acquired inbox.lock while same-process thread held it (fcntl lock dropped!): stdout={} stderr={}",
        String::from_utf8_lossy(&during.stdout),
        String::from_utf8_lossy(&during.stderr)
    );

    // Also verify loosening permissions to 0644 and tightening back via ensure_private_lock_file
    // does NOT drop Thread A's lock.
    fs::set_permissions(&lock_path, fs::Permissions::from_mode(0o644)).unwrap();
    ensure_private_lock_file(&paths, &lock_str).unwrap();
    assert_eq!(mode_bits(&lock_path), 0o600);
    let after_chmod = probe(&lock_str);
    assert!(
        !after_chmod.status.success(),
        "external process acquired inbox.lock after mode tightening while Thread A still held lock"
    );

    release_tx.send(()).unwrap();
    holder.join().unwrap();

    // Once Thread A releases the lock, an external process can acquire it.
    let after_release = probe(&lock_str);
    assert!(
        after_release.status.success(),
        "external process should acquire inbox.lock after release: {}",
        String::from_utf8_lossy(&after_release.stderr)
    );

    // Symlink, FIFO, and directory lock paths are still rejected without hanging or following.
    let link_home = root.join("link-home");
    let link_state = link_home.join(".agentkit/state");
    fs::create_dir_all(&link_state).unwrap();
    fs::set_permissions(&link_state, fs::Permissions::from_mode(0o700)).unwrap();
    let outside = root.join("outside.db");
    fs::write(&outside, "").unwrap();
    symlink(&outside, link_state.join("inbox.lock")).unwrap();
    let link_paths = runner_paths(Some(link_home.to_str().unwrap()));
    assert!(
        ensure_private_lock_file(&link_paths, link_state.join("inbox.lock").to_str().unwrap())
            .is_err()
    );

    let fifo_home = root.join("fifo-home");
    let fifo_state = fifo_home.join(".agentkit/state");
    fs::create_dir_all(&fifo_state).unwrap();
    fs::set_permissions(&fifo_state, fs::Permissions::from_mode(0o700)).unwrap();
    let fifo_path = fifo_state.join("inbox.lock");
    let c_fifo = CString::new(fifo_path.to_str().unwrap()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) }, 0);
    let fifo_paths = runner_paths(Some(fifo_home.to_str().unwrap()));
    assert!(ensure_private_lock_file(&fifo_paths, fifo_path.to_str().unwrap()).is_err());

    let dir_home = root.join("dir-home");
    let dir_state = dir_home.join(".agentkit/state");
    fs::create_dir_all(dir_state.join("inbox.lock")).unwrap();
    fs::set_permissions(&dir_state, fs::Permissions::from_mode(0o700)).unwrap();
    let dir_paths = runner_paths(Some(dir_home.to_str().unwrap()));
    assert!(
        ensure_private_lock_file(&dir_paths, dir_state.join("inbox.lock").to_str().unwrap())
            .is_err()
    );

    let _ = fs::remove_dir_all(&root);
}
