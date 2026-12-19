mod common;

use agentkit_hooks_runner::inbox::{drain_inbox, post_inbox, InboxTargetInput, PostInboxOptions};
use common::{session_dir, temp_dir, SESSION};
use rusqlite::Connection;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn setup_dedup_trigger(home: &Path, target_ms: u64, abort_after: bool) -> PathBuf {
    let state_dir = home.join(".agentkit/state");
    fs::create_dir_all(&state_dir).unwrap();
    fs::set_permissions(&state_dir, fs::Permissions::from_mode(0o700)).unwrap();
    let lock_path = state_dir.join("inbox.lock");
    let conn = Connection::open(&lock_path).unwrap();
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS dedup_keys (
           key_hash TEXT PRIMARY KEY,
           path TEXT NOT NULL,
           expires_at_ms INTEGER NOT NULL
         );
         CREATE TABLE IF NOT EXISTS _test_spin_base (n INTEGER NOT NULL);
         CREATE TABLE IF NOT EXISTS _test_spin_outer (n INTEGER NOT NULL);
         DELETE FROM _test_spin_base;
         DELETE FROM _test_spin_outer;",
    )
    .unwrap();
    conn.execute_batch("BEGIN").unwrap();
    for i in 1..=100_i64 {
        conn.execute("INSERT INTO _test_spin_base (n) VALUES (?1)", [i])
            .unwrap();
    }
    let outer_rows = if target_ms == 0 {
        0_i64
    } else {
        for i in 1..=10_i64 {
            conn.execute("INSERT INTO _test_spin_outer (n) VALUES (?1)", [i])
                .unwrap();
        }
        let started = Instant::now();
        let _: i64 = conn
            .query_row(
                "SELECT sum(o.n + a.n + b.n) FROM _test_spin_outer o, _test_spin_base a, _test_spin_base b",
                [],
                |r| r.get(0),
            )
            .unwrap();
        let sample_us = started.elapsed().as_micros().max(1) as u64;
        ((target_ms * 1_000 * 10) / sample_us).clamp(10, 5_000) as i64
    };
    conn.execute("DELETE FROM _test_spin_outer", []).unwrap();
    for i in 1..=outer_rows {
        conn.execute("INSERT INTO _test_spin_outer (n) VALUES (?1)", [i])
            .unwrap();
    }
    conn.execute_batch("COMMIT").unwrap();
    let spin_stmt = if outer_rows > 0 {
        "SELECT sum(o.n + a.n + b.n) FROM _test_spin_outer o, _test_spin_base a, _test_spin_base b;"
    } else {
        ""
    };
    let abort_stmt = if abort_after {
        "SELECT RAISE(ABORT, 'simulated dedup failure');"
    } else {
        ""
    };
    conn.execute_batch(&format!(
        "DROP TRIGGER IF EXISTS _test_dedup_hook;
         CREATE TRIGGER _test_dedup_hook BEFORE INSERT ON dedup_keys
         BEGIN
           {spin_stmt}
           {abort_stmt}
         END;"
    ))
    .unwrap();
    drop(conn);
    fs::set_permissions(&lock_path, fs::Permissions::from_mode(0o600)).unwrap();
    lock_path
}

fn wait_for_published_msg(dir: &Path, timeout: Duration) -> PathBuf {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if !name.starts_with('.') && name.ends_with(".msg") {
                    return entry.path();
                }
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for published .msg in {}",
            dir.display()
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn sigterm_is_blocked() -> bool {
    unsafe {
        let mut cur = std::mem::MaybeUninit::<libc::sigset_t>::uninit();
        assert_eq!(
            libc::pthread_sigmask(libc::SIG_SETMASK, std::ptr::null(), cur.as_mut_ptr()),
            0
        );
        libc::sigismember(cur.as_ptr(), libc::SIGTERM) == 1
    }
}

fn set_sigterm_mask(how: libc::c_int) {
    unsafe {
        let mut set = std::mem::MaybeUninit::<libc::sigset_t>::uninit();
        assert_eq!(libc::sigemptyset(set.as_mut_ptr()), 0);
        assert_eq!(libc::sigaddset(set.as_mut_ptr(), libc::SIGTERM), 0);
        assert_eq!(
            libc::pthread_sigmask(how, set.as_ptr(), std::ptr::null_mut()),
            0
        );
    }
}

#[test]
fn keyed_post_masks_sigterm_across_rename_and_dedup_commit() {
    let root = temp_dir("agentkit-sigterm-commit");
    let home = root.join("home");
    let home_str = home.to_str().unwrap();
    let lock_path = setup_dedup_trigger(&home, 250, false);
    let sdir = session_dir(&home, SESSION);
    let bin = env!("CARGO_BIN_EXE_agentkit-hooks-runner");

    let mut child = Command::new(bin)
        .args([
            "--home",
            home_str,
            "inbox",
            "post",
            "--key",
            "sigterm-commit-key",
            SESSION,
            "hello-once",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let first_msg = wait_for_published_msg(&sdir, Duration::from_secs(5));
    assert!(
        child.try_wait().unwrap().is_none(),
        "child exited before SIGTERM could be sent during dedup commit"
    );
    assert_eq!(
        unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGTERM) },
        0
    );
    let status = child.wait().unwrap();
    assert_eq!(
        status.signal(),
        Some(libc::SIGTERM),
        "expected SIGTERM delivery after critical section, got status {status}"
    );

    let conn = Connection::open(&lock_path).unwrap();
    conn.execute_batch("DROP TRIGGER IF EXISTS _test_dedup_hook")
        .unwrap();
    drop(conn);

    let target = InboxTargetInput::RawOrOpaque(SESSION.to_string());
    let retry_path = post_inbox(
        &target,
        "hello-once",
        Some(home_str),
        &PostInboxOptions {
            idempotency_key: Some("sigterm-commit-key".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        Path::new(&retry_path),
        first_msg.as_path(),
        "keyed retry after SIGTERM must reuse the committed message path without duplicating"
    );
    assert_eq!(
        drain_inbox(&target, Some(home_str)).unwrap(),
        vec!["hello-once"]
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn keyed_post_masks_sigterm_across_rename_and_dedup_error_unlink() {
    let root = temp_dir("agentkit-sigterm-unlink");
    let home = root.join("home");
    let home_str = home.to_str().unwrap();
    let _lock_path = setup_dedup_trigger(&home, 250, true);
    let sdir = session_dir(&home, SESSION);
    let bin = env!("CARGO_BIN_EXE_agentkit-hooks-runner");

    let mut child = Command::new(bin)
        .args([
            "--home",
            home_str,
            "inbox",
            "post",
            "--key",
            "sigterm-abort-key",
            SESSION,
            "must-rollback",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let published_msg = wait_for_published_msg(&sdir, Duration::from_secs(5));
    assert!(
        child.try_wait().unwrap().is_none(),
        "child exited before SIGTERM could be sent during dedup failure"
    );
    assert_eq!(
        unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGTERM) },
        0
    );
    let status = child.wait().unwrap();
    assert_eq!(
        status.signal(),
        Some(libc::SIGTERM),
        "expected SIGTERM delivery after rollback unlink, got status {status}"
    );

    assert!(
        !published_msg.exists(),
        "failed dedup insert must unlink {} before SIGTERM terminates process",
        published_msg.display()
    );
    let target = InboxTargetInput::RawOrOpaque(SESSION.to_string());
    assert_eq!(
        drain_inbox(&target, Some(home_str)).unwrap(),
        Vec::<String>::new()
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn post_inbox_preserves_caller_sigterm_mask_on_ok_and_error() {
    std::thread::spawn(|| {
        let root = temp_dir("agentkit-sigterm-mask-restore");
        let home_ok = root.join("home-ok");
        let home_err = root.join("home-err");
        let _ = setup_dedup_trigger(&home_err, 0, true);
        let target = InboxTargetInput::RawOrOpaque(SESSION.to_string());

        set_sigterm_mask(libc::SIG_UNBLOCK);
        assert!(!sigterm_is_blocked());

        post_inbox(
            &target,
            "ok-unblocked",
            Some(home_ok.to_str().unwrap()),
            &PostInboxOptions {
                idempotency_key: Some("k-ok-1".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!sigterm_is_blocked());

        assert!(post_inbox(
            &target,
            "err-unblocked",
            Some(home_err.to_str().unwrap()),
            &PostInboxOptions {
                idempotency_key: Some("k-err-1".to_string()),
                ..Default::default()
            },
        )
        .is_err());
        assert!(!sigterm_is_blocked());

        set_sigterm_mask(libc::SIG_BLOCK);
        assert!(sigterm_is_blocked());

        post_inbox(
            &target,
            "ok-blocked",
            Some(home_ok.to_str().unwrap()),
            &PostInboxOptions {
                idempotency_key: Some("k-ok-2".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(sigterm_is_blocked());

        assert!(post_inbox(
            &target,
            "err-blocked",
            Some(home_err.to_str().unwrap()),
            &PostInboxOptions {
                idempotency_key: Some("k-err-2".to_string()),
                ..Default::default()
            },
        )
        .is_err());
        assert!(sigterm_is_blocked());

        let _ = fs::remove_dir_all(&root);
    })
    .join()
    .unwrap();
}
