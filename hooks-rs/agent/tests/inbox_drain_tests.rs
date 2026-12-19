mod common;

use agentkit_hooks_runner::cli::{run_cli, run_cli_with_io};
use agentkit_hooks_runner::inbox::{
    cleanup_if_empty, drain_inbox, drain_inbox_with_emit, drain_inbox_with_emit_and_stage,
    inbox_target_has_work, post_inbox, stamp, sweep_old_inbox, sync_inbox, with_inbox_lock,
    DrainEmitOutcome, InboxCallTarget, InboxTargetInput, PostInboxOptions, TARGET_FILE,
    UNREAD_TTL_MS,
};
use agentkit_hooks_runner::resume::{ResumeResult, T3SessionRef};
use agentkit_hooks_runner::shapes::{epoch_ms, runner_paths};
use agentkit_hooks_runner::transcript::InboxSlot;
use agentkit_hooks_runner::wake::{scan_inbox_wakes_with, WakeScanOptions};
use common::{claim_for, default_facts, entries, session_dir, strip_batch, temp_dir, SESSION};
use std::fs;
use std::io;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn run_cli_preserves_binary_raw_framed_headers() {
    let root = temp_dir("agentkit-cli-raw-framed");
    let home = root.join("home");
    let home_str = home.to_str().unwrap();
    let target = InboxTargetInput::RawOrOpaque(SESSION.to_string());

    // 128 bytes has u32le header [0x80, 0x00, 0x00, 0x00], which is invalid UTF-8.
    let msg128 = "a".repeat(128);
    let msg255 = "b".repeat(255);
    post_inbox(
        &target,
        &msg128,
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    post_inbox(
        &target,
        &msg255,
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();

    let argv: Vec<String> = vec![
        "inbox".to_string(),
        "drain".to_string(),
        "--raw-framed".to_string(),
        SESSION.to_string(),
    ];
    let mut out = Vec::new();
    let code = run_cli(
        &argv,
        Some(home_str.to_string()),
        String::new,
        |chunk: &[u8]| {
            out.extend_from_slice(chunk);
            true
        },
    );
    assert_eq!(code, 0);

    let mut expected = Vec::new();
    expected.extend_from_slice(&(msg128.len() as u32).to_le_bytes());
    expected.extend_from_slice(msg128.as_bytes());
    expected.extend_from_slice(&(msg255.len() as u32).to_le_bytes());
    expected.extend_from_slice(msg255.as_bytes());
    assert_eq!(out, expected);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn inbox_drain_stdout_write_failure_preserves_messages_and_exits_nonzero() {
    let root = temp_dir("agentkit-drain-write-fail");
    let home = root.join("home");
    let home_str = home.to_str().unwrap();
    let target = InboxTargetInput::RawOrOpaque(SESSION.to_string());

    // 1. JSON mode: stdout failure exits 1 and leaves queued messages on disk.
    post_inbox(
        &target,
        "keep-json-1",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    post_inbox(
        &target,
        "keep-json-2",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let json_argv: Vec<String> = vec![
        "inbox".to_string(),
        "drain".to_string(),
        "--json".to_string(),
        SESSION.to_string(),
    ];
    let json_rc = run_cli_with_io(
        &json_argv,
        Some(home_str.to_string()),
        |_| String::new(),
        |_| false,
    );
    assert_eq!(json_rc, 1, "--json drain must exit 1 on stdout failure");
    assert_eq!(
        drain_inbox(&target, Some(home_str)).unwrap(),
        vec!["keep-json-1", "keep-json-2"],
        "--json drain must not delete messages when stdout write fails"
    );

    // 2. JSON mode on empty inbox: stdout failure still exits 1.
    let empty_rc = run_cli_with_io(
        &json_argv,
        Some(home_str.to_string()),
        |_| String::new(),
        |_| false,
    );
    assert_eq!(
        empty_rc, 1,
        "empty --json drain must exit 1 on stdout failure"
    );

    // 3. Raw-framed mode: stdout failure exits 1 and leaves queued messages on disk.
    post_inbox(
        &target,
        "keep-raw-1",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    post_inbox(
        &target,
        "keep-raw-2",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let raw_argv: Vec<String> = vec![
        "inbox".to_string(),
        "drain".to_string(),
        "--raw-framed".to_string(),
        SESSION.to_string(),
    ];
    let raw_rc = run_cli_with_io(
        &raw_argv,
        Some(home_str.to_string()),
        |_| String::new(),
        |_| false,
    );
    assert_eq!(
        raw_rc, 1,
        "--raw-framed drain must exit 1 on stdout failure"
    );
    assert_eq!(
        drain_inbox(&target, Some(home_str)).unwrap(),
        vec!["keep-raw-1", "keep-raw-2"],
        "--raw-framed drain must not delete messages when stdout write fails"
    );

    // 4. Real binary EPIPE (broken stdout pipe) preserves messages and exits 1 in both modes.
    let bin = env!("CARGO_BIN_EXE_agentkit-hooks-runner");
    for flag in ["--json", "--raw-framed"] {
        post_inbox(
            &target,
            "survive-epipe",
            Some(home_str),
            &PostInboxOptions::default(),
        )
        .unwrap();
        let out = Command::new("python3")
            .args([
                "-c",
                "import os, subprocess, sys\nr, w = os.pipe()\nos.close(r)\np = subprocess.run(sys.argv[1:], stdout=w, stderr=subprocess.PIPE)\nos.close(w)\nsys.exit(p.returncode)\n",
                bin,
                "--home",
                home_str,
                "inbox",
                "drain",
                flag,
                SESSION,
            ])
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(1),
            "binary inbox drain {flag} must exit 1 on EPIPE"
        );
        assert_eq!(
            drain_inbox(&target, Some(home_str)).unwrap(),
            vec!["survive-epipe"],
            "binary inbox drain {flag} must preserve queued messages on EPIPE"
        );
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn inbox_drain_zero_unlinked_returns_error_without_emitting_stdout() {
    let root = temp_dir("agentkit-drain-readonly");
    let home = root.join("home");
    let home_str = home.to_str().unwrap();
    let target = InboxTargetInput::RawOrOpaque(SESSION.to_string());

    post_inbox(
        &target,
        "stay-1",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    post_inbox(
        &target,
        "stay-2",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();

    let sdir = session_dir(&home, SESSION);
    // Make the inbox folder read-only (0500) so unlinking/renaming fails for all messages.
    fs::set_permissions(&sdir, fs::Permissions::from_mode(0o500)).unwrap();

    let raw_argv: Vec<String> = vec![
        "inbox".to_string(),
        "drain".to_string(),
        "--raw-framed".to_string(),
        SESSION.to_string(),
    ];
    let mut raw_out = Vec::new();
    let raw_rc = run_cli_with_io(
        &raw_argv,
        Some(home_str.to_string()),
        |_| String::new(),
        |chunk| {
            raw_out.extend_from_slice(chunk);
            true
        },
    );

    // Restore permissions before assertions so cleanup always succeeds.
    fs::set_permissions(&sdir, fs::Permissions::from_mode(0o700)).unwrap();

    assert_eq!(
        raw_rc, 1,
        "drain must exit 1 when zero messages can be removed"
    );
    let out_text = String::from_utf8_lossy(&raw_out);
    assert!(
        out_text.starts_with("error: "),
        "zero-unlinked drain must report an error instead of emitting un-unlinked frames, got: {out_text:?}"
    );
    assert_eq!(
        drain_inbox(&target, Some(home_str)).unwrap(),
        vec!["stay-1", "stay-2"],
        "messages must remain intact on disk when zero were removed"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn drain_inbox_with_emit_preserves_partial_fifo_prefix_and_rolls_back_on_write_failure() {
    let root = temp_dir("agentkit-drain-partial-emit");
    let home = root.join("home");
    let home_str = home.to_str().unwrap();
    let target = InboxTargetInput::RawOrOpaque(SESSION.to_string());

    // 1. Partial failure on 2nd of 3 messages emits strictly the 1-message FIFO prefix,
    // removes only message 1 from disk, and leaves messages 2 and 3 unread in order.
    let m1 = post_inbox(&target, "p1", Some(home_str), &PostInboxOptions::default()).unwrap();
    let m2 = post_inbox(&target, "p2", Some(home_str), &PostInboxOptions::default()).unwrap();
    let m3 = post_inbox(&target, "p3", Some(home_str), &PostInboxOptions::default()).unwrap();
    let mut emitted: Vec<String> = Vec::new();
    let stage_calls = AtomicUsize::new(0);
    let outcome = drain_inbox_with_emit_and_stage(
        &target,
        Some(home_str),
        |msgs| {
            emitted = msgs.to_vec();
            true
        },
        |from, to| {
            if stage_calls.fetch_add(1, Ordering::Relaxed) == 1 {
                return Err(io::Error::other("EIO"));
            }
            fs::rename(from, to)
        },
    )
    .unwrap();
    assert_eq!(outcome, DrainEmitOutcome::Emitted);
    assert_eq!(emitted, vec!["p1"]);
    assert!(!Path::new(&m1).exists());
    assert!(Path::new(&m2).exists());
    assert!(Path::new(&m3).exists());

    // 2. Partial stage followed by stdout write failure rolls back the staged prefix so nothing is lost.
    let stage_calls2 = AtomicUsize::new(0);
    let write_fail = drain_inbox_with_emit_and_stage(
        &target,
        Some(home_str),
        |_| false,
        |from, to| {
            if stage_calls2.fetch_add(1, Ordering::Relaxed) == 1 {
                return Err(io::Error::other("EIO"));
            }
            fs::rename(from, to)
        },
    )
    .unwrap();
    assert_eq!(write_fail, DrainEmitOutcome::WriteFailed);
    assert!(Path::new(&m2).exists());
    assert!(Path::new(&m3).exists());

    // 3. When 0 messages can be staged, returns Err without invoking emit.
    let mut called = false;
    assert!(drain_inbox_with_emit_and_stage(
        &target,
        Some(home_str),
        |_| {
            called = true;
            true
        },
        |_, _| Err(io::Error::other("EIO")),
    )
    .is_err());
    assert!(!called);
    assert_eq!(
        drain_inbox(&target, Some(home_str)).unwrap(),
        vec!["p2", "p3"]
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn orphaned_draining_files_are_restored_instead_of_deleted() {
    let root = temp_dir("agentkit-draining-restore");
    let home = root.join("home");
    let home_str = home.to_str().unwrap();
    let target = InboxTargetInput::RawOrOpaque(SESSION.to_string());
    let sdir = session_dir(&home, SESSION);

    // 1. Aborted drain during emit leaves .draining.* files; sweep_old_inbox restores them to .msg.
    let m1 = post_inbox(
        &target,
        "orphan-1",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let m2 = post_inbox(
        &target,
        "orphan-2",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let aborted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = drain_inbox_with_emit(&target, Some(home_str), |_| {
            panic!("simulated crash before emit completes");
        });
    }));
    assert!(aborted.is_err());
    assert!(!Path::new(&m1).exists());
    assert!(!Path::new(&m2).exists());
    assert!(entries(&sdir).iter().all(|e| e.starts_with(".draining.")));

    sweep_old_inbox(Some(home_str), || true).unwrap();
    assert!(
        Path::new(&m1).exists(),
        "sweep_old_inbox must restore orphaned .draining.* file m1"
    );
    assert!(
        Path::new(&m2).exists(),
        "sweep_old_inbox must restore orphaned .draining.* file m2"
    );
    assert_eq!(
        drain_inbox(&target, Some(home_str)).unwrap(),
        vec!["orphan-1", "orphan-2"]
    );

    // 2. T3 inbox with only an orphaned .draining.* preserves target.json under cleanup_if_empty
    // and is detected, restored, and delivered by sync_inbox.
    let t3_base = root.join("t3-base");
    fs::create_dir_all(&t3_base).unwrap();
    let t3_target = InboxTargetInput::T3 {
        thread_id: "th-orphan".to_string(),
        base_dir: Some(t3_base.to_str().unwrap().to_string()),
    };
    let t3_msg = post_inbox(
        &t3_target,
        "t3-orphan",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let t3_dir = Path::new(&t3_msg).parent().unwrap().to_path_buf();
    let t3_aborted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = drain_inbox_with_emit(&t3_target, Some(home_str), |_| {
            panic!("simulated T3 crash before emit completes");
        });
    }));
    assert!(t3_aborted.is_err());
    let paths = runner_paths(Some(home_str));
    assert!(
        !with_inbox_lock(&paths, 5_000, |lock| Ok(cleanup_if_empty(
            lock,
            t3_dir.to_str().unwrap()
        )))
        .unwrap(),
        "cleanup_if_empty must not delete metadata while .draining.* files exist"
    );
    assert!(
        t3_dir.join(TARGET_FILE).exists(),
        "target.json must remain intact while .draining.* files exist"
    );
    let t3_call = InboxCallTarget::Standard(t3_target.clone());
    assert!(
        inbox_target_has_work(
            &t3_call,
            &default_facts(),
            Some(InboxSlot::PostTool),
            Some(home_str)
        )
        .unwrap(),
        "inbox_target_has_work must detect orphaned .draining.* files"
    );
    let mut delivered = sync_inbox(
        &t3_call,
        &default_facts(),
        Some(claim_for(InboxSlot::PostTool, 10_000)),
        Some(home_str),
        || true,
        |_| {},
    )
    .unwrap()
    .expect("sync_inbox must restore and deliver orphaned .draining.* file");
    assert_eq!(strip_batch(&delivered.text), "t3-orphan");
    delivered.settle(true).unwrap();
    assert!(!t3_dir.exists());

    // 3. Direct drain_inbox recovers an orphaned .draining.* alongside a newly posted .msg in FIFO order.
    post_inbox(
        &target,
        "mix-1",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let mix_aborted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = drain_inbox_with_emit(&target, Some(home_str), |_| {
            panic!("simulated crash before second post");
        });
    }));
    assert!(mix_aborted.is_err());
    post_inbox(
        &target,
        "mix-2",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    assert_eq!(
        drain_inbox(&target, Some(home_str)).unwrap(),
        vec!["mix-1", "mix-2"]
    );

    // 4. Expired orphaned .draining.* file is removed rather than resurrected.
    let exp_dir = session_dir(&home, "expired-draining-sess");
    fs::create_dir_all(&exp_dir).unwrap();
    fs::set_permissions(&exp_dir, fs::Permissions::from_mode(0o700)).unwrap();
    let old_stamp = stamp(epoch_ms() - UNREAD_TTL_MS - 10_000);
    let old_msg = format!("{old_stamp}-000000-aaaaaaaaaaaa-none-none.msg");
    fs::write(
        exp_dir.join(format!(".draining.{old_msg}.99999")),
        "too-old",
    )
    .unwrap();
    sweep_old_inbox(Some(home_str), || true).unwrap();
    assert!(!exp_dir.exists());

    // 5. Symlink .draining.* is removed without restoring or touching its target.
    let sym_dir = session_dir(&home, "symlink-draining-sess");
    fs::create_dir_all(&sym_dir).unwrap();
    fs::set_permissions(&sym_dir, fs::Permissions::from_mode(0o700)).unwrap();
    let secret = root.join("draining-secret.txt");
    fs::write(&secret, "top-secret").unwrap();
    let fresh_msg = format!("{}-000000-bbbbbbbbbbbb-none-none.msg", stamp(epoch_ms()));
    symlink(
        &secret,
        sym_dir.join(format!(".draining.{fresh_msg}.99999")),
    )
    .unwrap();
    sweep_old_inbox(Some(home_str), || true).unwrap();
    assert!(!sym_dir.exists());
    assert_eq!(fs::read_to_string(&secret).unwrap(), "top-secret");

    // 6. Duplicate .draining.* when the original .msg already exists removes only the duplicate.
    let orig_path = post_inbox(
        &target,
        "keep-orig",
        Some(home_str),
        &PostInboxOptions::default(),
    )
    .unwrap();
    let orig_name = Path::new(&orig_path).file_name().unwrap().to_str().unwrap();
    fs::write(
        sdir.join(format!(".draining.{orig_name}.99999")),
        "stale-dup",
    )
    .unwrap();
    sweep_old_inbox(Some(home_str), || true).unwrap();
    assert_eq!(entries(&sdir), vec![orig_name.to_string()]);
    assert_eq!(
        drain_inbox(&target, Some(home_str)).unwrap(),
        vec!["keep-orig"]
    );

    // 7. wake-scan restores an orphaned .draining.* T3 wake message and dispatches its due wake.
    let wake_target = InboxTargetInput::T3 {
        thread_id: "th-wake-orphan".to_string(),
        base_dir: Some(t3_base.to_str().unwrap().to_string()),
    };
    let wake_msg = post_inbox(
        &wake_target,
        "wake-me",
        Some(home_str),
        &PostInboxOptions {
            wake_after_seconds: Some(0.0),
            ..Default::default()
        },
    )
    .unwrap();
    let wake_aborted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = drain_inbox_with_emit(&wake_target, Some(home_str), |_| {
            panic!("simulated wake crash before emit completes");
        });
    }));
    assert!(wake_aborted.is_err());
    assert!(!Path::new(&wake_msg).exists());
    let mut woken = Vec::new();
    let report = scan_inbox_wakes_with(
        &WakeScanOptions {
            home_folder: Some(home_str.to_string()),
            ..Default::default()
        },
        epoch_ms,
        |tgt, _prompt, _opts| {
            let InboxTargetInput::T3 {
                thread_id,
                base_dir,
            } = tgt
            else {
                panic!("expected T3 wake target");
            };
            woken.push(thread_id.clone());
            Ok(ResumeResult::Resumed {
                route: "t3",
                t3: T3SessionRef {
                    thread_id: thread_id.clone(),
                    base_dir: base_dir.clone().unwrap_or_default(),
                },
                delivery: "started".to_string(),
                run_id: "run-1".to_string(),
            })
        },
    )
    .unwrap();
    assert_eq!(report.wakes_dispatched, 1);
    assert_eq!(report.cleaned, 0);
    assert_eq!(woken, vec!["th-wake-orphan"]);
    assert!(Path::new(&wake_msg).exists());
    assert_eq!(
        drain_inbox(&wake_target, Some(home_str)).unwrap(),
        vec!["wake-me"]
    );

    let _ = fs::remove_dir_all(&root);
}
