mod common;

use agentkit_hooks_runner::inbox::{
    classify_entries, folder_needs_sweep, stamp, sweep_old_inbox, sweep_plan, Ledger, SweepAction,
    DELIVERED_MAX_AGE_MS, FLIGHT, LEDGER, MAX_INBOX_RETRIES, TARGET_FILE, UNREAD_TTL_MS, WAKE_FILE,
};
use agentkit_hooks_runner::shapes::{
    epoch_ms, path_join, read_state_file, runner_paths, write_atomic, write_state_file,
};
use agentkit_hooks_runner::wake::{due_wake, scan_inbox_wakes_with, WakeScanOptions, WakeState};
use common::{mode_bits, session_dir, temp_dir};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::{Arc, Barrier};

#[test]
fn stray_file_in_inbox_folder_does_not_trigger_sweep_or_sqlite() {
    let now_ms = epoch_ms();
    assert!(
        !folder_needs_sweep(&["stray.txt".to_string()], now_ms),
        "D13: stray-only folder must not request a sweep"
    );

    let root = temp_dir("agentkit-d13-stray");
    let home = root.join("home");
    let home_str = home.to_str().unwrap();
    let sdir = session_dir(&home, "stray-only-session");
    fs::create_dir_all(&sdir).unwrap();
    fs::set_permissions(
        home.join(".agentkit/state"),
        fs::Permissions::from_mode(0o700),
    )
    .unwrap();
    fs::set_permissions(
        home.join(".agentkit/state/inbox"),
        fs::Permissions::from_mode(0o700),
    )
    .unwrap();
    fs::set_permissions(&sdir, fs::Permissions::from_mode(0o700)).unwrap();
    fs::write(sdir.join("stray.txt"), "unrelated").unwrap();

    // 1. sweep_old_inbox must not request permission or open inbox.lock.
    let mut permitted_calls = 0usize;
    sweep_old_inbox(Some(home_str), || {
        permitted_calls += 1;
        true
    })
    .unwrap();
    assert_eq!(
        permitted_calls, 0,
        "D13: sweep_old_inbox must not open SQLite for a stray-only folder"
    );
    assert!(
        !home.join(".agentkit/state/inbox.lock").exists(),
        "D13: inbox.lock must not be created for a stray-only folder"
    );

    // 2. wake-scan idle tick must open zero SQLite files when only a stray file exists.
    let rep = scan_inbox_wakes_with(
        &WakeScanOptions {
            home_folder: Some(home_str.to_string()),
            ..Default::default()
        },
        || now_ms,
        |_, _, _| unreachable!("must not wake stray-only folder"),
    )
    .unwrap();
    assert_eq!(rep.scanned, 1);
    assert_eq!(rep.wakes_dispatched, 0);
    assert!(
        !home.join(".agentkit/state/wake-scan.lock").exists(),
        "D13: wake-scan must not open wake-scan.lock for a stray-only folder"
    );
    assert!(
        !home.join(".agentkit/state/inbox.lock").exists(),
        "D13: wake-scan must not open inbox.lock for a stray-only folder"
    );

    // 3. A stray file alongside orphan metadata sweeps metadata once, then goes idle on tick 2.
    fs::write(sdir.join(TARGET_FILE), "{}").unwrap();
    let mut tick1_calls = 0usize;
    sweep_old_inbox(Some(home_str), || {
        tick1_calls += 1;
        true
    })
    .unwrap();
    assert_eq!(
        tick1_calls, 1,
        "first sweep should remove orphan target.json"
    );
    assert!(!sdir.join(TARGET_FILE).exists());
    assert!(sdir.join("stray.txt").exists());

    let mut tick2_calls = 0usize;
    sweep_old_inbox(Some(home_str), || {
        tick2_calls += 1;
        true
    })
    .unwrap();
    assert_eq!(
        tick2_calls, 0,
        "D13: second sweep must be a no-op once only stray.txt remains"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn write_state_file_avoids_pid_only_temp_collision_and_concurrent_race() {
    let root = temp_dir("agentkit-d14-atomic");
    let home = root.join("home");
    let paths = runner_paths(Some(home.to_str().unwrap()));

    // 1. Pre-existing directory at the old predictable `<file>.<pid>.tmp` path must not block writes.
    let target = path_join(&paths.state_dir, "cursor.json");
    fs::create_dir_all(format!("{target}.{}.tmp", std::process::id())).unwrap();
    fs::set_permissions(&paths.state_dir, fs::Permissions::from_mode(0o700)).unwrap();
    write_state_file(&paths, &target, r#"{"step":42}"#).expect(
        "D14: write_state_file must use a random suffix instead of predictable <file>.<pid>.tmp",
    );
    assert_eq!(
        read_state_file(&paths, &target).unwrap().as_deref(),
        Some(r#"{"step":42}"#)
    );
    assert_eq!(mode_bits(Path::new(&target)), 0o600);

    // 2. Direct write_atomic enforces state_dir containment and leaves no temp files behind.
    let outside = root.join("outside.txt");
    assert!(write_atomic(&paths, outside.to_str().unwrap(), b"no", 0o600).is_err());
    let bin_file = path_join(&paths.state_dir, "nested/raw.bin");
    write_atomic(&paths, &bin_file, &[0u8, 1, 2, 255], 0o600).unwrap();
    assert_eq!(fs::read(&bin_file).unwrap(), vec![0u8, 1, 2, 255]);
    assert_eq!(mode_bits(Path::new(&bin_file)), 0o600);
    let nested_entries: Vec<String> = fs::read_dir(Path::new(&bin_file).parent().unwrap())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(nested_entries, vec!["raw.bin"]);

    // 3. Concurrent same-process threads writing the same state file must all succeed cleanly.
    let shared = path_join(&paths.state_dir, "shared.json");
    let thread_count = 8usize;
    let iters = 40usize;
    let barrier = Arc::new(Barrier::new(thread_count));
    let mut handles = Vec::with_capacity(thread_count);
    for tid in 0..thread_count {
        let p = paths.clone();
        let file = shared.clone();
        let b = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            b.wait();
            for i in 0..iters {
                let payload = format!(r#"{{"tid":{tid},"iter":{i}}}"#);
                write_state_file(&p, &file, &payload)?;
            }
            Ok::<(), String>(())
        }));
    }
    for h in handles {
        h.join()
            .unwrap()
            .expect("D14: concurrent same-process write_state_file calls must not collide");
    }
    let final_raw = read_state_file(&paths, &shared).unwrap().unwrap();
    let parsed: serde_json::Value =
        serde_json::from_str(&final_raw).expect("final file must be valid JSON");
    assert!(parsed.get("tid").is_some() && parsed.get("iter").is_some());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn sweep_plan_matches_folder_needs_sweep_and_handles_all_entry_kinds() {
    let now = 2_000_000_000_000i64;
    let live_msg = format!("{}-000001-aaaaaaaaaaaa-none-none.msg", stamp(now - 1_000));
    let expired_msg = format!(
        "{}-000001-bbbbbbbbbbbb-none-none.msg",
        stamp(now - UNREAD_TTL_MS - 1)
    );
    let fresh_delivered = format!("delivered-{}-a.txt", stamp(now - 1_000));
    let expired_delivered = format!("delivered-{}-b.txt", stamp(now - DELIVERED_MAX_AGE_MS - 1));
    let orig_legacy = format!("{}-000001-cccccccccccc.msg", stamp(now - 120_000));
    let fresh_claim = format!(".claiming.{}-{orig_legacy}.1.aa", stamp(now - 1_000));
    let stale_claim = format!(".claiming.{}-{orig_legacy}.1.aa", stamp(now - 120_000));

    let plan_for = |names: &[&str]| {
        let owned: Vec<String> = names.iter().map(|s| (*s).to_string()).collect();
        let entries = classify_entries(&owned);
        let plan_non_empty = !sweep_plan(&entries, now).is_empty();
        assert_eq!(folder_needs_sweep(&owned, now), plan_non_empty);
        sweep_plan(&entries, now).len()
    };

    // Empty folder -> RemoveEmptyDir.
    let empty: Vec<String> = Vec::new();
    assert_eq!(
        sweep_plan(&classify_entries(&empty), now),
        vec![SweepAction::RemoveEmptyDir]
    );
    assert!(folder_needs_sweep(&empty, now));

    // Idle cases (zero actions).
    assert_eq!(plan_for(&["stray.txt"]), 0);
    assert_eq!(plan_for(&[&fresh_delivered]), 0);
    assert_eq!(plan_for(&[&fresh_delivered, "stray.txt"]), 0);
    assert_eq!(plan_for(&[&live_msg, FLIGHT, TARGET_FILE, "stray.txt"]), 0);
    assert_eq!(plan_for(&[&fresh_claim, TARGET_FILE]), 0);

    // Expired delivered + stray removes only the delivered file (no RemoveEmptyDir).
    let exp_del_stray = vec![expired_delivered.clone(), "stray.txt".to_string()];
    assert_eq!(
        sweep_plan(&classify_entries(&exp_del_stray), now),
        vec![SweepAction::RemoveFile(expired_delivered.as_str())]
    );

    // Expired message + metadata removes message, metadata, and empty dir.
    let exp_msg_meta = vec![
        expired_msg.clone(),
        TARGET_FILE.to_string(),
        LEDGER.to_string(),
        WAKE_FILE.to_string(),
    ];
    assert_eq!(
        sweep_plan(&classify_entries(&exp_msg_meta), now),
        vec![
            SweepAction::RemoveExpiredMessage(expired_msg.as_str()),
            SweepAction::RemoveMetadata(TARGET_FILE),
            SweepAction::RemoveMetadata(LEDGER),
            SweepAction::RemoveMetadata(WAKE_FILE),
            SweepAction::RemoveEmptyDir,
        ]
    );

    // Orphan flight without a live message schedules reconciliation.
    let orphan_flight = vec![FLIGHT.to_string()];
    assert_eq!(
        sweep_plan(&classify_entries(&orphan_flight), now),
        vec![SweepAction::ReconcileOrphanFlight]
    );

    // Stale legacy claim restores without removing target.json or the directory.
    let stale_claim_files = vec![stale_claim.clone(), TARGET_FILE.to_string()];
    assert_eq!(
        sweep_plan(&classify_entries(&stale_claim_files), now),
        vec![SweepAction::RestoreLegacyClaim {
            name: stale_claim.as_str(),
            original: orig_legacy.as_str(),
        }]
    );
}

#[test]
fn due_wake_evaluates_future_exhausted_uncovered_and_backoff_consistently() {
    let now = 2_000_000_000_000i64;
    let m_due_early = format!(
        "{}-000001-aaaaaaaaaaaa-none-{}.msg",
        stamp(now - 20_000),
        stamp(now - 5_000)
    );
    let m_due_late = format!(
        "{}-000002-bbbbbbbbbbbb-none-{}.msg",
        stamp(now - 10_000),
        stamp(now - 1_000)
    );
    let m_future = format!(
        "{}-000003-cccccccccccc-none-{}.msg",
        stamp(now - 5_000),
        stamp(now + 60_000)
    );

    // Future-only -> None.
    let future_only = vec![m_future.clone()];
    assert_eq!(
        due_wake(&classify_entries(&future_only), None, None, now),
        None
    );

    // Exhausted in ledger -> None.
    let exhausted_files = vec![m_due_early.clone()];
    let mut failures = BTreeMap::new();
    failures.insert(m_due_early.clone(), MAX_INBOX_RETRIES);
    let exhausted_ledger = Ledger {
        last_failed_batch: Some("b1".to_string()),
        failures,
        stop_guard: None,
    };
    assert_eq!(
        due_wake(
            &classify_entries(&exhausted_files),
            Some(&exhausted_ledger),
            None,
            now
        ),
        None
    );

    // Uncovered message alongside covered message resets prior_attempts to 0 and picks min uncovered due time.
    let mixed = vec![m_due_late.clone(), m_due_early.clone(), m_future];
    let wake_covered_early = WakeState {
        covered_due: vec![m_due_early.clone()],
        attempts: 3,
        next_attempt_at_ms: None,
        last_reason: "deleted".to_string(),
    };
    let due = due_wake(
        &classify_entries(&mixed),
        None,
        Some(&wake_covered_early),
        now,
    )
    .expect("uncovered m_due_late must wake");
    assert_eq!(
        due.due_eligible,
        vec![m_due_early.clone(), m_due_late.clone()]
    );
    assert_eq!(due.priority_ms, now - 1_000);
    assert_eq!(due.prior_attempts, 0);

    // All covered: waits until next_attempt_at_ms, then preserves prior_attempts.
    let wake_backoff = WakeState {
        covered_due: vec![m_due_early.clone(), m_due_late.clone()],
        attempts: 2,
        next_attempt_at_ms: Some(now + 500),
        last_reason: "live_run".to_string(),
    };
    assert_eq!(
        due_wake(&classify_entries(&mixed), None, Some(&wake_backoff), now),
        None
    );
    let retry_due = due_wake(
        &classify_entries(&mixed),
        None,
        Some(&wake_backoff),
        now + 500,
    )
    .expect("backoff elapsed must wake");
    assert_eq!(retry_due.priority_ms, now + 500);
    assert_eq!(retry_due.prior_attempts, 2);

    // Terminal wake (next_attempt_at_ms = None) covering all due -> None.
    let wake_terminal = WakeState {
        covered_due: vec![m_due_early, m_due_late],
        attempts: 1,
        next_attempt_at_ms: None,
        last_reason: "deleted".to_string(),
    };
    assert_eq!(
        due_wake(&classify_entries(&mixed), None, Some(&wake_terminal), now),
        None
    );
}
