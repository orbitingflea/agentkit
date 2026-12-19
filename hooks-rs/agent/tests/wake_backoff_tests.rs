mod common;

use agentkit_hooks_runner::inbox::{
    post_inbox, InboxTargetInput, PostInboxOptions, MAX_INBOX_RETRIES,
};
use agentkit_hooks_runner::resume::{ResumeResult, T3SessionRef};
use agentkit_hooks_runner::shapes::epoch_ms;
use agentkit_hooks_runner::wake::{
    scan_inbox_wakes_with, WakeScanOptions, BACKOFF_MS, MAX_SETTLED_WAKE_ATTEMPTS,
    MAX_WAKE_ATTEMPTS, SETTLED_BACKOFF_MS,
};
use common::{read_wake, t3_dir, temp_dir};
use serde_json::json;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[test]
fn wake_scan_idle_empty_future_and_exhausted_open_zero_sqlite() {
    let root = temp_dir("agentkit-wake-idle");
    let t3_base = temp_dir("agentkit-wake-idle-base");
    let base_str = t3_base.to_str().unwrap();

    // 1. Empty home opens zero SQLite files.
    let empty_home = root.join("empty");
    fs::create_dir_all(&empty_home).unwrap();
    let empty_rep = scan_inbox_wakes_with(
        &WakeScanOptions {
            home_folder: Some(empty_home.to_str().unwrap().to_string()),
            ..Default::default()
        },
        epoch_ms,
        |_, _, _| unreachable!("must not wake empty home"),
    )
    .unwrap();
    assert_eq!(empty_rep.scanned, 0);
    assert_eq!(empty_rep.wakes_dispatched, 0);
    assert!(!empty_home.join(".agentkit/state/wake-scan.lock").exists());
    assert!(!empty_home.join(".agentkit/state/inbox.lock").exists());

    // 2. Future-only & retry-exhausted idle ticks open zero SQLite files (no wake-scan.lock).
    let future_home = root.join("future");
    let future_str = future_home.to_str().unwrap();
    post_inbox(
        &InboxTargetInput::T3 {
            thread_id: "th-future".to_string(),
            base_dir: Some(base_str.to_string()),
        },
        "later",
        Some(future_str),
        &PostInboxOptions {
            wake_after_seconds: Some(3600.0),
            ..Default::default()
        },
    )
    .unwrap();
    fs::write(future_home.join(".agentkit/state/wake-maintenance"), "").unwrap();
    let fut_rep = scan_inbox_wakes_with(
        &WakeScanOptions {
            home_folder: Some(future_str.to_string()),
            ..Default::default()
        },
        epoch_ms,
        |_, _, _| unreachable!("must not wake future-only message"),
    )
    .unwrap();
    assert_eq!(fut_rep.scanned, 1);
    assert_eq!(fut_rep.wakes_dispatched, 0);
    assert!(!future_home.join(".agentkit/state/wake-scan.lock").exists());

    // Exhausted ledger idle tick opens zero SQLite files even with due wake.json.
    let exh_home = root.join("exhausted");
    let exh_str = exh_home.to_str().unwrap();
    let posted_exh = post_inbox(
        &InboxTargetInput::T3 {
            thread_id: "th-exh".to_string(),
            base_dir: Some(base_str.to_string()),
        },
        "stuck",
        Some(exh_str),
        &PostInboxOptions {
            wake_after_seconds: Some(0.0),
            ..Default::default()
        },
    )
    .unwrap();
    let exh_dir = t3_dir(&exh_home, base_str, "th-exh");
    let msg_name = Path::new(&posted_exh)
        .file_name()
        .unwrap()
        .to_str()
        .unwrap();
    fs::write(
        exh_dir.join("ledger.json"),
        json!({"lastFailedBatch": "b1", "failures": {msg_name: MAX_INBOX_RETRIES}, "stopGuard": null}).to_string(),
    )
    .unwrap();
    fs::write(
        exh_dir.join("wake.json"),
        json!({"coveredDue": [msg_name], "attempts": 1, "nextAttemptAtMs": 1, "lastReason": "live_run"}).to_string(),
    )
    .unwrap();
    fs::write(exh_home.join(".agentkit/state/wake-maintenance"), "").unwrap();
    let exh_rep = scan_inbox_wakes_with(
        &WakeScanOptions {
            home_folder: Some(exh_str.to_string()),
            ..Default::default()
        },
        || epoch_ms() + 2000,
        |_, _, _| unreachable!("exhausted message must not wake"),
    )
    .unwrap();
    assert_eq!(exh_rep.scanned, 1);
    assert_eq!(exh_rep.wakes_dispatched, 0);
    assert!(!exh_home.join(".agentkit/state/wake-scan.lock").exists());

    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&t3_base);
}

#[test]
fn wake_scan_out_of_order_due_messages() {
    let root = temp_dir("agentkit-wake-ooo");
    let t3_base = temp_dir("agentkit-wake-ooo-base");
    let base_str = t3_base.to_str().unwrap();

    // Out-of-order due messages (M1 later-due wakes even after M2 hit terminal deleted).
    let ooo_home = root.join("ooo");
    let ooo_str = ooo_home.to_str().unwrap();
    let base_ms = epoch_ms();
    post_inbox(
        &InboxTargetInput::T3 {
            thread_id: "th-ooo".to_string(),
            base_dir: Some(base_str.to_string()),
        },
        "M1",
        Some(ooo_str),
        &PostInboxOptions {
            wake_after_seconds: Some(3600.0),
            ..Default::default()
        },
    )
    .unwrap();
    post_inbox(
        &InboxTargetInput::T3 {
            thread_id: "th-ooo".to_string(),
            base_dir: Some(base_str.to_string()),
        },
        "M2",
        Some(ooo_str),
        &PostInboxOptions {
            wake_after_seconds: Some(10.0),
            ..Default::default()
        },
    )
    .unwrap();
    let mut calls = 0usize;
    let ooo_opts = WakeScanOptions {
        home_folder: Some(ooo_str.to_string()),
        ..Default::default()
    };
    scan_inbox_wakes_with(
        &ooo_opts,
        || base_ms + 20_000,
        |_, _, _| {
            calls += 1;
            Ok(ResumeResult::Skipped {
                route: "t3",
                t3: T3SessionRef {
                    thread_id: "th-ooo".to_string(),
                    base_dir: base_str.to_string(),
                },
                reason: "deleted".to_string(),
            })
        },
    )
    .unwrap();
    assert_eq!(calls, 1);
    let ooo_dir = t3_dir(&ooo_home, base_str, "th-ooo");
    let ws1 = read_wake(&ooo_dir).unwrap();
    assert_eq!(ws1.attempts, 1);
    assert_eq!(ws1.next_attempt_at_ms, None);
    assert_eq!(ws1.last_reason, "deleted");

    // Repeat at +30s: still covered, does not wake.
    scan_inbox_wakes_with(
        &ooo_opts,
        || base_ms + 30_000,
        |_, _, _| {
            calls += 1;
            unreachable!()
        },
    )
    .unwrap();
    assert_eq!(calls, 1);

    // At +3610s, M1 becomes due -> uncovered -> resets attempts and wakes!
    scan_inbox_wakes_with(
        &ooo_opts,
        || base_ms + 3_610_000,
        |_, _, _| {
            calls += 1;
            Ok(ResumeResult::Resumed {
                route: "t3",
                t3: T3SessionRef {
                    thread_id: "th-ooo".to_string(),
                    base_dir: base_str.to_string(),
                },
                delivery: "started".to_string(),
                run_id: "r-m1".to_string(),
            })
        },
    )
    .unwrap();
    assert_eq!(calls, 2);
    let ws2 = read_wake(&ooo_dir).unwrap();
    assert_eq!(ws2.attempts, 1);
    assert_eq!(ws2.covered_due.len(), 2);

    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&t3_base);
}

#[test]
fn wake_scan_settled_backoff_schedule() {
    let root = temp_dir("agentkit-wake-settled");
    let t3_base = temp_dir("agentkit-wake-settled-base");
    let base_str = t3_base.to_str().unwrap();

    // Settled backoff [15m, 1h, 6h] across 4 attempts, then stops.
    assert_eq!(SETTLED_BACKOFF_MS, [900_000, 3_600_000, 21_600_000]);
    assert_eq!(MAX_SETTLED_WAKE_ATTEMPTS, 4);
    let set_home = root.join("settled");
    let set_str = set_home.to_str().unwrap();
    post_inbox(
        &InboxTargetInput::T3 {
            thread_id: "th-set".to_string(),
            base_dir: Some(base_str.to_string()),
        },
        "check",
        Some(set_str),
        &PostInboxOptions {
            wake_after_seconds: Some(0.0),
            ..Default::default()
        },
    )
    .unwrap();
    let set_dir = t3_dir(&set_home, base_str, "th-set");
    let set_opts = WakeScanOptions {
        home_folder: Some(set_str.to_string()),
        ..Default::default()
    };
    let mut clock = epoch_ms() + 1000;
    let mut set_calls = 0usize;
    let mut observed: Vec<Option<i64>> = Vec::new();
    for i in 0..4 {
        let before = clock;
        scan_inbox_wakes_with(
            &set_opts,
            || clock,
            |_, _, _| {
                set_calls += 1;
                Ok(ResumeResult::Skipped {
                    route: "t3",
                    t3: T3SessionRef {
                        thread_id: "th-set".to_string(),
                        base_dir: base_str.to_string(),
                    },
                    reason: "settled".to_string(),
                })
            },
        )
        .unwrap();
        let w = read_wake(&set_dir).unwrap();
        observed.push(w.next_attempt_at_ms.map(|n| n - before));
        if let Some(next_at) = w.next_attempt_at_ms {
            clock = next_at - 1;
            scan_inbox_wakes_with(
                &set_opts,
                || clock,
                |_, _, _| {
                    set_calls += 1;
                    unreachable!()
                },
            )
            .unwrap();
            assert_eq!(set_calls, i + 1);
            clock = next_at;
        }
    }
    assert_eq!(set_calls, 4);
    assert_eq!(
        observed,
        vec![Some(900_000), Some(3_600_000), Some(21_600_000), None]
    );
    clock += 100_000_000;
    scan_inbox_wakes_with(
        &set_opts,
        || clock,
        |_, _, _| {
            set_calls += 1;
            unreachable!()
        },
    )
    .unwrap();
    assert_eq!(set_calls, 4);

    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&t3_base);
}

#[test]
fn wake_scan_transient_and_terminal_attempt_limits() {
    let root = temp_dir("agentkit-wake-limits");
    let t3_base = temp_dir("agentkit-wake-limits-base");
    let base_str = t3_base.to_str().unwrap();

    // Transient cap 10 attempts + terminal failure cap 1.
    assert_eq!(MAX_WAKE_ATTEMPTS, 10);
    assert_eq!(BACKOFF_MS.len(), 9);
    let lim_home = root.join("limits");
    let lim_str = lim_home.to_str().unwrap();
    for tid in ["th-busy", "th-gone"] {
        post_inbox(
            &InboxTargetInput::T3 {
                thread_id: tid.to_string(),
                base_dir: Some(base_str.to_string()),
            },
            tid,
            Some(lim_str),
            &PostInboxOptions {
                wake_after_seconds: Some(0.0),
                ..Default::default()
            },
        )
        .unwrap();
    }
    let lim_opts = WakeScanOptions {
        home_folder: Some(lim_str.to_string()),
        ..Default::default()
    };
    let mut lim_clock = epoch_ms() + 1000;
    let mut counts: HashMap<String, usize> = HashMap::new();
    for _ in 0..12 {
        scan_inbox_wakes_with(
            &lim_opts,
            || lim_clock,
            |target, _, _| {
                let id = match target {
                    InboxTargetInput::T3 { thread_id, .. } => thread_id.clone(),
                    _ => String::new(),
                };
                *counts.entry(id.clone()).or_insert(0) += 1;
                if id == "th-gone" {
                    Ok(ResumeResult::Failed {
                        route: "t3",
                        t3: T3SessionRef {
                            thread_id: id,
                            base_dir: base_str.to_string(),
                        },
                        reason: "thread_not_found".to_string(),
                        terminal: Some(true),
                    })
                } else {
                    Ok(ResumeResult::Skipped {
                        route: "t3",
                        t3: T3SessionRef {
                            thread_id: id,
                            base_dir: base_str.to_string(),
                        },
                        reason: "live_run".to_string(),
                    })
                }
            },
        )
        .unwrap();
        lim_clock += 3_600_001;
    }
    assert_eq!(counts.get("th-gone"), Some(&1));
    assert_eq!(counts.get("th-busy"), Some(&10));
    assert_eq!(
        read_wake(&t3_dir(&lim_home, base_str, "th-busy"))
            .unwrap()
            .next_attempt_at_ms,
        None
    );
    assert_eq!(
        read_wake(&t3_dir(&lim_home, base_str, "th-gone"))
            .unwrap()
            .next_attempt_at_ms,
        None
    );

    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&t3_base);
}
