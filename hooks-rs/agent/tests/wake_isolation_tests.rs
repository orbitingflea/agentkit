mod common;

use agentkit_hooks_runner::inbox::{drain_inbox, post_inbox, InboxTargetInput, PostInboxOptions};
use agentkit_hooks_runner::resume::{ResumeResult, T3SessionRef};
use agentkit_hooks_runner::shapes::epoch_ms;
use agentkit_hooks_runner::wake::{scan_inbox_wakes_with, WakeScanOptions};
use common::{make_stub_t3, read_wake, t3_dir, temp_dir};
use rusqlite::Connection;
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};

#[test]
fn wake_scan_tampered_target_refused() {
    let root = temp_dir("agentkit-wake-tamper");
    let t3_base = temp_dir("agentkit-wake-tamper-base");
    let base_str = t3_base.to_str().unwrap();

    // Tampered target.json refused -> target_mismatch.
    let tamp_home = root.join("tamper");
    let tamp_str = tamp_home.to_str().unwrap();
    post_inbox(
        &InboxTargetInput::T3 {
            thread_id: "th-real".to_string(),
            base_dir: Some(base_str.to_string()),
        },
        "hi",
        Some(tamp_str),
        &PostInboxOptions {
            wake_after_seconds: Some(0.0),
            ..Default::default()
        },
    )
    .unwrap();
    let tamp_dir = t3_dir(&tamp_home, base_str, "th-real");
    fs::write(
        tamp_dir.join("target.json"),
        json!({"kind": "t3", "base_dir": base_str, "thread_id": "th-spoofed"}).to_string(),
    )
    .unwrap();
    scan_inbox_wakes_with(
        &WakeScanOptions {
            home_folder: Some(tamp_str.to_string()),
            ..Default::default()
        },
        || epoch_ms() + 1000,
        |_, _, _| unreachable!("tampered target must not wake"),
    )
    .unwrap();
    let tw = read_wake(&tamp_dir).unwrap();
    assert_eq!(tw.next_attempt_at_ms, None);
    assert_eq!(tw.last_reason, "target_mismatch");

    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&t3_base);
}

#[test]
fn wake_scan_phase_b_drain_race_and_fairness() {
    let root = temp_dir("agentkit-wake-race");
    let t3_base = temp_dir("agentkit-wake-race-base");
    let base_str = t3_base.to_str().unwrap();

    // Phase B drain race + earliest-due fairness with max_wakes=2.
    let race_home = root.join("race");
    let race_str = race_home.to_str().unwrap();
    post_inbox(
        &InboxTargetInput::T3 {
            thread_id: "th-drain".to_string(),
            base_dir: Some(base_str.to_string()),
        },
        "drained during wake",
        Some(race_str),
        &PostInboxOptions {
            wake_after_seconds: Some(0.0),
            ..Default::default()
        },
    )
    .unwrap();
    let drain_dir = t3_dir(&race_home, base_str, "th-drain");
    scan_inbox_wakes_with(
        &WakeScanOptions {
            home_folder: Some(race_str.to_string()),
            ..Default::default()
        },
        || epoch_ms() + 1000,
        |_, _, _| {
            let got = drain_inbox(
                &InboxTargetInput::T3 {
                    thread_id: "th-drain".to_string(),
                    base_dir: Some(base_str.to_string()),
                },
                Some(race_str),
            )
            .unwrap();
            assert_eq!(got, vec!["drained during wake"]);
            Ok(ResumeResult::Resumed {
                route: "t3",
                t3: T3SessionRef {
                    thread_id: "th-drain".to_string(),
                    base_dir: base_str.to_string(),
                },
                delivery: "started".to_string(),
                run_id: "r-ok".to_string(),
            })
        },
    )
    .unwrap();
    assert!(!drain_dir.exists());

    let t0 = epoch_ms();
    for (tid, delay) in [("th-c", 30.0), ("th-a", 10.0), ("th-b", 20.0)] {
        post_inbox(
            &InboxTargetInput::T3 {
                thread_id: tid.to_string(),
                base_dir: Some(base_str.to_string()),
            },
            tid,
            Some(race_str),
            &PostInboxOptions {
                wake_after_seconds: Some(delay),
                ..Default::default()
            },
        )
        .unwrap();
    }
    let mut order = Vec::new();
    for at in [t0 + 40_000, t0 + 45_000] {
        scan_inbox_wakes_with(
            &WakeScanOptions {
                home_folder: Some(race_str.to_string()),
                max_wakes: Some(2),
                ..Default::default()
            },
            || at,
            |target, _, _| {
                let id = match target {
                    InboxTargetInput::T3 { thread_id, .. } => thread_id.clone(),
                    _ => String::new(),
                };
                order.push(id.clone());
                Ok(ResumeResult::Skipped {
                    route: "t3",
                    t3: T3SessionRef {
                        thread_id: id,
                        base_dir: base_str.to_string(),
                    },
                    reason: "live_run".to_string(),
                })
            },
        )
        .unwrap();
    }
    assert_eq!(order, vec!["th-a", "th-b", "th-c"]);

    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&t3_base);
}

#[test]
fn wake_scan_overlap_skip_error_isolation_and_dedup_pruning() {
    let root = temp_dir("agentkit-wake-iso");
    let t3_base = temp_dir("agentkit-wake-iso-base");
    let base_str = t3_base.to_str().unwrap();

    // Overlap skip via wake-scan.lock + per-folder Phase B error isolation + dedup pruning.
    let iso_home = root.join("isolate");
    let iso_str = iso_home.to_str().unwrap();
    let iso_t0 = epoch_ms();
    post_inbox(
        &InboxTargetInput::T3 {
            thread_id: "th-broken".to_string(),
            base_dir: Some(base_str.to_string()),
        },
        "broken",
        Some(iso_str),
        &PostInboxOptions {
            wake_after_seconds: Some(0.0),
            idempotency_key: Some("k-expire-me".to_string()),
            ..Default::default()
        },
    )
    .unwrap();
    post_inbox(
        &InboxTargetInput::T3 {
            thread_id: "th-healthy".to_string(),
            base_dir: Some(base_str.to_string()),
        },
        "healthy",
        Some(iso_str),
        &PostInboxOptions {
            wake_after_seconds: Some(1.0),
            ..Default::default()
        },
    )
    .unwrap();
    let lock_file = iso_home.join(".agentkit/state/inbox.lock");
    {
        let conn = Connection::open(&lock_file).unwrap();
        conn.execute_batch("UPDATE dedup_keys SET expires_at_ms = 1")
            .unwrap();
    }

    // Hold wake-scan.lock in a subprocess to verify skipped_overlap = true.
    let scan_lock = iso_home.join(".agentkit/state/wake-scan.lock");
    let mut holder = Command::new("python3")
        .args([
            "-c",
            "import sqlite3, sys, time; c=sqlite3.connect(sys.argv[1], isolation_level=None); c.execute('BEGIN IMMEDIATE'); print('locked', flush=True); time.sleep(30)",
            scan_lock.to_str().unwrap(),
        ])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let mut line = String::new();
        let mut reader = BufReader::new(holder.stdout.take().unwrap());
        reader.read_line(&mut line).unwrap();
        assert!(line.contains("locked"));
    }
    let ov_rep = scan_inbox_wakes_with(
        &WakeScanOptions {
            home_folder: Some(iso_str.to_string()),
            ..Default::default()
        },
        || iso_t0 + 10_000,
        |_, _, _| unreachable!(),
    )
    .unwrap();
    assert!(ov_rep.skipped_overlap);
    let _ = holder.kill();
    let _ = holder.wait();

    // Now run without overlap: broken folder errors in Phase B, healthy wakes, maintenance prunes dedup_keys!
    let mut woken = Vec::new();
    let iso_rep = scan_inbox_wakes_with(
        &WakeScanOptions {
            home_folder: Some(iso_str.to_string()),
            ..Default::default()
        },
        || iso_t0 + 10_000,
        |target, _, _| {
            let id = match target {
                InboxTargetInput::T3 { thread_id, .. } => thread_id.clone(),
                _ => String::new(),
            };
            if id == "th-broken" {
                return Err("boom in Phase B".to_string());
            }
            woken.push(id.clone());
            Ok(ResumeResult::Resumed {
                route: "t3",
                t3: T3SessionRef {
                    thread_id: id,
                    base_dir: base_str.to_string(),
                },
                delivery: "started".to_string(),
                run_id: "r-healthy".to_string(),
            })
        },
    )
    .unwrap();
    assert_eq!(woken, vec!["th-healthy"]);
    assert_eq!(iso_rep.scanned, 2);
    assert_eq!(iso_rep.wakes_dispatched, 2);
    assert_eq!(iso_rep.resumed, 1);
    assert_eq!(iso_rep.failed, 1);
    assert!(iso_rep.maintenance_ran);
    {
        let conn = Connection::open(&lock_file).unwrap();
        let n: i64 = conn
            .query_row("SELECT COUNT(*) FROM dedup_keys", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 0);
    }
    let err_log = fs::read_to_string(iso_home.join(".agentkit/state/errors.jsonl")).unwrap();
    assert!(err_log.contains("boom in Phase B"));

    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&t3_base);
}

#[test]
fn wake_scan_cli_e2e_with_stub_t3() {
    let root = temp_dir("agentkit-wake-cli");
    let t3_base = temp_dir("agentkit-wake-cli-base");
    let base_str = t3_base.to_str().unwrap();

    // CLI `inbox wake-scan --json` end-to-end with stub t3.
    let cli_home = root.join("cli-wake");
    let cli_str = cli_home.to_str().unwrap();
    post_inbox(
        &InboxTargetInput::T3 {
            thread_id: "th-e2e".to_string(),
            base_dir: Some(base_str.to_string()),
        },
        "wake me",
        Some(cli_str),
        &PostInboxOptions {
            wake_after_seconds: Some(0.0),
            ..Default::default()
        },
    )
    .unwrap();
    let (stub_bin, _) = make_stub_t3(
        &root,
        "print(json.dumps({'threadId': 'th-e2e', 'messageId': 'm-e2e', 'runId': 'r-e2e', 'status': 'starting', 'delivery': 'started'}), end='')",
    );
    let bin = env!("CARGO_BIN_EXE_agentkit-hooks-runner");
    let run = Command::new(bin)
        .args(["--home", cli_str, "inbox", "wake-scan", "--json"])
        .env(
            "PATH",
            format!(
                "{}:{}",
                stub_bin.display(),
                std::env::var("PATH").unwrap_or_default()
            ),
        )
        .output()
        .unwrap();
    assert_eq!(run.status.code(), Some(0));
    let cli_rep: Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(cli_rep["scanned"], 1);
    assert_eq!(cli_rep["wakesDispatched"], 1);
    assert_eq!(cli_rep["resumed"], 1);
    assert_eq!(cli_rep["skippedOverlap"], false);

    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&t3_base);
}
