mod eligibility;
mod state;

use crate::inbox::{
    classify_entries, cleanup_if_empty, inbox_root, list_folder, open_private_lock_connection,
    prune_expired_dedup_keys, read_ledger, reconcile_inbox_folder, remove_quietly,
    sweep_inbox_folder, unread_names, with_inbox_lock, write_json_atomic, write_ledger, Entry,
    InboxTargetInput, Ledger, FLIGHT, WAKE_FILE,
};
use crate::resume::{resume_session, ResumeOptions, ResumeResult};
use crate::shapes::{
    epoch_ms, log_error, path_join, runner_paths, state_folder_exists, write_state_file, JsonObject,
};
use eligibility::pre_scan_candidates;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use state::{
    is_maintenance_due, next_wake_backoff, read_verified_target, read_wake_state,
    set_file_mtime_ms, wake_error_record, ScanLockGuard, MAINTENANCE_MARKER,
};
use std::collections::HashSet;
use std::time::Duration;

pub use eligibility::{due_wake, DueWake};
pub use state::{
    WakeState, BACKOFF_MS, MAINTENANCE_INTERVAL_MS, MAX_SETTLED_WAKE_ATTEMPTS, MAX_WAKE_ATTEMPTS,
    SETTLED_BACKOFF_MS,
};

pub const DEFAULT_WAKE_PROMPT: &str = "You have unread inbox message(s). Check and address them.";
pub const WAKE_T3_TIMEOUT_SECONDS: f64 = 15.0;
pub const SCAN_WALL_BUDGET_MS: i64 = 60_000;
pub const MAX_WAKES_PER_TICK: usize = 16;

const INBOX_LOCK_WAIT_MS: u64 = 5_000;

#[derive(Debug, Clone, Default)]
pub struct WakeScanOptions {
    pub home_folder: Option<String>,
    pub max_wakes: Option<usize>,
    pub wall_budget_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WakeScanReport {
    pub scanned: usize,
    pub wakes_dispatched: usize,
    pub resumed: usize,
    pub skipped: usize,
    pub failed: usize,
    pub cleaned: usize,
    pub skipped_overlap: bool,
    pub maintenance_ran: bool,
}

fn empty_report(scanned: usize, skipped_overlap: bool) -> WakeScanReport {
    WakeScanReport {
        scanned,
        wakes_dispatched: 0,
        resumed: 0,
        skipped: 0,
        failed: 0,
        cleaned: 0,
        skipped_overlap,
        maintenance_ran: false,
    }
}

struct WakeDispatchSnapshot {
    base_dir: String,
    thread_id: String,
    due_eligible: Vec<String>,
    prior_attempts: usize,
}

fn ledger_needs_prune(ledger: &Ledger, remaining_files: &[String]) -> bool {
    let present: HashSet<&str> = remaining_files.iter().map(String::as_str).collect();
    ledger
        .failures
        .keys()
        .any(|k| !present.contains(k.as_str()))
        || ledger
            .stop_guard
            .as_ref()
            .is_some_and(|sg| sg.names.iter().any(|n| !present.contains(n.as_str())))
}

/// Cross-platform periodic scanner for due T3 inbox wakes, TTL expiry, and dedup-table maintenance.
/// Performs a lock-free pre-scan first so empty or future-only idle ticks open zero SQLite files.
pub fn scan_inbox_wakes_with<N, R>(
    options: &WakeScanOptions,
    mut now_ms: N,
    mut resume: R,
) -> Result<WakeScanReport, String>
where
    N: FnMut() -> i64,
    R: FnMut(&InboxTargetInput, &str, &ResumeOptions) -> Result<ResumeResult, String>,
{
    let paths = runner_paths(options.home_folder.as_deref());
    let max_wakes = options.max_wakes.unwrap_or(MAX_WAKES_PER_TICK);
    let wall_budget_ms = options.wall_budget_ms.unwrap_or(SCAN_WALL_BUDGET_MS);

    let scan_start_ms = now_ms();
    let root = inbox_root(&paths);
    let root_exists = state_folder_exists(&paths, &root)?;
    let (scanned, mut candidates) = if root_exists {
        pre_scan_candidates(&paths, &root, scan_start_ms)
    } else {
        (0, Vec::new())
    };
    let maintenance_due = is_maintenance_due(&paths, scan_start_ms);

    // Zero SQLite opens on empty or future-only idle ticks.
    if candidates.is_empty() && !maintenance_due {
        return Ok(empty_report(scanned, false));
    }

    // Acquire permanent non-blocking scanner mutex across this tick.
    let scan_lock_file = path_join(&paths.state_dir, "wake-scan.lock");
    let scan_conn = open_private_lock_connection(&paths, &scan_lock_file)?;
    scan_conn
        .busy_timeout(Duration::from_millis(0))
        .map_err(|e| e.to_string())?;
    if scan_conn.execute_batch("BEGIN IMMEDIATE").is_err() {
        return Ok(empty_report(scanned, true));
    }
    let _scan_guard = ScanLockGuard { conn: &scan_conn };

    // Earliest-due fairness ordering (oldest due / earliest retry first, tie-broken by folder name).
    candidates.sort_by(|left, right| match (left.priority_ms, right.priority_ms) {
        (Some(a), Some(b)) if a != b => a.cmp(&b),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        _ => left.folder_name.cmp(&right.folder_name),
    });

    let mut wakes_dispatched = 0usize;
    let mut resumed = 0usize;
    let mut skipped = 0usize;
    let mut failed = 0usize;
    let mut cleaned = 0usize;

    for candidate in &candidates {
        let folder_name = candidate.folder_name.as_str();
        let folder = candidate.folder.as_str();
        let mut dispatched = false;
        let mut accounted = false;

        let step_res: Result<(), String> = (|| {
            let phase_now_ms = now_ms();
            let budget_left =
                wakes_dispatched < max_wakes && (now_ms() - scan_start_ms) < wall_budget_ms;

            // Phase A: reconcile, sweep, check due state, verify target.json, then release inbox.lock.
            let snapshot: Option<WakeDispatchSnapshot> =
                with_inbox_lock(&paths, INBOX_LOCK_WAIT_MS, |lock| {
                    if !state_folder_exists(lock.paths(), folder)? {
                        return Ok(None);
                    }
                    let in_flight =
                        reconcile_inbox_folder(lock, folder, None, phase_now_ms, &mut |cause| {
                            log_error(
                                lock.paths(),
                                wake_error_record(folder_name, format!("inbox: {cause}")),
                            );
                        })?;
                    sweep_inbox_folder(lock, folder, phase_now_ms);
                    let remaining_files = list_folder(folder)?.unwrap_or_default();
                    let entries = classify_entries(&remaining_files);
                    let has_active = entries.iter().any(|e| {
                        matches!(
                            e,
                            Entry::Message { .. } | Entry::Flight | Entry::Draining { .. }
                        )
                    });
                    if !has_active {
                        if cleanup_if_empty(lock, folder) {
                            cleaned += 1;
                        }
                        return Ok(None);
                    }
                    if in_flight || !folder_name.starts_with("t3-") || !budget_left {
                        return Ok(None);
                    }

                    let ledger = entries
                        .iter()
                        .any(|e| matches!(e, Entry::Ledger))
                        .then(|| read_ledger(lock.paths(), folder));
                    let wake = entries
                        .iter()
                        .any(|e| matches!(e, Entry::Wake))
                        .then(|| read_wake_state(lock.paths(), folder))
                        .flatten();
                    let Some(due) =
                        due_wake(&entries, ledger.as_ref(), wake.as_ref(), phase_now_ms)
                    else {
                        if let Some(ref l) = ledger {
                            if ledger_needs_prune(l, &remaining_files) {
                                write_ledger(lock, folder, l, &remaining_files)?;
                            }
                        }
                        return Ok(None);
                    };

                    let Some((base_dir, thread_id)) =
                        read_verified_target(lock.paths(), folder, folder_name)
                    else {
                        log_error(
                            lock.paths(),
                            wake_error_record(
                                folder_name,
                                "wake: target.json missing, invalid, or hash mismatch".to_string(),
                            ),
                        );
                        let bad_state = WakeState {
                            covered_due: due.due_eligible,
                            attempts: 1,
                            next_attempt_at_ms: None,
                            last_reason: "target_mismatch".to_string(),
                        };
                        write_json_atomic(lock.paths(), folder, WAKE_FILE, &bad_state)?;
                        return Ok(None);
                    };

                    Ok(Some(WakeDispatchSnapshot {
                        base_dir,
                        thread_id,
                        due_eligible: due.due_eligible,
                        prior_attempts: due.prior_attempts,
                    }))
                })?;

            let Some(snapshot) = snapshot else {
                return Ok(());
            };

            // Phase B: invoke T3 resume OUTSIDE inbox.lock (holding ONLY wake-scan.lock).
            wakes_dispatched += 1;
            dispatched = true;
            let resume_target = InboxTargetInput::T3 {
                thread_id: snapshot.thread_id.clone(),
                base_dir: Some(snapshot.base_dir.clone()),
            };
            let resume_opts = ResumeOptions {
                idle_only: true,
                silent: true,
                home_folder: Some(paths.home.clone()),
                timeout_seconds: Some(WAKE_T3_TIMEOUT_SECONDS),
            };
            let result = resume(&resume_target, DEFAULT_WAKE_PROMPT, &resume_opts)?;
            accounted = true;
            match &result {
                ResumeResult::Resumed { .. } => resumed += 1,
                ResumeResult::Skipped { .. } => skipped += 1,
                ResumeResult::Refused { reason } => {
                    failed += 1;
                    let mut rec = JsonObject::new();
                    rec.insert("wake".to_string(), Value::String(folder_name.to_string()));
                    rec.insert(
                        "t3_thread_id".to_string(),
                        Value::String(snapshot.thread_id.clone()),
                    );
                    rec.insert(
                        "problem".to_string(),
                        Value::String(format!("wake refused: {reason}")),
                    );
                    log_error(&paths, rec);
                }
                ResumeResult::Failed { reason, .. } => {
                    failed += 1;
                    let mut rec = JsonObject::new();
                    rec.insert("wake".to_string(), Value::String(folder_name.to_string()));
                    rec.insert(
                        "t3_thread_id".to_string(),
                        Value::String(snapshot.thread_id.clone()),
                    );
                    rec.insert(
                        "problem".to_string(),
                        Value::String(format!("wake failed: {reason}")),
                    );
                    log_error(&paths, rec);
                }
            }

            // Phase C: update wake.json (or clean up if drained during Phase B) under inbox.lock.
            with_inbox_lock(&paths, INBOX_LOCK_WAIT_MS, |lock| {
                if !state_folder_exists(lock.paths(), folder)? {
                    return Ok(());
                }
                let files = list_folder(folder)?.unwrap_or_default();
                let remaining = unread_names(&files);
                if remaining.is_empty() && !files.iter().any(|f| f == FLIGHT) {
                    if cleanup_if_empty(lock, folder) {
                        cleaned += 1;
                    }
                    return Ok(());
                }
                let remaining_set: HashSet<&str> = remaining.iter().map(String::as_str).collect();
                let remaining_covered: Vec<String> = snapshot
                    .due_eligible
                    .iter()
                    .filter(|name| remaining_set.contains(name.as_str()))
                    .cloned()
                    .collect();
                if remaining_covered.is_empty() {
                    remove_quietly(&path_join(folder, WAKE_FILE));
                    return Ok(());
                }
                let attempts = snapshot.prior_attempts + 1;
                let after_ms = now_ms();
                let (next_attempt_at_ms, last_reason) =
                    next_wake_backoff(&result, attempts, after_ms);
                let next_state = WakeState {
                    covered_due: remaining_covered,
                    attempts,
                    next_attempt_at_ms,
                    last_reason,
                };
                write_json_atomic(lock.paths(), folder, WAKE_FILE, &next_state)?;
                Ok(())
            })
        })();

        if let Err(cause) = step_res {
            if dispatched && !accounted {
                failed += 1;
            }
            log_error(
                &paths,
                wake_error_record(folder_name, format!("wake: {cause}")),
            );
        }
    }

    let mut maintenance_ran = false;
    if maintenance_due {
        let maint_now_ms = now_ms();
        with_inbox_lock(&paths, INBOX_LOCK_WAIT_MS, |lock| {
            prune_expired_dedup_keys(lock, maint_now_ms)
        })?;
        let marker_path = path_join(&paths.state_dir, MAINTENANCE_MARKER);
        write_state_file(&paths, &marker_path, "")?;
        set_file_mtime_ms(&marker_path, maint_now_ms);
        maintenance_ran = true;
    }

    Ok(WakeScanReport {
        scanned,
        wakes_dispatched,
        resumed,
        skipped,
        failed,
        cleaned,
        skipped_overlap: false,
        maintenance_ran,
    })
}

pub fn scan_inbox_wakes(home_folder: Option<&str>) -> Result<WakeScanReport, String> {
    let opts = WakeScanOptions {
        home_folder: home_folder.map(ToString::to_string),
        ..Default::default()
    };
    scan_inbox_wakes_with(&opts, epoch_ms, |target, text, resume_opts| {
        Ok(resume_session(target, text, resume_opts))
    })
}
