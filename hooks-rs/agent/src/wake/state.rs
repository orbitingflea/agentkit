use crate::inbox::{TARGET_FILE, WAKE_FILE};
use crate::resume::ResumeResult;
use crate::shapes::{
    parse_json_lenient_surrogates, path_join, read_state_file, JsonObject, RunnerPaths,
};
use agentkit_hook_common::json::parse_json_unbounded;
use agentkit_hook_common::t3::{t3_folder_name, validate_t3_parts};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::ffi::CString;
use std::fs;
use std::os::unix::fs::MetadataExt;

pub const MAINTENANCE_INTERVAL_MS: i64 = 15 * 60 * 1000;

// 9 intervals between 10 total transient attempts (~5h 53m span).
pub const BACKOFF_MS: [i64; 9] = [
    60_000, 120_000, 300_000, 900_000, 1_800_000, 3_600_000, 3_600_000, 3_600_000, 3_600_000,
];
pub const MAX_WAKE_ATTEMPTS: usize = BACKOFF_MS.len() + 1;

// 3 intervals [15m, 1h, 6h] -> 4 total settled attempts so the 6h interval is actually used.
pub const SETTLED_BACKOFF_MS: [i64; 3] = [900_000, 3_600_000, 21_600_000];
pub const MAX_SETTLED_WAKE_ATTEMPTS: usize = SETTLED_BACKOFF_MS.len() + 1;

const TERMINAL_SKIP_REASONS: [&str; 2] = ["deleted", "archived"];
pub(super) const MAINTENANCE_MARKER: &str = "wake-maintenance";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WakeState {
    pub covered_due: Vec<String>,
    pub attempts: usize,
    pub next_attempt_at_ms: Option<i64>,
    pub last_reason: String,
}

pub(super) fn read_wake_state(paths: &RunnerPaths, folder: &str) -> Option<WakeState> {
    let raw = read_state_file(paths, &path_join(folder, WAKE_FILE)).ok()??;
    let Value::Object(obj) = parse_json_lenient_surrogates(&raw).ok()? else {
        return None;
    };
    let covered_arr = obj.get("coveredDue")?.as_array()?;
    let mut covered_due = Vec::with_capacity(covered_arr.len());
    for entry in covered_arr {
        covered_due.push(entry.as_str()?.to_string());
    }
    let attempts_val = obj.get("attempts")?.as_number()?;
    let attempts_u64 = attempts_val.as_u64().or_else(|| {
        attempts_val
            .as_f64()
            .filter(|f| f.is_finite() && *f >= 0.0 && f.fract() == 0.0)
            .map(|f| f as u64)
    })?;
    let attempts = usize::try_from(attempts_u64).ok()?;
    let next_attempt_at_ms = match obj.get("nextAttemptAtMs")? {
        Value::Null => None,
        Value::Number(n) => {
            let v = n
                .as_i64()
                .or_else(|| n.as_f64().filter(|f| f.is_finite()).map(|f| f as i64))?;
            Some(v)
        }
        _ => return None,
    };
    let last_reason = obj.get("lastReason")?.as_str()?.to_string();
    Some(WakeState {
        covered_due,
        attempts,
        next_attempt_at_ms,
        last_reason,
    })
}

pub(super) fn is_maintenance_due(paths: &RunnerPaths, now_ms: i64) -> bool {
    let lock_path = path_join(&paths.state_dir, "inbox.lock");
    let Ok(lock_meta) = fs::symlink_metadata(&lock_path) else {
        return false;
    };
    if !lock_meta.is_file() {
        return false;
    }
    let marker = path_join(&paths.state_dir, MAINTENANCE_MARKER);
    match fs::symlink_metadata(&marker) {
        Err(_) => true,
        Ok(meta) => {
            if !meta.is_file() {
                return false;
            }
            let mtime_ms = meta.mtime() * 1000 + meta.mtime_nsec() / 1_000_000;
            now_ms - mtime_ms >= MAINTENANCE_INTERVAL_MS
        }
    }
}

pub(super) fn read_verified_target(
    paths: &RunnerPaths,
    folder: &str,
    folder_name: &str,
) -> Option<(String, String)> {
    let raw = read_state_file(paths, &path_join(folder, TARGET_FILE)).ok()??;
    let Value::Object(obj) = parse_json_unbounded(&raw).ok()? else {
        return None;
    };
    if obj.get("kind").and_then(Value::as_str) != Some("t3") {
        return None;
    }
    let raw_base = obj.get("base_dir").and_then(Value::as_str)?;
    let raw_thread = obj.get("thread_id").and_then(Value::as_str)?;
    let (base_dir, thread_id) = validate_t3_parts(raw_base, raw_thread).ok()?;
    if t3_folder_name(&base_dir, &thread_id) != folder_name {
        return None;
    }
    Some((base_dir, thread_id))
}

pub(super) fn next_wake_backoff(
    result: &ResumeResult,
    attempts: usize,
    after_ms: i64,
) -> (Option<i64>, String) {
    let transient = |last_reason: String| {
        let next_at = if attempts >= MAX_WAKE_ATTEMPTS {
            None
        } else {
            let idx = attempts.saturating_sub(1).min(BACKOFF_MS.len() - 1);
            Some(after_ms + BACKOFF_MS[idx])
        };
        (next_at, last_reason)
    };
    match result {
        ResumeResult::Refused { reason } => (None, reason.clone()),
        ResumeResult::Failed {
            reason, terminal, ..
        } => {
            if *terminal == Some(true) {
                (None, reason.clone())
            } else {
                transient(reason.clone())
            }
        }
        ResumeResult::Skipped { reason, .. } => {
            if TERMINAL_SKIP_REASONS.contains(&reason.as_str()) {
                return (None, reason.clone());
            }
            if reason == "settled" {
                let next_at = if attempts >= MAX_SETTLED_WAKE_ATTEMPTS {
                    None
                } else {
                    Some(after_ms + SETTLED_BACKOFF_MS[attempts.saturating_sub(1)])
                };
                return (next_at, reason.clone());
            }
            transient(reason.clone())
        }
        ResumeResult::Resumed { delivery, .. } => transient(delivery.clone()),
    }
}

pub(super) fn wake_error_record(folder_name: &str, problem: String) -> JsonObject {
    let mut rec = JsonObject::new();
    rec.insert("wake".to_string(), Value::String(folder_name.to_string()));
    rec.insert("problem".to_string(), Value::String(problem));
    rec
}

pub(super) fn set_file_mtime_ms(path: &str, ms: i64) {
    let Ok(c_path) = CString::new(path.as_bytes()) else {
        return;
    };
    let tv = libc::timeval {
        tv_sec: ms.div_euclid(1000) as libc::time_t,
        tv_usec: (ms.rem_euclid(1000) * 1000) as libc::suseconds_t,
    };
    let times = [tv, tv];
    unsafe {
        libc::utimes(c_path.as_ptr(), times.as_ptr());
    }
}

pub(super) struct ScanLockGuard<'a> {
    pub(super) conn: &'a Connection,
}

impl Drop for ScanLockGuard<'_> {
    fn drop(&mut self) {
        let _ = self.conn.execute_batch("ROLLBACK");
    }
}
