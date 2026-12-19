mod deliver;
mod drain;
mod flight;
mod lock;
mod names;
mod post;
mod reconcile;
mod sweep;
mod target;

use crate::shapes::{is_no_entry, path_join, write_atomic, RunnerPaths, MAX_SESSION_ID_BYTES};
use serde::Serialize;
use std::fs;
use std::io;

pub use deliver::{
    has_any_t3_inbox_folder, inbox_target_has_work, sync_inbox, InboxClaim, InboxDelivery,
    InboxFacts, InboxItem, InboxRenderFn,
};
pub use drain::{
    drain_inbox, drain_inbox_with_emit, drain_inbox_with_emit_and_stage, DrainEmitOutcome,
};
pub use flight::{read_ledger, write_ledger, Ledger, StopGuard};
pub use lock::{
    ensure_private_lock_file, open_private_lock_connection, prune_expired_dedup_keys,
    with_inbox_lock, InboxLock,
};
pub use names::{
    classify_entries, classify_entry, inbox_deadline, inbox_wake_at, is_temp_file,
    message_expire_at, parse_delivered_name, parse_message_name, parsed_message_expire_at, stamp,
    unread_names, Entry, LegacyKind, ParsedMessageName,
};
pub use post::{post_inbox, DeadlineAt, PostInboxOptions};
pub use reconcile::reconcile_inbox_folder;
pub use sweep::{
    cleanup_if_empty, folder_needs_sweep, sweep_inbox_folder, sweep_old_inbox, sweep_plan,
    SweepAction,
};
pub use target::{
    decode_t3_inbox_target, resolve_inbox_target, session_folder_name, t3_folder_name,
    validate_session_id, validate_t3_parts, validate_wake_delay, InboxCallTarget, InboxTargetInput,
    ResolvedInboxTarget, ResolvedSessionInboxTarget, ResolvedT3InboxTarget,
};

pub const MAX_INBOX_TEXT_BYTES: usize = 64 * 1024;
pub const MAX_INBOX_SESSION_ID_BYTES: usize = MAX_SESSION_ID_BYTES;
pub const MAX_IDEMPOTENCY_KEY_BYTES: usize = 4096;
pub const DEFAULT_INBOX_DEADLINE_MS: i64 = 60_000;
pub const MAX_INBOX_RETRIES: u64 = 3;
pub const MAX_WAKE_DELAY_SECONDS: f64 = (7 * 24 * 60 * 60) as f64;
pub const UNREAD_TTL_MS: i64 = 7 * 24 * 60 * 60 * 1000;
pub const WAKE_GRACE_TTL_MS: i64 = 24 * 60 * 60 * 1000;
pub const DEDUP_TTL_MS: i64 = 24 * 60 * 60 * 1000;
pub const DELIVERED_MAX_AGE_MS: i64 = 24 * 60 * 60 * 1000;
pub const EXTERNAL_WRITER_MAX_MS: i64 = 60_000;

pub(super) const LOCK_WAIT_MS: u64 = 5_000;

pub const FLIGHT: &str = "flight.json";
pub const LEDGER: &str = "ledger.json";
pub const WAKE_FILE: &str = "wake.json";
pub const TARGET_FILE: &str = "target.json";

pub fn remove_quietly(path: &str) {
    let _ = fs::remove_file(path);
}

pub(super) fn remove_file_force(path: &str) -> io::Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(err) if is_no_entry(&err) => Ok(()),
        Err(err) => Err(err),
    }
}

pub(super) fn remove_path_recursive(path: &str) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.is_dir() {
                fs::remove_dir_all(path)
            } else {
                remove_file_force(path)
            }
        }
        Err(err) if is_no_entry(&err) => Ok(()),
        Err(err) => Err(err),
    }
}

pub(super) fn remove_empty(dir: &str) {
    let _ = fs::remove_dir(dir);
}

pub fn inbox_root(paths: &RunnerPaths) -> String {
    path_join(&paths.state_dir, "inbox")
}

pub fn inbox_folder_for(paths: &RunnerPaths, folder_name: &str) -> String {
    path_join(&inbox_root(paths), folder_name)
}

pub fn write_json_atomic<T: Serialize>(
    paths: &RunnerPaths,
    dir: &str,
    file_name: &str,
    data: &T,
) -> Result<(), String> {
    let encoded = serde_json::to_string(data).map_err(|e| e.to_string())?;
    write_atomic(paths, &path_join(dir, file_name), encoded.as_bytes(), 0o600)
}

pub fn list_folder(dir: &str) -> Result<Option<Vec<String>>, String> {
    match fs::read_dir(dir) {
        Ok(entries) => {
            let mut names = Vec::new();
            for entry in entries {
                let entry = entry.map_err(|e| e.to_string())?;
                names.push(entry.file_name().to_string_lossy().into_owned());
            }
            Ok(Some(names))
        }
        Err(err) if is_no_entry(&err) => Ok(None),
        Err(err) => Err(err.to_string()),
    }
}
