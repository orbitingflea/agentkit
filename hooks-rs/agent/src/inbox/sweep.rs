use super::flight::{read_flight, FlightRead};
use super::lock::{try_lock_inbox, InboxLock};
use super::names::{classify_entries, parsed_message_expire_at, Entry};
use super::reconcile::reconcile_inbox_folder;
use super::{inbox_root, list_folder, remove_quietly, DELIVERED_MAX_AGE_MS};
use crate::shapes::{
    epoch_ms, log_error, path_join, runner_paths, state_folder_exists, JsonObject,
};
use serde_json::Value;
use std::collections::HashSet;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweepAction<'a> {
    RemoveFile(&'a str),
    RemoveExpiredMessage(&'a str),
    ReconcileOrphanFlight,
    RemoveMetadata(&'static str),
    RemoveEmptyDir,
}

/// Computes the exact housekeeping actions needed for a classified inbox folder.
/// `Stray` entries yield zero actions and prevent `RemoveEmptyDir` so stray files never trigger
/// repeated work on idle ticks.
pub fn sweep_plan<'a>(entries: &[Entry<'a>], now_ms: i64) -> Vec<SweepAction<'a>> {
    let mut actions = Vec::new();
    let mut has_live_msg = false;
    let mut has_flight = false;
    let mut has_rmdir_blocker = false;
    let mut metadata: Vec<&'static str> = Vec::new();

    for &entry in entries {
        match entry {
            Entry::Delivered { name, at_ms } => {
                if now_ms - at_ms > DELIVERED_MAX_AGE_MS {
                    actions.push(SweepAction::RemoveFile(name));
                } else {
                    has_rmdir_blocker = true;
                }
            }
            Entry::Message { name, parsed } => {
                if now_ms >= parsed_message_expire_at(parsed) {
                    actions.push(SweepAction::RemoveExpiredMessage(name));
                } else {
                    has_live_msg = true;
                    has_rmdir_blocker = true;
                }
            }
            Entry::Temp(name) => {
                actions.push(SweepAction::RemoveFile(name));
            }
            Entry::Flight => {
                has_flight = true;
            }
            Entry::Ledger | Entry::Wake | Entry::Target => {
                if let Some(meta) = entry.metadata_file_name() {
                    metadata.push(meta);
                }
            }
            Entry::Stray(_) => {
                has_rmdir_blocker = true;
            }
        }
    }

    if has_flight && !has_live_msg {
        actions.push(SweepAction::ReconcileOrphanFlight);
    } else if !has_flight && !has_live_msg {
        for meta in metadata {
            actions.push(SweepAction::RemoveMetadata(meta));
        }
        if !has_rmdir_blocker {
            actions.push(SweepAction::RemoveEmptyDir);
        }
    }

    actions
}

/// Executes the file-level actions from `sweep_plan` under the inbox lock: removes orphan temp
/// files, expired delivered files, and expired unread `.msg` files (excluding active flight items).
pub(crate) fn sweep_inbox_folder(lock: &InboxLock<'_>, now_ms: i64) {
    let dir = lock.dir();
    let in_flight: HashSet<String> = match read_flight(lock.paths(), dir) {
        Ok(FlightRead::Active(f)) => f.items.into_iter().map(|i| i.name).collect(),
        _ => HashSet::new(),
    };
    let Ok(Some(files)) = list_folder(dir) else {
        return;
    };
    let entries = classify_entries(&files);
    for action in sweep_plan(&entries, now_ms) {
        match action {
            SweepAction::RemoveFile(name) => {
                remove_quietly(&path_join(dir, name));
            }
            SweepAction::RemoveExpiredMessage(name) => {
                if !in_flight.contains(name) {
                    remove_quietly(&path_join(dir, name));
                }
            }
            SweepAction::ReconcileOrphanFlight
            | SweepAction::RemoveMetadata(_)
            | SweepAction::RemoveEmptyDir => {}
        }
    }
}

/// Removes metadata files and the folder itself when no unread `.msg` or `flight.json` remains.
pub(crate) fn cleanup_if_empty(lock: &InboxLock<'_>) -> bool {
    let dir = lock.dir();
    let Ok(Some(files)) = list_folder(dir) else {
        return false;
    };
    let entries = classify_entries(&files);
    if entries
        .iter()
        .any(|e| matches!(e, Entry::Flight | Entry::Message { .. }))
    {
        return false;
    }
    for entry in &entries {
        if let Some(meta) = entry.metadata_file_name() {
            remove_quietly(&path_join(dir, meta));
        }
    }
    let _ = fs::remove_dir(dir);
    !Path::new(dir).exists()
}

pub fn folder_needs_sweep(files: &[String], now_ms: i64) -> bool {
    !sweep_plan(&classify_entries(files), now_ms).is_empty()
}

/// Sweeps the inbox folders that a lock-free check finds expired, orphaned or empty. A folder that
/// is in use waits for a later sweep.
pub fn sweep_old_inbox<F>(home_folder: Option<&str>, mut permitted: F) -> Result<(), String>
where
    F: FnMut() -> bool,
{
    let paths = runner_paths(home_folder);
    let root = inbox_root(&paths);
    if !state_folder_exists(&paths, &root)? {
        return Ok(());
    }
    let now_ms = epoch_ms();
    let mut candidates = Vec::new();
    for folder_name in list_folder(&root)?.unwrap_or_default() {
        if folder_name.starts_with('.') {
            continue;
        }
        let folder = path_join(&root, &folder_name);
        let Ok(meta) = fs::symlink_metadata(&folder) else {
            continue;
        };
        if !meta.is_dir() {
            continue;
        }
        let Ok(Some(files)) = list_folder(&folder) else {
            continue;
        };
        if folder_needs_sweep(&files, now_ms) {
            candidates.push((folder_name, folder));
        }
    }
    if candidates.is_empty() {
        return Ok(());
    }
    if !permitted() {
        return Ok(());
    }
    for (folder_name, folder) in &candidates {
        let log = |problem: &str| {
            let mut record = JsonObject::new();
            record.insert("inbox".to_string(), Value::String(folder_name.clone()));
            record.insert("problem".to_string(), Value::String(problem.to_string()));
            log_error(&paths, record);
        };
        let swept = (|| -> Result<(), String> {
            let Some(lock) = &try_lock_inbox(&paths, folder)? else {
                return Ok(());
            };
            reconcile_inbox_folder(lock, None, now_ms, &mut |problem| log(problem))?;
            sweep_inbox_folder(lock, now_ms);
            cleanup_if_empty(lock);
            Ok(())
        })();
        if let Err(problem) = swept {
            log(&problem);
        }
    }
    Ok(())
}
