use super::flight::{read_flight, FlightRead};
use super::lock::{with_inbox_lock, InboxLock};
use super::names::{
    classify_entries, message_expire_at, parsed_message_expire_at, Entry, LegacyKind,
};
use super::reconcile::reconcile_inbox_folder;
use super::{
    inbox_root, list_folder, remove_empty, remove_quietly, DELIVERED_MAX_AGE_MS, LOCK_WAIT_MS,
};
use crate::shapes::{epoch_ms, path_join, process_start, runner_paths, state_folder_exists};
use std::collections::HashSet;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::Path;

const STALE_MS: i64 = 60_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweepAction<'a> {
    RemoveFile(&'a str),
    RemoveExpiredMessage(&'a str),
    RecoverDraining { name: &'a str, original: &'a str },
    RestoreLegacyClaim { name: &'a str, original: &'a str },
    CheckLegacyLock { name: &'a str, pid: i32, start: u64 },
    ReconcileOrphanFlight,
    RemoveMetadata(&'static str),
    RemoveEmptyDir,
}

/// Computes the exact housekeeping actions needed for a classified inbox folder.
/// `Stray` entries yield zero actions and prevent `RemoveEmptyDir` so stray files never trigger
/// repeated SQLite opens on idle ticks.
pub fn sweep_plan<'a>(entries: &[Entry<'a>], now_ms: i64) -> Vec<SweepAction<'a>> {
    let mut actions = Vec::new();
    let mut has_live_msg = false;
    let mut has_flight = false;
    let mut has_draining = false;
    let mut has_legacy_claim = false;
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
            Entry::Draining { name, original } => {
                actions.push(SweepAction::RecoverDraining { name, original });
                has_draining = true;
            }
            Entry::Legacy {
                name,
                kind: LegacyKind::Claim { claim_ms, original },
            } => {
                has_legacy_claim = true;
                if now_ms - claim_ms > STALE_MS {
                    actions.push(SweepAction::RestoreLegacyClaim { name, original });
                } else {
                    has_rmdir_blocker = true;
                }
            }
            Entry::Legacy {
                name,
                kind: LegacyKind::Lock { pid, start },
            } => {
                actions.push(SweepAction::CheckLegacyLock { name, pid, start });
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
    } else if !has_flight && !has_live_msg && !has_draining && !has_legacy_claim {
        for meta in metadata {
            actions.push(SweepAction::RemoveMetadata(meta));
        }
        if !has_rmdir_blocker {
            actions.push(SweepAction::RemoveEmptyDir);
        }
    }

    actions
}

/// Executes the file-level actions from `sweep_plan` under `inbox.lock`: restores orphaned
/// `.draining.*` files (unless expired, non-regular, or duplicated) and cleans up orphan temp
/// files, expired delivered files, expired unread `.msg` files (excluding active flight items),
/// and legacy claims/locks.
pub fn sweep_inbox_folder(lock: &InboxLock<'_>, dir: &str, now_ms: i64) {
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
            SweepAction::RecoverDraining { name, original } => {
                let entry = path_join(dir, name);
                let Ok(meta) = fs::symlink_metadata(&entry) else {
                    continue;
                };
                let orig_path = path_join(dir, original);
                let expired = message_expire_at(original)
                    .is_some_and(|expire_at| now_ms >= expire_at)
                    && !in_flight.contains(original);
                if expired
                    || !meta.file_type().is_file()
                    || fs::symlink_metadata(&orig_path).is_ok()
                {
                    remove_quietly(&entry);
                } else {
                    let _ = fs::rename(&entry, &orig_path);
                }
            }
            SweepAction::RestoreLegacyClaim { name, original } => {
                let _ = fs::rename(path_join(dir, name), path_join(dir, original));
            }
            SweepAction::CheckLegacyLock { name, pid, start } => {
                let entry = path_join(dir, name);
                let alive = process_start(pid) == Some(start);
                let stale_mtime = fs::symlink_metadata(&entry).ok().is_some_and(|m| {
                    let mtime_ms = m.mtime() * 1000 + m.mtime_nsec() / 1_000_000;
                    now_ms - mtime_ms > STALE_MS
                });
                if !alive || stale_mtime {
                    remove_quietly(&entry);
                }
            }
            SweepAction::ReconcileOrphanFlight
            | SweepAction::RemoveMetadata(_)
            | SweepAction::RemoveEmptyDir => {}
        }
    }
}

/// Removes metadata files and the folder itself when no unread `.msg`, orphaned `.draining.*`,
/// or `flight.json` remains.
pub fn cleanup_if_empty(_lock: &InboxLock<'_>, dir: &str) -> bool {
    let Ok(Some(files)) = list_folder(dir) else {
        return false;
    };
    let entries = classify_entries(&files);
    if entries.iter().any(|e| {
        matches!(
            e,
            Entry::Flight | Entry::Draining { .. } | Entry::Message { .. }
        )
    }) {
        return false;
    }
    for entry in &entries {
        if let Some(meta) = entry.metadata_file_name() {
            remove_quietly(&path_join(dir, meta));
        }
    }
    remove_empty(dir);
    !Path::new(dir).exists()
}

pub fn folder_needs_sweep(files: &[String], now_ms: i64) -> bool {
    !sweep_plan(&classify_entries(files), now_ms).is_empty()
}

/// Lock-free pre-check followed by a single locked sweep of expired/orphan/empty inbox folders.
/// Opens `inbox.lock` ONLY when housekeeping work actually exists.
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
            candidates.push(folder);
        }
    }
    if candidates.is_empty() {
        return Ok(());
    }
    if !permitted() {
        return Ok(());
    }
    with_inbox_lock(&paths, LOCK_WAIT_MS, |lock| {
        for folder in &candidates {
            let _ = (|| -> Result<(), String> {
                if !state_folder_exists(lock.paths(), folder)? {
                    return Ok(());
                }
                let _ = reconcile_inbox_folder(lock, folder, None, now_ms, &mut |_| {})?;
                sweep_inbox_folder(lock, folder, now_ms);
                cleanup_if_empty(lock, folder);
                Ok(())
            })();
        }
        Ok(())
    })
}
